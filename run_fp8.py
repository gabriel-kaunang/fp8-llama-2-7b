"""Run the exported FP8 ONNX Llama 2 model and score 256 HellaSwag examples."""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import torch
import triton
import triton.language as tl
from datasets import load_dataset
from lm_eval.tasks.hellaswag.utils import process_docs
from onnx import TensorProto as T, helper as h
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "llama-2-7b-base-fp16"
ARTIFACT = ROOT / "fp8-onnx"
DOMAIN = "research.llama.fp8"


def reference_quantize_rows(x):
    value = x.float()
    scale = (value.abs().amax(-1, keepdim=True) / 448).clamp_min(1e-12)
    return (value / scale).clamp(-448, 448).to(torch.float8_e4m3fn), scale


@triton.jit
def _bmm(A, B, C, M: tl.constexpr, N, K,
         ah, am, ak, bh, bk, bn, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    h = tl.program_id(2)
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for chunk in range(tl.cdiv(K, BK)):
        pos = chunk * BK + k
        a = tl.load(A + h*ah + m[:, None]*am + pos[None, :]*ak,
                    (m[:, None] < M) & (pos[None, :] < K), 0.0)
        b = tl.load(B + h*bh + pos[:, None]*bk + n[None, :]*bn,
                    (pos[:, None] < K) & (n[None, :] < N), 0.0)
        acc = tl.dot(a, b, acc)
    tl.store(C + (h*M + m[:, None])*N + n[None, :], acc,
             (m[:, None] < M) & (n[None, :] < N))


def bmm(a, b):
    """Multiply FP8 [batch, heads, M, K] and [batch, heads, K, N]."""
    batch, heads, m, k = a.shape
    n = b.shape[-1]
    a = a.flatten(0, 1)
    b = b.flatten(0, 1)
    out = torch.empty((batch, heads, m, n), device=a.device, dtype=torch.float32)
    with torch.cuda.device(a.device):
        _bmm[(triton.cdiv(m, 16), triton.cdiv(n, 32), batch*heads)](
            a, b, out, m, n, k, *a.stride(), *b.stride(), 16, 32, 32)
    return out


@triton.jit
def _quantize(X, Q, S, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    value = tl.load(X + row * WIDTH + col, col < WIDTH, 0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(value), 0) / 448.0, 1.0e-12)
    tl.store(Q + row * WIDTH + col, (value / scale).to(tl.float8e4nv), col < WIDTH)
    tl.store(S + row, scale)


def quantize_rows(x):
    x = x.contiguous()
    width = x.shape[-1]
    output = torch.empty(x.shape, device=x.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty((*x.shape[:-1], 1), device=x.device, dtype=torch.float32)
    _quantize[(x.numel() // width,)](x, output, scales, width, triton.next_power_of_2(width))
    return output, scales


@triton.jit
def _rmsnorm(X, W, Y, WIDTH: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    value = tl.load(X + row * WIDTH + col, col < WIDTH, 0).to(tl.float32)
    weight = tl.load(W + col, col < WIDTH, 0).to(tl.float32)
    variance = tl.sum(value * value, 0) / WIDTH
    output = (value * tl.rsqrt(variance + EPS)).to(tl.float16).to(tl.float32) * weight
    tl.store(Y + row * WIDTH + col, output, col < WIDTH)


def rmsnorm(x, weight, epsilon):
    x = x.contiguous()
    width = x.shape[-1]
    output = torch.empty_like(x)
    _rmsnorm[(x.numel() // width,)](
        x, weight, output, width, epsilon, triton.next_power_of_2(width)
    )
    return output


@triton.jit
def _rescale_quantize(A, AS, AW, B, BS, BW, Q, S,
                      WIDTH: tl.constexpr, GATED: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    offset = row * WIDTH + col
    x = tl.load(A + offset, col < WIDTH, 0).to(tl.float32)
    x *= tl.load(AS + row) * tl.load(AW + col, col < WIDTH, 0)
    if GATED:
        y = tl.load(B + offset, col < WIDTH, 0).to(tl.float32)
        y *= tl.load(BS + row) * tl.load(BW + col, col < WIDTH, 0)
        x = (x * tl.sigmoid(x)) * y
    scale = tl.maximum(tl.max(tl.abs(x), 0) / 448.0, 1.0e-12)
    tl.store(Q + offset, (x / scale).to(tl.float8e4nv), col < WIDTH)
    tl.store(S + row, scale)


def rescale_quantize(first, second=None):
    accumulator, activation_scale, weight_scale = first
    width = accumulator.shape[-1]
    output = torch.empty(accumulator.shape, device=accumulator.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty((*accumulator.shape[:-1], 1), device=accumulator.device, dtype=torch.float32)
    operands = second if second is not None else first
    _rescale_quantize[(accumulator.numel() // width,)](
        *first, *operands, output, scales, width, second is not None,
        triton.next_power_of_2(width),
    )
    return output, scales
def fuse_rescale_quantize(nodes):
    producer = {output: node for node in nodes for output in node.output}
    uses = Counter(value for node in nodes for value in node.input)
    replacements = {}
    skipped = set()
    for node in nodes:
        if node.op_type != "QuantizeRows":
            continue
        source = producer[node.input[0]]
        if uses[node.input[0]] != 1:
            continue
        if source.op_type == "Rescale":
            projections = [source]
        elif source.op_type == "SiLUMul":
            projections = [producer[value] for value in source.input]
            if any(part.op_type != "Rescale" or uses[part.output[0]] != 1
                   for part in projections):
                continue
        else:
            continue
        inputs = [value for part in projections for value in part.input]
        replacements[node.name] = h.make_node(
            "FusedRescaleQuantize", inputs, list(node.output),
            name=node.name, domain=DOMAIN,
        )
        skipped.update(part.name for part in projections)
        skipped.add(source.name)
    return [replacements.get(node.name, node) for node in nodes if node.name not in skipped]


class Engine:
    def __init__(self, path, device="cuda"):
        self.device = torch.device(device)
        graph = onnx.load(path, load_external_data=False).graph
        self.nodes = list(graph.node)
        if any(node.op_type == "FP8MatMul" for node in self.nodes):
            self.nodes = fuse_rescale_quantize(self.nodes)
        self.dtypes = {v.name: v.type.tensor_type.elem_type for v in
                       [*graph.value_info, *graph.output]}
        self.weights = {}
        for w in graph.initializer:
            info = {p.key:p.value for p in w.external_data}
            mapped = np.memmap(path.parent / info["location"], mode="c",
                               offset=int(info["offset"]), shape=tuple(w.dims),
                               dtype=np.uint8 if w.data_type == T.FLOAT8E4M3FN else h.tensor_dtype_to_np_dtype(w.data_type))
            tensor = torch.from_numpy(mapped).to(device)
            self.weights[w.name] = tensor.view(torch.float8_e4m3fn) if w.data_type == T.FLOAT8E4M3FN else tensor
        # Store constant FP8 right operands in kernel-native [out, in] layout.
        for node in self.nodes:
            if node.op_type == "FP8MatMul" and node.input[1] in self.weights:
                key = node.input[1]
                self.weights[key] = self.weights[key].T.contiguous()
        self.fast_fp8 = any(node.op_type == "FP8MatMul" for node in self.nodes)
        self.unit = torch.ones((), device=device, dtype=torch.float32)
        self.uses = Counter(name for n in self.nodes for name in n.input)

    @torch.inference_mode()
    def __call__(self, ids, positions=None):
        """Optionally apply the output head at selected (row, position) pairs."""
        values = dict(self.weights, ids=ids.to(self.device))
        uses = self.uses.copy()
        for node in self.nodes:
            args = [values[key] for key in node.input]
            if positions is not None and node.op_type == "LastToken":
                result = args[0][positions]
            else:
                result = self.execute(node,args)
            values.update(zip(node.output,result if isinstance(result,tuple) else (result,), strict=True))
            for key in node.input:
                uses[key] -= 1
                if not uses[key]:
                    del values[key]
        return values["logits"]

    def execute(self, n, args):
        x = args[0]
        kind = n.op_type
        attr = {a.name:h.get_attribute_value(a) for a in n.attribute}
        if n.domain not in ("",DOMAIN):
            raise ValueError(n.domain)
        if kind == "FP8MatMul":
            w = args[1]
            if n.input[1] not in self.weights:
                return bmm(x,w)
            rows = x.reshape(-1,x.size(-1))
            out = torch._scaled_mm(rows.contiguous(), w.T, scale_a=self.unit,
                                   scale_b=self.unit, out_dtype=torch.float32)
            return out.reshape(*x.shape[:-1],-1)
        if kind == "FusedRescaleQuantize":
            return rescale_quantize(args[:3], args[3:] if len(args) == 6 else None)
        if kind == "MatMul":
            return x @ args[1]
        if kind == "Embedding":
            return torch.nn.functional.embedding(x,args[1])
        if kind == "QuantizeRows":
            return quantize_rows(x) if self.fast_fp8 else reference_quantize_rows(x)
        if kind == "Rescale":
            y = x.float()*args[1]*args[2]
            return y.half() if self.dtypes[n.output[0]]==T.FLOAT16 else y
        if kind == "RMSNorm":
            return rmsnorm(x, args[1], attr["epsilon"])
        if kind == "SplitHeads":
            return x.reshape(*x.shape[:2],attr["heads"],-1).transpose(1,2)
        if kind == "HeadScale":
            return x.unsqueeze(1)
        if kind == "RoPE":
            y = (x.float() * args[1]).half() if len(args) == 3 else x
            phase=torch.outer(torch.arange(x.size(2),device=x.device).float(),args[-1])
            phase=torch.cat((phase,phase),-1)
            left,right=y.chunk(2,-1)
            return y*phase.cos().half()+torch.cat((-right,left),-1)*phase.sin().half()
        if kind == "CausalAttention":
            ctx = torch.nn.functional.scaled_dot_product_attention(*args, is_causal=True, scale=attr["factor"])
            return ctx.transpose(1, 2).flatten(2)
        if kind == "TransposeLast":
            return x.transpose(-1,-2)
        if kind == "CausalScores":
            scores=x.float()*args[1]*args[2].transpose(-1,-2)*attr["factor"]
            mask=torch.ones(x.shape[-2:],device=x.device,dtype=torch.bool).triu(1)
            return scores.masked_fill(mask,-torch.inf)
        if kind == "Softmax":
            return x.softmax(attr["axis"])
        if kind == "MergeContext":
            return (x.float()*args[1]).half().transpose(1,2).flatten(2)
        if kind == "Add":
            return x+args[1]
        if kind == "Mul":
            return x*args[1]
        if kind == "SiLUMul":
            return torch.nn.functional.silu(x)*args[1]
        if kind == "LastToken":
            return x[:,-1]
        raise ValueError(f"Unsupported node {n.name}: {kind}")


def prepare(batch_size):
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    docs = process_docs(load_dataset("Rowan/hellaswag", split="validation[:256]"))
    candidates = []
    for doc in docs:
        context = doc["query"]
        prefix = tokenizer(context).input_ids
        for ending in doc["choices"]:
            tokens = tokenizer(context + " " + ending).input_ids
            if tokens[:len(prefix)] != prefix or len(tokens) == len(prefix):
                raise ValueError("Continuation tokenization differs from the context")
            candidates.append((tokens, len(prefix), len(ending)))
    batches = []
    for start in range(0, len(candidates), batch_size):
        group = candidates[start:start + batch_size]
        inputs = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(tokens[:-1]) for tokens, _, _ in group], batch_first=True
        ).cuda()
        owners, positions, targets = [], [], []
        for row, (tokens, prefix, _) in enumerate(group):
            for target_pos in range(prefix, len(tokens)):
                owners.append(row)
                positions.append(target_pos - 1)
                targets.append(tokens[target_pos])
        batches.append((
            inputs,
            torch.tensor(owners, device="cuda"),
            torch.tensor(positions, device="cuda"),
            torch.tensor(targets, device="cuda"),
        ))
    return docs, candidates, batches


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=16,
                        help="candidate endings per forward pass")
    parser.add_argument("--output", type=Path, default=Path("fp8-hellaswag-results.json"))
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not (ARTIFACT / "model.onnx").is_file():
        parser.error("FP8 ONNX graph missing. Run export_fp8_onnx.py first.")

    docs, candidates, batches = prepare(args.batch_size)
    engine = Engine(ARTIFACT / "model.onnx")
    # Compile the first shape before measuring the evaluation pass.
    ids, owners, positions, _ = batches[0]
    engine(ids, (owners, positions))
    torch.cuda.synchronize()

    scores = []
    start = time.perf_counter()
    for ids, owners, positions, targets in batches:
        logits = engine(ids, (owners, positions))
        token_log_probs = -torch.nn.functional.cross_entropy(
            logits.float(), targets, reduction="none"
        )
        score = torch.zeros(ids.size(0), device="cuda")
        scores.append(score.scatter_add_(0, owners, token_log_probs))
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start

    scores = torch.cat(scores).cpu()
    if not torch.isfinite(scores).all():
        raise ValueError("Candidate scores contain nonfinite values")
    ending_lengths = torch.tensor([length for _, _, length in candidates])
    predictions = (scores / ending_lengths).reshape(-1, 4).argmax(1)
    correct = (predictions == torch.tensor(docs["gold"])).sum().item()
    scored_tokens = sum(len(tokens) - prefix for tokens, prefix, _ in candidates)
    input_tokens = sum(ids.numel() for ids, _, _, _ in batches)
    result = {
        "model": str(ARTIFACT / "model.onnx"),
        "gpu": torch.cuda.get_device_name(),
        "questions": len(docs),
        "candidate_endings": len(candidates),
        "batch_size": args.batch_size,
        "seconds": seconds,
        "scored_tokens": scored_tokens,
        "scored_tokens_per_second": scored_tokens / seconds,
        "input_tokens_including_padding": input_tokens,
        "input_tokens_per_second": input_tokens / seconds,
        "accuracy_normalized": correct / len(docs),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
