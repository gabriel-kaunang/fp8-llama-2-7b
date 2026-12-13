"""Build FP8 Llama 2 7B if needed, then compare it with FP16 on HellaSwag."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


ROOT = Path(__file__).parent
BASE = ROOT / "llama-2-7b-base-fp16"
FP8 = ROOT / "llama-2-7b-fp8"
CACHE = ROOT / ".cache" / "fp8-restored-fp16"
RESULTS = ROOT / "results"
TOKENIZER_FILES = (
    "generation_config.json", "tokenizer.json", "tokenizer.model",
    "tokenizer_config.json", "special_tokens_map.json",
)


def copy_tokenizer(source: Path, target: Path) -> None:
    for name in TOKENIZER_FILES:
        if (source / name).exists():
            shutil.copy2(source / name, target / name)


def save_index(target: Path, weight_map: dict, total_size: int) -> None:
    (target / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}, indent=2) + "\n"
    )


def is_linear_weight(name: str) -> bool:
    return name.endswith(".weight") and (".self_attn." in name or ".mlp." in name)


def quantize() -> None:
    if (FP8 / "model.safetensors.index.json").exists():
        return
    print("Quantizing the base model to FP8...", flush=True)
    FP8.mkdir(exist_ok=True)
    source_index = json.loads((BASE / "model.safetensors.index.json").read_text())
    weight_map, total_size = {}, 0
    for shard in sorted(set(source_index["weight_map"].values())):
        tensors = {}
        with safe_open(BASE / shard, framework="pt", device="cpu") as reader:
            for name in reader.keys():
                tensor = reader.get_tensor(name)
                if is_linear_weight(name):
                    value = tensor.float()
                    scale = (value.abs().max() / 448).clamp(min=1e-12)
                    tensors[name] = (value / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
                    tensors[name.removesuffix(".weight") + ".weight_scale"] = scale
                else:
                    tensors[name] = tensor
        save_file(tensors, FP8 / shard, metadata={"format": "pt"})
        for name, tensor in tensors.items():
            weight_map[name] = shard
            total_size += tensor.numel() * tensor.element_size()
        print(f"  saved {shard}", flush=True)
    config = json.loads((BASE / "config.json").read_text())
    config["quantization_config"] = {
        "quant_method": "fp8", "activation_scheme": "dynamic", "ignored_layers": ["lm_head"]
    }
    (FP8 / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    copy_tokenizer(BASE, FP8)
    for name in ("LICENSE.txt", "USE_POLICY.md"):
        shutil.copy2(BASE / name, FP8 / name)
    save_index(FP8, weight_map, total_size)


def restore_for_this_gpu() -> None:
    """Restore FP8 values to FP16 because the Quadro RTX 6000 lacks FP8 kernels."""
    if (CACHE / "model.safetensors.index.json").exists():
        return
    print("Preparing FP8 weights for FP16 computation on this GPU...", flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    index = json.loads((FP8 / "model.safetensors.index.json").read_text())
    weight_map, total_size = {}, 0
    for shard in sorted(set(index["weight_map"].values())):
        tensors = {}
        with safe_open(FP8 / shard, framework="pt", device="cpu") as reader:
            for name in reader.keys():
                if name.endswith(".weight_scale"):
                    continue
                tensor = reader.get_tensor(name)
                if tensor.dtype == torch.float8_e4m3fn:
                    scale = reader.get_tensor(name.removesuffix(".weight") + ".weight_scale")
                    tensor = (tensor.float() * scale).half()
                tensors[name] = tensor
                weight_map[name] = shard
                total_size += tensor.numel() * tensor.element_size()
        save_file(tensors, CACHE / shard, metadata={"format": "pt"})
    config = json.loads((FP8 / "config.json").read_text())
    config.pop("quantization_config", None)
    (CACHE / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    copy_tokenizer(FP8, CACHE)
    save_index(CACHE, weight_map, total_size)


def evaluate(model: Path, label: str, limit: int, batch_size: int,
             round_attention: bool = False) -> float:
    output = RESULTS / label
    output.mkdir(parents=True, exist_ok=True)
    print(f"Evaluating {label} on {limit} HellaSwag examples...", flush=True)
    if round_attention:
        subprocess.run([
            sys.executable, __file__, "--attention-worker", "--limit", str(limit),
            "--batch-size", str(batch_size),
        ], check=True)
    else:
        subprocess.run([
            sys.executable, "-m", "lm_eval", "--model", "hf",
            "--model_args", f"pretrained={model},dtype=float16,add_bos_token=True,use_kernels=False",
            "--tasks", "hellaswag", "--num_fewshot", "10",
            "--batch_size", str(batch_size), "--device", "cuda:0",
            "--limit", str(limit), "--output_path", str(output),
        ], check=True)
    if round_attention:
        score = json.loads((output / "score.json").read_text())["acc_norm"] * 100
        print(f"{label}: {score:.2f}%", flush=True)
        return score
    files = sorted(output.glob("**/results_*.json"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise RuntimeError(f"No result found in {output}")
    metrics = json.loads(files[-1].read_text())["results"]["hellaswag"]
    score = next(value for key, value in metrics.items() if key.startswith("acc_norm,")) * 100
    print(f"{label}: {score:.2f}%", flush=True)
    return score


def fp8_roundtrip(value: torch.Tensor, per_row: bool = False) -> torch.Tensor:
    """Round a tensor to E4M3FN with a scale, then return FP16 operands."""
    maximum = value.float().abs().amax(dim=-1, keepdim=True) if per_row else value.float().abs().max()
    scale = (maximum / 448).clamp(min=1e-12)
    return ((value.float() / scale).clamp(-448, 448)
            .to(torch.float8_e4m3fn).float() * scale).to(value.dtype)


def attention_worker(limit: int, batch_size: int) -> None:
    """Run HellaSwag with FP8 rounding at both attention matrix products."""
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    from transformers.models.llama import modeling_llama
    attention_calls = 0

    def rounded_attention(module, query, key, value, attention_mask,
                          scaling, dropout=0.0, **kwargs):
        nonlocal attention_calls
        attention_calls += 1
        key = modeling_llama.repeat_kv(key, module.num_key_value_groups)
        value = modeling_llama.repeat_kv(value, module.num_key_value_groups)
        query = fp8_roundtrip(query)
        key = fp8_roundtrip(key)
        value = fp8_roundtrip(value)
        outputs = []
        # Query blocks avoid materializing the full sequence-by-sequence matrix.
        for start in range(0, query.shape[-2], 128):
            stop = min(start + 128, query.shape[-2])
            scores = torch.matmul(query[..., start:stop, :], key.transpose(-1, -2)) * scaling
            if attention_mask is not None:
                scores = scores + attention_mask[..., start:stop, :]
            probabilities = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
            probabilities = fp8_roundtrip(probabilities, per_row=True)
            outputs.append(torch.matmul(probabilities, value))
        result = torch.cat(outputs, dim=-2).transpose(1, 2).contiguous()
        return result, None

    modeling_llama.eager_attention_forward = rounded_attention
    model = HFLM(pretrained=str(CACHE), dtype="float16", add_bos_token=True,
                 batch_size=batch_size, device="cuda:0", attn_implementation="eager",
                 use_kernels=False)
    result = lm_eval.simple_evaluate(model=model, tasks=["hellaswag"],
                                     num_fewshot=10, limit=limit, batch_size=batch_size)
    assert attention_calls > 0, "FP8 attention simulation was not used"
    metrics = result["results"]["hellaswag"]
    score = next(value for name, value in metrics.items() if name.startswith("acc_norm,"))
    output = RESULTS / "fp8-weights-attention-rounded"
    output.mkdir(parents=True, exist_ok=True)
    (output / "score.json").write_text(json.dumps({"limit": limit, "acc_norm": score}, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=300, help="Examples to score (default: 300)")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--attention-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.attention_worker:
        attention_worker(args.limit, args.batch_size)
        return
    if args.limit < 1 or args.batch_size < 1:
        parser.error("--limit and --batch-size must be positive")
    if not (BASE / "model.safetensors.index.json").exists():
        parser.error("Base model missing. Run ./setup.sh first.")
    if not torch.cuda.is_available():
        parser.error("CUDA unavailable. Run ./setup.sh first.")
    quantize()
    restore_for_this_gpu()
    base = evaluate(BASE, "base-fp16", args.limit, args.batch_size)
    fp8 = evaluate(CACHE, "fp8-weights-attention-rounded", args.limit,
                   args.batch_size, round_attention=True)
    print(f"FP8 minus FP16: {fp8 - base:+.2f} percentage points")


if __name__ == "__main__":
    main()
