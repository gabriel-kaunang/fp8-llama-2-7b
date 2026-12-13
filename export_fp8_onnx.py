"""Build the typed Llama 2 base FP8 graph from the local checkpoint."""
import os
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
import torch
from onnx import TensorProto as T, helper as h

BASE = Path(__file__).resolve().parent
from transformers import AutoModelForCausalLM

MODEL = BASE / "inputs/llama-2-7b-base-fp16"
DOMAIN = "research.llama.fp8"
ARTIFACT = BASE / "outputs/fp8-onnx"


def quantize_rows(x):
    value = x.float()
    scale = (value.abs().amax(-1, keepdim=True) / 448).clamp_min(1e-12)
    return (value / scale).clamp(-448, 448).to(torch.float8_e4m3fn), scale


@torch.inference_mode()
def export(folder, precision="fp8"):
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16,
                                                  device_map="cuda" if precision == "fp8" else "cpu").eval()
    nodes, weights, types = [], [], []
    data = (folder / "weights.bin").open("wb")

    def weight(name, tensor):
        tensor = tensor.detach().cpu().contiguous()
        is_fp8 = tensor.dtype == torch.float8_e4m3fn
        array = (tensor.view(torch.uint8) if is_fp8 else tensor).numpy()
        proto = onnx.numpy_helper.from_array(array, name)
        if is_fp8:
            proto.data_type = T.FLOAT8E4M3FN
        onnx.external_data_helper.set_external_data(proto, "weights.bin", data.tell(), array.nbytes)
        data.write(memoryview(array).cast("B"))
        proto.ClearField("raw_data")
        weights.append(proto)
        return name

    def op(name, kind, inputs, outputs, **attrs):
        names = [name] if len(outputs) == 1 else [f"{name}.{i}" for i in range(len(outputs))]
        standard = kind in {"Add", "Mul", "Softmax", "MatMul"}
        nodes.append(h.make_node(kind, inputs, names, name=name,
                                 domain="" if standard else DOMAIN, **attrs))
        for out, dtype in zip(names, outputs):
            types.append(h.make_tensor_value_info(out, dtype, None))
        return names[0] if len(names) == 1 else names

    x = op("embedding", "Embedding", ["ids", weight("embedding.weight", model.model.embed_tokens.weight)], [T.FLOAT16])
    freq = weight("inverse_frequency", model.model.rotary_emb.inv_freq.float())
    for i, layer in enumerate(model.model.layers):
        prefix = f"block.{i}."
        def emit(name, kind, inputs, outputs, **attrs):
            return op(prefix + name, kind, inputs, outputs, **attrs)
        def norm(name, x, module):
            return emit(name, "RMSNorm", [x, weight(prefix + name + ".weight", module.weight)],
                        [T.FLOAT16], epsilon=module.variance_epsilon)
        def quant(name, x):
            return emit(name, "QuantizeRows", [x], [T.FLOAT8E4M3FN, T.FLOAT])
        def project(name, module, inputs, dtype):
            w, ws = quantize_rows(module.weight)
            acc = emit(name, "FP8MatMul", [inputs[0], weight(prefix + name + ".weight", w.T)], [T.FLOAT])
            return emit(name + ".rescale", "Rescale", [acc, inputs[1], weight(prefix + name + ".scale", ws.flatten())], [dtype])
        a = layer.self_attn
        if precision == "fp16":
            def linear(name, value, module):
                return emit(name, "MatMul", [value, weight(prefix + name + ".weight", module.weight.T)], [T.FLOAT16])

            inp = norm("input_norm", x, layer.input_layernorm)
            heads = []
            for name in ("q", "k", "v"):
                value = linear(name, inp, getattr(a, name + "_proj"))
                head = emit(name + ".heads", "SplitHeads", [value], [T.FLOAT16], heads=model.config.num_attention_heads)
                if name != "v":
                    head = emit(name + ".rope", "RoPE", [head, freq], [T.FLOAT16])
                heads.append(head)
            ctx = emit("attention", "CausalAttention", heads, [T.FLOAT16], factor=a.scaling)
            x = emit("attention_residual", "Add", [x, linear("o", ctx, a.o_proj)], [T.FLOAT16])
            inp = norm("post_norm", x, layer.post_attention_layernorm)
            gate = linear("gate", inp, layer.mlp.gate_proj)
            up = linear("up", inp, layer.mlp.up_proj)
            gated = emit("gated", "SiLUMul", [gate, up], [T.FLOAT16])
            x = emit("mlp_residual", "Add", [x, linear("down", gated, layer.mlp.down_proj)], [T.FLOAT16])
            continue
        inp = quant("attention_input", norm("input_norm", x, layer.input_layernorm))
        heads = []
        for name in ("q", "k", "v"):
            value = project(name, getattr(a,name+"_proj"), inp, T.FLOAT)
            codes, scale = quant(name+".quant", value)
            head = emit(name+".heads", "SplitHeads", [codes], [T.FLOAT8E4M3FN], heads=model.config.num_attention_heads)
            scale = emit(name+".scale_heads", "HeadScale", [scale], [T.FLOAT])
            if name != "v":
                rotated = emit(name+".rope", "RoPE", [head, scale, freq], [T.FLOAT16])
                head, scale = quant(name+".post_rope", rotated)
            heads.append((head,scale))
        (q,qs),(k,ks),(v,vs) = heads
        kt = emit("key_transpose", "TransposeLast", [k], [T.FLOAT8E4M3FN])
        scores = emit("qk", "FP8MatMul", [q,kt], [T.FLOAT])
        scores = emit("scores", "CausalScores", [scores,qs,ks], [T.FLOAT], factor=a.scaling)
        probs = emit("probs", "Softmax", [scores], [T.FLOAT], axis=-1)
        vt = emit("value_scale_transpose", "TransposeLast", [vs], [T.FLOAT])
        probs, ps = quant("prob_quant", emit("weighted_probs", "Mul", [probs,vt], [T.FLOAT]))
        ctx = emit("pv", "FP8MatMul", [probs,v], [T.FLOAT])
        ctx = emit("context", "MergeContext", [ctx,ps], [T.FLOAT16])
        o = project("o", a.o_proj, quant("o_input",ctx), T.FLOAT16)
        x = emit("attention_residual", "Add", [x,o], [T.FLOAT16])
        inp = quant("mlp_input", norm("post_norm", x, layer.post_attention_layernorm))
        gate = project("gate",layer.mlp.gate_proj,inp,T.FLOAT)
        up = project("up",layer.mlp.up_proj,inp,T.FLOAT)
        product = emit("gated", "SiLUMul", [gate,up], [T.FLOAT])
        down = project("down",layer.mlp.down_proj,quant("down_input",product),T.FLOAT16)
        x = emit("mlp_residual", "Add", [x,down], [T.FLOAT16])
    x = op("last", "LastToken", [x], [T.FLOAT16])
    x = op("final_norm", "RMSNorm", [x,weight("norm.weight",model.model.norm.weight)],
           [T.FLOAT16], epsilon=model.model.norm.variance_epsilon)
    if precision == "fp16":
        op("logits", "MatMul", [x, weight("head.weight", model.lm_head.weight.T)], [T.FLOAT16])
    else:
        codes, scale = op("head.input", "QuantizeRows", [x], [T.FLOAT8E4M3FN, T.FLOAT])
        w, ws = quantize_rows(model.lm_head.weight)
        acc = op("head.matmul", "FP8MatMul", [codes, weight("head.weight", w.T)], [T.FLOAT])
        op("logits", "Rescale", [acc, scale, weight("head.scale", ws.flatten())], [T.FLOAT16])
    data.close()
    graph = h.make_graph(nodes,f"Llama2_7B_Base_{precision.upper()}",
        [h.make_tensor_value_info("ids",T.INT64,["batch","sequence"])],
        [h.make_tensor_value_info("logits",T.FLOAT16,["batch",model.config.vocab_size])],
        weights,value_info=types[:-1])
    proto = h.make_model(graph,opset_imports=[h.make_opsetid("",18),h.make_opsetid(DOMAIN,1)])
    target = folder / "model.onnx"
    onnx.save(proto,target)
    onnx.checker.check_model(str(target))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--precision", choices=["fp8", "fp16"], default="fp8")
    args = parser.parse_args()
    ARTIFACT = (args.output or BASE / "outputs" / (args.precision + "-onnx")).resolve()
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    if ARTIFACT.exists():
        raise SystemExit(f"Export already exists: {ARTIFACT}")
    with TemporaryDirectory(dir=ARTIFACT.parent) as tmp:
        folder = Path(tmp) / "artifact"
        folder.mkdir()
        export(folder, args.precision)
        os.rename(folder, ARTIFACT)
    print(ARTIFACT / "model.onnx")
