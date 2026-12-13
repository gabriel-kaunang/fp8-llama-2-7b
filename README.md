# Llama 2 7B FP8 ONNX

Ran this on RTX 5090, has FP8 support (https://www.techpowerup.com/gpu-specs/geforce-rtx-5090.c4216)

Exports Llama-2-7B base as FP8 E4M3FN ONNX graph and runs it with a custom backend. The FP8 graph includes FP8 operands for its matrix multiplications. The backend implements custom graph operations and uses CUDA and custom Triton kernels

## Setup

Authenticate with `hf auth login`, then run:

```bash
./setup.sh
```

## Export the FP8 model

This command exports the **FP8** ONNX graph and its external weights to `outputs/fp8-onnx/`:

```bash
python export_fp8_onnx.py
```

The FP8 graph and weights are written to `outputs/fp8-onnx/`. These generated artifacts are ignored by Git.

## Run FP8 HellaSwag

Score 256 zero-shot HellaSwag validation examples with the custom FP8 backend:

```bash
python run_fp8.py
```

The runner reports normalized accuracy, elapsed scoring time, and scored tokens per second.

## Benchmark

To compare FP16 with FP8, first export a separate **FP16 reference** graph and weights to `outputs/fp16-onnx/`:

```bash
python export_fp8_onnx.py --precision fp16
```

That command generates FP16. Doesn't replace or modify the FP8 graph in `outputs/fp8-onnx/`. Then run the comparison on the same custom backend and 256 HellaSwag examples:

```bash
python benchmark.py
```

The comparison below used an RTX 5090, 256 zero-shot HellaSwag questions, and one timed pass per batch size after warmup. Accuracy is comparable for both. Token throughput counts continuation tokens scored across the 1,024 answer choices.

| Candidate batch size | FP16 correct | FP16 scored tokens/s | FP8 correct | FP8 scored tokens/s | FP8 speedup |
|---:|---:|---:|---:|---:|---:|
| 16 | 173 / 256 | 2,854 | 174 / 256 | 3,937 | 1.38× |
| 32 | 173 / 256 | 2,708 | 174 / 256 | 3,800 | 1.40× |
| 64 | 173 / 256 | 2,558 | 174 / 256 | 3,359 | 1.31× |

These are measured results for this implementation and GPU. `benchmark.py` writes detailed timings and score checks to `outputs/benchmark-results.json`.
