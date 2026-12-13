# Llama-2-7B-Base FP8 simulation

## Files

- `llama-2-7b-base-fp16/`: official Llama 2 7B base checkpoint.
- `llama-2-7b-fp8/`: FP8 E4M3FN checkpoint made from that base model.
- `setup.sh`: install dependencies and download the base model.
- `run.py`: make the FP8 checkpoint if needed, then compare both models.
- `results/`: HellaSwag scores and previous run logs.
- `.cache/fp8-restored-fp16/`: temporary FP16 computation copy of the FP8 weights.

## Run

To run the 300-example comparison:

```bash
python run.py
```

For a quicker check, use `python run.py --limit 32`. The default batch size is 4;
change it with `--batch-size` if needed.

## Sampled HellaSwag results

Sampled 300 HellaSwag validation examples because I don't have much time. The base FP16 model and the FP8 simulation both scored ~70% on the same examples. Run took ~13 minutes. These are sample results, not scores for the full HellaSwag dataset.

The metric is HellaSwag 10-shot length-normalized accuracy. Both models score the same examples. 

I ran this on a Quadro RTX 6000, which can't execute FP8 kernels (see: https://www.techpowerup.com/gpu-specs/quadro-rtx-6000.c3307), so the saved FP8 weight values are converted to FP16 before inference. The runner now also rounds Q and K before Q×K, and attention probabilities and V before P×V. The matrix multiplications still use FP16, and the KV cache is not FP8. This measures simulated rounding effects, not FP8 speed.

Other quantization work sometimes omit quantizing certain ops/layers so I wanna see how well Llama-2-7b base performs on full FP8 inputs and weights

TODO: Run on FP8 GPU
