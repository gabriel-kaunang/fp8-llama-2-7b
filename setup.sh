#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python -m pip install 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cu124
python -m pip install safetensors 'lm-eval' transformers accelerate huggingface_hub

if [[ ! -f llama-2-7b-base-fp16/model.safetensors.index.json ]]; then
  hf download meta-llama/Llama-2-7b-hf --local-dir llama-2-7b-base-fp16 \
    --exclude '*.bin' '*.pth'
fi

python - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA is unavailable"
print("Setup ready:", torch.cuda.get_device_name(0))
PY
