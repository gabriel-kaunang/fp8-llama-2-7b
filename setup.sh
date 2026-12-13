#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p inputs outputs

python -m pip install 'torch==2.9.0' 'onnx==1.23.2' 'transformers==4.57.6' \
  'datasets==5.0.1' 'lm-eval==0.4.13' 'accelerate==1.16.0' huggingface_hub

if [[ ! -f inputs/llama-2-7b-base-fp16/model.safetensors.index.json ]]; then
  if ! hf download meta-llama/Llama-2-7b-hf --local-dir inputs/llama-2-7b-base-fp16 \
    --exclude '*.bin' --exclude '*.pth'
  then
    cat >&2 <<'EOF'
Hugging Face could not download meta-llama/Llama-2-7b-hf.
This is a gated model: accept Meta's access terms at
https://huggingface.co/meta-llama/Llama-2-7b-hf, then authenticate with:
  hf auth login
and rerun ./setup.sh.
EOF
    exit 1
  fi
fi

python - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA is unavailable"
print("Setup ready:", torch.cuda.get_device_name(0))
PY
