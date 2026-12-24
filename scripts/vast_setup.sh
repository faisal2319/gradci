#!/usr/bin/env bash
set -euo pipefail

echo "=== GradCI Vast.ai Environment Setup ==="
nvidia-smi

python3 -m pip install --upgrade pip
pip install -r requirements-vast.txt
pip install -e .

if [[ -n "${HF_TOKEN:-}" ]]; then
  huggingface-cli login --token "${HF_TOKEN}" --add-to-git-credential
else
  echo "NOTE: HF_TOKEN not set. Public Qwen2.5 models work without a token; set HF_TOKEN to push checkpoints or pull gated Llama models."
fi

echo "=== Running quick unit tests ==="
pytest -q

echo "=== Setup complete! ==="
