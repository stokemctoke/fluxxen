#!/bin/bash
# Installs Fluxxen on a rented Vast.ai GPU. Paste it into a template's on-start script.
set -e

# Plain images may not include these
if ! command -v git >/dev/null || ! command -v curl >/dev/null; then
  apt-get update && apt-get install -y git curl ca-certificates
fi

mkdir -p /workspace && cd /workspace

curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

[ -d fluxxen ] || git clone -b build/m1-minimal-app https://github.com/stokemctoke/fluxxen
cd fluxxen
[ -d .venv ] || uv venv --python 3.12

# Same packages as requirements.txt, with PyTorch built for CUDA 12.9.
# Many hosts have CUDA 12.8 drivers, which can't run the default CUDA 13.0 build.
grep -vE '^(torch|cuda-|nvidia-|triton)' requirements.txt > /tmp/req-cu129.txt
grep -E '^torch==' requirements.txt >> /tmp/req-cu129.txt
uv pip install --torch-backend=cu129 -r /tmp/req-cu129.txt

echo "Fluxxen is installed."
