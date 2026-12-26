#!/bin/bash
# Installs Fluxxen on a rented GPU with a plain Ubuntu image. Paste it into a Vast.ai template's on-start script.
set -e

# Plain images may not include these
if ! command -v git >/dev/null || ! command -v curl >/dev/null; then
  apt-get update && apt-get install -y git curl ca-certificates
fi

mkdir -p /workspace && cd /workspace
[ -d fluxxen ] || git clone https://github.com/stokemctoke/fluxxen
cd fluxxen
./install.sh
