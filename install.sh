#!/bin/bash
# Installs Fluxxen on Linux. Safe to run again, for example after an update.
set -e
cd "$(dirname "$0")"

export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  echo "Installing uv, which manages Python for Fluxxen..."
  if command -v curl >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
  else
    wget -qO- https://astral.sh/uv/install.sh | sh
  fi
fi

[ -d .venv ] || uv venv --python 3.12
.venv/bin/python scripts/install_packages.py

echo
echo "Fluxxen is installed. Start it with: ./run.sh"
