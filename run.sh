#!/bin/bash
# Starts Fluxxen and opens it in your browser. Options are passed on, such as: ./run.sh --port 7861
set -e
cd "$(dirname "$0")"
[ -f .venv/.installed ] || ./install.sh
exec .venv/bin/python launch.py --open "$@"
