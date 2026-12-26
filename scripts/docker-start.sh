#!/bin/bash
# Starts Fluxxen inside the Docker image. Everything worth keeping goes in /workspace.
set -e
mkdir -p /workspace/models /workspace/outputs /workspace/loras
ln -sfn /workspace/outputs /app/outputs
ln -sfn /workspace/loras /app/loras

# Rented machines are open to the internet, so there is always a password.
if [ -z "$FLUXXEN_PASSWORD" ]; then
  FLUXXEN_PASSWORD=$(python -c "import secrets; print(secrets.token_urlsafe(9))")
  export FLUXXEN_PASSWORD
  echo "Sign in with user name: fluxxen   password: $FLUXXEN_PASSWORD"
fi
exec python launch.py --listen --models-dir /workspace/models "$@"
