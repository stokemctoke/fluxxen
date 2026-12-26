# Fluxxen for rented or remote NVIDIA GPUs. PyTorch brings its own CUDA, so the base image needs none.
FROM python:3.12-slim-bookworm

# CUDA 12.9 runs on drivers from version 570, which covers most rented machines and the RTX 50 series.
ARG TORCH=cu129

COPY --from=ghcr.io/astral-sh/uv:0.11.8 /uv /usr/local/bin/uv
WORKDIR /app
RUN python -m venv /venv
ENV PATH="/venv/bin:$PATH" PYTHONUNBUFFERED=1 UV_LINK_MODE=copy

# Before the app itself, so that a change to the app doesn't download everything again
COPY requirements.txt ./
COPY scripts/install_packages.py scripts/
RUN FLUXXEN_TORCH=$TORCH python scripts/install_packages.py && rm -rf /root/.cache

COPY . .
EXPOSE 7860
ENTRYPOINT ["scripts/docker-start.sh"]
