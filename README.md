---
title: Fluxxen
emoji: 🎨
colorFrom: yellow
colorTo: gray
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
startup_duration_timeout: 1h
models:
  - city96/FLUX.1-schnell-gguf
  - ostris/Flex.1-alpha
---

# Fluxxen

A Fooocus inspired clean and minimalist UI for the Flux series of models.

## IN PROGRESS

The first aim of the project is to get T2I working with the original Flux 1 Dev and Schnell models.
Schnell is the default, and the only model in the app so far. Dev arrives with the Setup panel (M2).

| Milestone | Status |
|---|---|
| M0. Test model switching on Hugging Face ZeroGPU | Done: load both models together as Q8 copies |
| M1. Minimal app: prompt, Generate, image, history | Built and tested in dry-run mode, not yet run on a GPU |
| M2. Setup panel: models, aspect ratios, image count, quality | Not started |
| M3. Styles and advanced settings | Not started |
| M4. LoRAs | Not started |
| M5. Prompt helper | Not started |
| M6. Local and rented GPU release | Not started |

## What works now

- Type a prompt and press **Enter** or **Generate**. **Shift+Enter** adds a new line.
- Each image shows its seed, model and time. Click a thumbnail to bring back an earlier one.
- **Download** gives you a PNG with its settings stored inside.
- **Stop** gives you the page back straight away. The GPU still finishes the image it was working on.

## Run it locally

Simple installers come with M6. For now you need Python 3.12 and [uv](https://docs.astral.sh/uv/):

```
uv venv --python 3.12
uv pip install -r requirements.txt
uv run --no-project launch.py
```

Then open http://127.0.0.1:7860. The first start downloads about 23 GB, and needs no Hugging Face token.
Images are saved in `outputs/`, in a folder for each day.

- **GPU:** NVIDIA. Cards with less than 28 GB of memory automatically use a slower low-memory mode, which
  has not been tested yet.
- **No GPU:** add `--dry-run` to try the page with placeholder images.
- **Other options:** `--port`, `--listen`, `--share` and `--lowvram`. With `--listen` or `--share`, anyone who
  can reach the page can use your GPU.

## Run it on Vast.ai

Not tested yet. A one-line start comes with M6.

1. Rent an instance with one NVIDIA GPU with **32 GB or more**, a CUDA version of **13.0 or higher**, and at
   least **60 GB** of disk. Any Ubuntu or PyTorch template with SSH access works.
2. Connect using the SSH command Vast.ai gives you, with `-L 7860:127.0.0.1:7860` added to the end.
   This makes the page available on your own computer without opening it to the internet.
3. On the instance, run:

```
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.local/bin/env
git clone -b build/m1-minimal-app https://github.com/stokemctoke/fluxxen
cd fluxxen
uv venv --python 3.12
uv pip install -r requirements.txt
uv run --no-project launch.py
```

4. When it says it is running, open http://127.0.0.1:7860 on your own computer.
5. Download any images you want to keep, then destroy the instance. A stopped one still charges for storage.

## Hugging Face Space

Never accept the "Update Gradio" prompt. It changes `sdk_version`, which must match `requirements.txt`.

## Licences

FLUX.1 Schnell is Apache-2.0. FLUX.1 Dev is for non-commercial use only, whichever copy is used.

## More

- Tests: `python -m pytest tests` (needs `pytest`)
- ZeroGPU timings and findings: [docs/zerogpu-notes.md](docs/zerogpu-notes.md)
- The M0 test Space: [spikes/m0-zerogpu](spikes/m0-zerogpu)
