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
  - city96/FLUX.1-dev-gguf
  - QuantStack/FLUX.1-Krea-dev-GGUF
  - ostris/Flex.1-alpha
  - Qwen/Qwen3.5-2B
---

# Fluxxen

A Fooocus inspired clean and minimalist UI for the Flux series of models.

## IN PROGRESS

The first aim of the project is to get T2I working with the original Flux 1 Dev and Schnell models.
Schnell is the default. Dev and FLUX.1 Krea, a version of Dev made for more natural photos, are in the Setup panel.

| Milestone | Status |
|---|---|
| M0. Test model switching on Hugging Face ZeroGPU | Done: load the models together at startup |
| M1. Minimal app: prompt, Generate, image, history | Done: runs on rented GPUs and as a Hugging Face Space |
| M2. Setup panel: models, aspect ratios, image count, quality | Done: tested with both models on the Hugging Face Space |
| M3. Styles and advanced settings | Done: running on the Hugging Face Space, with FLUX.1 Krea added |
| M4. LoRAs | Done: tested with three LoRAs at once on the Hugging Face Space |
| M5. Prompt helper | Built, not yet tested on a GPU |
| M6. Local and rented GPU release | Not started |

## What works now

- Type a prompt and press **Enter** or **Generate**. **Shift+Enter** adds a new line.
- Each image shows its seed, model and time. Click a thumbnail to bring back an earlier one.
- **Download** gives you a PNG with its settings stored inside.
- **Stop** ends the job after the step it is on. In a batch, images that are already finished are kept.
  The button fills with the batch's colour as steps finish.
- **Setup** opens the main choices:
  - **Model:** Schnell (fast), Dev or Krea (both slower, non-commercial licence).
  - **Shape:** square, portrait, landscape, or a custom size up to 2 megapixels.
  - **Quality:** Speed, Balanced or Quality. That is 2, 4 or 8 steps for Schnell and 20, 28 or 50 for Dev and Krea.
    Custom lets you choose up to 12 for Schnell and 60 for the others.
  - **Images:** 1 to 4. A batch fills a grid one image at a time, each with its own seed. Click one to open it.
- **Styles** adds a look to your prompt, such as Cinematic or Watercolour. Choose several to combine them, and see
  the final prompt before you generate. To add your own, edit [config/styles.json](config/styles.json).
- **LoRAs** adds up to three FLUX.1 LoRAs, each with a weight from -2 to 2 (see below). **Remove**
  empties a slot.
- **Prompt helper** rewrites a short prompt with more detail, using a small language model (Qwen3.5-2B). Switch it
  on, press Generate, and the new prompt appears for you to edit. It is written once per prompt, unless you press
  **Write a new version**. The model and its instructions are in [config/models.yaml](config/models.yaml).
- **Advanced** has the seed, for repeating an image, and guidance, which Dev and Krea use.
- **Use seed** copies an image's seed. **Reuse settings** brings back everything used to make it.
- **History** puts a coloured border round images made together. The colours are `BATCH_COLOURS` in
  [ui/theme.py](ui/theme.py).
- **Full size** shows the open image at its real size. Otherwise images shrink to fit the window.

## Run it locally

Simple installers come with M6. For now you need Python 3.12 and [uv](https://docs.astral.sh/uv/):

```
uv venv --python 3.12
uv pip install -r requirements.txt
uv run --no-project launch.py
```

Then open http://127.0.0.1:7860. The first start downloads about 23 GB, and needs no Hugging Face token.
Images are saved in `outputs/`, in a folder for each day.

- **GPU:** NVIDIA, 12 GB or more. The app picks a copy of the model and a mode to suit the card (see below).
- **No GPU:** add `--dry-run` to try the page with placeholder images.
- **Other options:** `--port`, `--listen`, `--share`, `--copy` (`Q8`, `Q6` or `Q5`), `--lowvram`
  and `--no-lowvram`. With `--listen` or `--share`, anyone who
  can reach the page can use your GPU.

### What each card uses

| Card memory | Copy | Mode | Tested with this setup |
|---|---|---|---|
| 32 GB | Q8 | Normal | RTX 5090: 2.5 s |
| 24 GB | Q8 | Low-memory | RTX 3090: 28.1 s, 13.2 GiB peak |
| 16 GB | Q6 | Low-memory | Not tested on a 16 GB card |
| 12 GB | Q5 | Low-memory | RTX 3060: 45.8 s, 9.5 GiB peak |

Times are for one 1024×1024 Schnell image. Low-memory mode keeps the models in normal memory (RAM) and moves
each part to the GPU when it is needed. Q6 also runs on the 3060, but its 11.3 GiB peak leaves little room.

Outside ZeroGPU, one model is loaded at a time. The first image after switching takes longer, and the first
use of Dev or Krea downloads it (about 13 GB for Q8). The prompt helper is another 4.6 GB, the first time
you use it. Larger custom sizes also need more memory than the table shows.

## Run it on Vast.ai

Works on an RTX 5090 whose driver supports CUDA 12.8. A one-line start comes with M6.

1. Make a template with a plain Ubuntu or Vast.ai base image, Jupyter + SSH access and at least **80 GB** of
   disk. Paste [scripts/vast-setup.sh](scripts/vast-setup.sh) in as the on-start script.
2. Rent a machine with one NVIDIA GPU (**32 GB** for full speed, 12 GB at least) and a CUDA version of **12.8 or higher**. That
   version comes from the machine's driver, so choosing a different Docker image doesn't change it.
3. When setup has finished, start the app from the Jupyter terminal:

```
cd /workspace/fluxxen && ~/.local/bin/uv run --no-project launch.py --share
```

4. Open the `.gradio.live` link it prints. The link has no password and passes through Gradio's servers, so
   don't share it.
5. Download any images you want to keep, then destroy the instance. A stopped one still charges for storage.

To avoid the public link, leave out `--share`. Then run Vast.ai's SSH command **on your own computer** with
`-L 7860:127.0.0.1:7860` added to the end, and open http://127.0.0.1:7860.

## LoRAs

LoRAs made for FLUX.1 Dev, Schnell or Krea work with all three models, though they look best on the one they were
made for. Type `owner/name` or paste a Hugging Face link. If a repo holds several files, Fluxxen picks the finished
one and lets you choose another. LoRAs that don't fit the model are refused.

- **Your own private LoRAs** need a Hugging Face token with **read** access, given as `HF_TOKEN`. They then appear
  in the list. On a Space, add it under **Settings > Variables and secrets** as a **secret**. Elsewhere, set it
  before starting the app: `export HF_TOKEN=...`
- **Anyone who can open the page can use and see the names of your private LoRAs** while the token is set. A public
  Space ignores the token for this reason, but `--share` and `--listen` do not.
- **Files on your computer:** put `.safetensors` files in a folder called `loras` next to `app.py`, then restart.

## Hugging Face Space

Runs on ZeroGPU in normal mode, with Q6 copies so that Schnell, Dev and Krea all fit on the GPU together.
With the Q8 copies used before, a Schnell image took between 6 and 24 seconds, with the first run the slowest.
That includes waiting for a GPU, so it varies.

Never accept the "Update Gradio" prompt. It changes `sdk_version`, which must match `requirements.txt`.

## Licences

FLUX.1 Schnell is Apache-2.0. FLUX.1 Dev and FLUX.1 Krea are for non-commercial use only, whichever copy is used.

## More

- Tests: `python -m pytest tests` (needs `pytest`)
- ZeroGPU timings and findings: [docs/zerogpu-notes.md](docs/zerogpu-notes.md)
- The M0 test Space: [spikes/m0-zerogpu](spikes/m0-zerogpu)
