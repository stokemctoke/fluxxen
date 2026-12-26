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

**What makes it different**

- **Your own LoRAs, found for you.** Give it your Hugging Face token and the FLUX.1 LoRAs on your account appear in
  a drop-down, private ones included.
- **It suits your graphics card.** From 12 to 32 GB and up, Fluxxen picks the right copy of the model by itself.
- **You always see progress.** The Stop button and the empty image fill with colour as each step finishes.
- **A magic wand for prompts.** It turns a few words into a detailed prompt, and Undo brings yours back.

**Try it first:** [Fluxxen on Hugging Face Spaces](https://huggingface.co/spaces/stokemctoke/fluxxen)

**Get started:** [Windows](#windows) · [Linux](#linux) · [Vast.ai and RunPod](#rented-gpus-vastai-and-runpod) ·
[Hugging Face Space](#hugging-face-space)

## Progress

| Milestone | Status |
|---|---|
| M0. Test model switching on Hugging Face ZeroGPU | Done: load the models together at startup |
| M1. Minimal app: prompt, Generate, image, history | Done: runs on rented GPUs and as a Hugging Face Space |
| M2. Setup panel: models, aspect ratios, image count, quality | Done: tested with both models on the Hugging Face Space |
| M3. Styles and advanced settings | Done: running on the Hugging Face Space, with FLUX.1 Krea added |
| M4. LoRAs | Done: tested with three LoRAs at once on the Hugging Face Space |
| M5. Prompt helper | Working on the Hugging Face Space, in review |
| M6. Local and rented GPU release | In progress: not yet tested on Windows or RunPod |

## What works now

- Type a prompt and press **Shift+Enter** or **Generate**. **Enter** adds a new line.
- The **magic wand** in the prompt box rewrites a short prompt with more detail, using a small language model
  (Qwen3.5-2B). Edit the result, click again for another version of your own words, or undo it. The model and its
  instructions are in [config/models.yaml](config/models.yaml).
- Each image shows its seed, model and time. Click a thumbnail to bring back an earlier one.
- **Download** gives you a PNG with its settings stored inside. **Download batch** puts a whole batch in one .zip file.
- **Stop** ends the job after the step it is on. In a batch, images that are already finished are kept.
  The button and the empty image box fill with the batch's colour as steps finish.
- **Setup** opens the main choices:
  - **Model:** Schnell (fast), Dev or Krea (both slower, non-commercial licence).
  - **Aspect Ratio:** square, portrait, landscape, or a custom size up to 2 megapixels.
  - **Steps:** Speed, Balanced, Quality or Custom. The first three are 2, 4 and 8 steps for Schnell, and 20, 28 and 50
    for Dev and Krea. Custom goes up to 12 for Schnell and 60 for the others.
  - **Images:** 1 to 4. A batch fills a grid one image at a time, each with its own seed. Click one to open it.
  - **Seed and guidance:** fix the seed to repeat an image. Guidance is only for Dev and Krea.
- **Styles** adds a look to your prompt, such as Cinematic or Watercolour. Choose several to combine them, and see
  the final prompt before you generate. To add your own, edit [config/styles.json](config/styles.json).
- **LoRAs** adds up to three FLUX.1 LoRAs, each with a weight from -2 to 2 (see below). **Remove**
  empties a slot. With your Hugging Face token, **your own LoRAs are found and listed for you**.
- **Use seed** copies an image's seed. **Reuse settings** brings back everything used to make it.
- **History** puts a coloured border round images made together. The colours are `BATCH_COLOURS` in
  [ui/theme.py](ui/theme.py).
- **Full size** shows the open image at its real size. Otherwise images shrink to fit the window.

## Install it on your computer

You need:

- an **NVIDIA graphics card with 12 GB of memory or more**
- about **40 GB of free disk space**, and about 14 GB more for each of Dev and Krea
- 32 GB of normal memory (RAM) is a sensible amount. We haven't measured the least it can run with.

The first start downloads about 23 GB, so it takes a while. After that it starts much faster. You don't need a
Hugging Face account unless you want your own LoRAs listed.

### Windows

1. Update your NVIDIA driver from [nvidia.com/drivers](https://www.nvidia.com/drivers). Fluxxen needs version 580 or newer.
2. On this page, choose **Code > Download ZIP**. Right-click the ZIP, choose **Extract All**, and open the new folder.
3. Double-click **install.bat**. If Windows says it protected your PC, choose **More info > Run anyway**.
4. When it says Fluxxen is installed, double-click **run.bat**. Your browser opens when it's ready.

To stop Fluxxen, close its black window.

### Linux

You need NVIDIA driver 570 or newer.

```
git clone https://github.com/stokemctoke/fluxxen
cd fluxxen
./install.sh
./run.sh
```

### After that

- **Your images** are saved in `outputs/`, in a folder for each day.
- **To update,** run `git pull` and then the installer again. If you used the ZIP, extract the new one into a new
  folder, move your `outputs`, `loras` and `hf_token.txt` across, and run the installer. Models aren't downloaded again.
- **Options** go after the command, such as `run.bat --port 7861` or `./run.sh --port 7861`:

| Option | What it does |
|---|---|
| `--port 7861` | Uses a different port |
| `--listen` | Lets other devices on your network connect |
| `--share` | Makes a temporary public link |
| `--password secret` | Asks for this password, with the user name `fluxxen` |
| `--models-dir D:\models` | Keeps downloaded models in this folder |
| `--copy Q6` | Chooses the model copy: `Q8`, `Q6` or `Q5` |
| `--lowvram`, `--no-lowvram` | Turns low-memory mode on or off |
| `--dry-run` | Shows the page with placeholder images, without downloading models |

With `--listen` or `--share`, anyone who can reach the page can use your GPU, so add a password.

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

## Rented GPUs: Vast.ai and RunPod

Choose one NVIDIA GPU with **32 GB** or more for full speed, or 12 GB at least.

There is a ready-made Docker image: `ghcr.io/stokemctoke/fluxxen:latest`. It keeps models, images and LoRAs in
`/workspace`, and always asks for a password. Choose your own by setting `FLUXXEN_PASSWORD`, or find the generated one
in the machine's log. The user name is `fluxxen`.

### RunPod

1. Under **Templates**, make a new one with the image `ghcr.io/stokemctoke/fluxxen:latest`.
2. Set the **container disk** to 20 GB and the **volume disk** to 60 GB, mounted at `/workspace`.
3. Under **Expose HTTP ports**, enter `7860`.
4. Add the environment variable `FLUXXEN_PASSWORD`, and `HF_TOKEN` if you want your own LoRAs listed. Use a RunPod
   secret for the token.
5. Deploy it on a machine with CUDA 12.8 or higher. When the log shows `Running on local URL`, choose
   **Connect > HTTP 7860**.

### Vast.ai

1. Make a template with the image `ghcr.io/stokemctoke/fluxxen:latest`, launch mode **Docker entrypoint**, and at
   least **80 GB** of disk.
2. Under **Docker options**, add `-p 7860:7860 -e FLUXXEN_PASSWORD=your-password`, and `-e HF_TOKEN=...` for your own LoRAs.
3. Rent a machine with a CUDA version of **12.8 or higher**. That comes from the machine's driver, so a different image
   doesn't change it.
4. When the log shows `Running on local URL`, open the address next to port 7860 in the machine's **IP & ports** list.

This address isn't encrypted, so use a password you don't use anywhere else.

**With Jupyter or SSH instead:** use a plain Ubuntu or Vast.ai base image and paste
[scripts/vast-setup.sh](scripts/vast-setup.sh) in as the on-start script. Then run this in the terminal and open the
`.gradio.live` link it prints:

```
cd /workspace/fluxxen && .venv/bin/python launch.py --share --password your-password
```

Download the images you want to keep before you destroy a machine. A stopped one still charges for storage.

## LoRAs

LoRAs made for FLUX.1 Dev, Schnell or Krea work with all three models, though they look best on the one they were
made for. Type `owner/name` or paste a Hugging Face link. If a repo holds several files, Fluxxen picks the finished
one and lets you choose another. LoRAs that don't fit the model are refused.

- **Your own LoRAs, listed for you.** Give Fluxxen your Hugging Face token and it finds the FLUX.1 LoRAs on your
  account, private ones included, and puts them in the drop-down. There is no list to keep. Only the names are
  fetched at startup: a LoRA is downloaded the first time you use it.
  - A LoRA is listed if its model page names FLUX.1 Dev, Schnell or Krea as the base model. If one is missing, type
    its `owner/name`. Restart Fluxxen to list new ones.
- **To add your token,** create one with **read** access at
  [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
  - **On your computer:** save it in a text file called `hf_token.txt` next to `app.py`, then restart. Git ignores
    this file. Keep it private.
  - **On a Space:** add it under **Settings > Variables and secrets** as a **secret** called `HF_TOKEN`.
  - **On a rented GPU:** set the environment variable `HF_TOKEN`.
- **Anyone who can open the page can use and see the names of your private LoRAs** while the token is set. A public
  Space ignores the token for this reason, but `--share` and `--listen` do not.
- **Files on your computer:** put `.safetensors` files in a folder called `loras` next to `app.py`, then restart.

## Hugging Face Space

Runs on ZeroGPU in normal mode, with Q6 copies so that Schnell, Dev and Krea all fit on the GPU together.
With the Q8 copies used before, a Schnell image took between 6 and 24 seconds, with the first run the slowest.
That includes waiting for a GPU, so it varies.

To run your own, duplicate the Space or upload these files to a new Gradio Space with **ZeroGPU** hardware. To have
GitHub update it whenever `master` changes, add a repository secret called `HF_TOKEN` with write access to the Space,
and a repository variable called `HF_SPACE` with its `owner/name`.

Never accept the "Update Gradio" prompt. It changes `sdk_version`, which must match `requirements.txt`.

## Licences

FLUX.1 Schnell is Apache-2.0. FLUX.1 Dev and FLUX.1 Krea are for non-commercial use only, whichever copy is used.

## More

- Tests: `python -m pytest tests` (needs `pytest`)
- ZeroGPU timings and findings: [docs/zerogpu-notes.md](docs/zerogpu-notes.md)
- The M0 test Space: [spikes/m0-zerogpu](spikes/m0-zerogpu)
