---
title: Fluxxen M0 Spike
emoji: ⚡
colorFrom: yellow
colorTo: gray
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
startup_duration_timeout: 1h
models:
  - black-forest-labs/FLUX.1-schnell
  - black-forest-labs/FLUX.1-dev
  - city96/FLUX.1-schnell-gguf
  - city96/FLUX.1-dev-gguf
  - ostris/Flex.1-alpha
---

# Fluxxen M0: ZeroGPU spike

Throwaway Space that measures how quickly FLUX.1 Schnell and Dev load and switch on ZeroGPU.

1. Create a **private** Gradio Space on ZeroGPU hardware and upload the files in this folder.
2. Set the Space variable `FLUXXEN_STRATEGY` to `both`. This uses compact Q8 copies and needs no token.
3. Press **Run benchmark** and copy the timings JSON.
4. For the full-size comparison, accept the licences for [Schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell) and
   [Dev](https://huggingface.co/black-forest-labs/FLUX.1-dev), then add a read token from the same
   account as the Space secret `HF_TOKEN`.
5. Set `FLUXXEN_STRATEGY` to `swap`, then `cpu`, then `single`, and repeat the benchmark each time.

FLUX.1 Dev is non-commercial, including the ungated Q8 copy.

Check the page without a GPU or any models: `FLUXXEN_DRY_RUN=1 python app.py`

Do not accept Hugging Face's "Update Gradio" prompt: it changes `sdk_version`.
