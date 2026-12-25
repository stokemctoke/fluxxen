# ZeroGPU notes (M0)

**Update, 2026-12-25:** the Space now loads Q6 copies of Schnell, Dev and FLUX.1 Krea together, about 40 GB with
the shared parts. Three Q8 copies would pass the 45 GB limit below. Stoke saw no loss of quality with Q6.

**Recommendation: load Q8 copies of Schnell and Dev together (`both`).** Switching moves no weights, both
models fit with about 10 GB to spare, and Stoke rated the image quality excellent. The full-size modes
(`swap`, `cpu`, `single`) were not measured, because `both` already removes the problem they work around.

## What we know before measuring

From the [ZeroGPU docs](https://huggingface.co/docs/hub/spaces-zerogpu), the source of `spaces` 0.53.0 and 0.52.1 (the version Spaces install)
and the file lists of both model repos (checked 2026-12-23):

- **Schnell and Dev share everything except the transformer.** Their text encoder and VAE weights are
  byte-identical, so a switch only has to replace the transformer (23.8 GB), and only one copy of
  the other parts (about 10 GB) is needed.
- **Both full-size models do not fit on `large` together:** about 58 GB against 48 GB. If more than about 45 GB is
  placed on CUDA at startup, `spaces` silently defaults to `xlarge`, which costs twice the quota.
- **Q8 copies of both should fit:** 12.7 GB each plus about 10 GB shared is about 35 GB, below both limits.
- **No token is needed for the Q8 route.** The GGUF files are ungated, and `ostris/Flex.1-alpha` carries
  the same text encoder and VAE files as the gated repos. Dev is still non-commercial.
- **Schnell and Dev need different schedulers,** so a switch must change the scheduler too.
- **GPU workers are forked from the main process and reused while warm.** A model moved inside a worker
  stays there for the next request if that worker is reused, but never reaches the main process.
- **Weights placed on CUDA at startup are packed to disk once,** and every new worker loads the whole pack.

## Options from the spec

| Option | Verdict so far |
|---|---|
| a. Reload in the main process | Rejected from the source. A warm worker keeps the old model, and the startup pack is still loaded into every new worker. |
| b. Keep the other model on CPU, move it inside the GPU function | Best full-size option. Coded as `swap` and `cpu`, not measured. |
| c. One Space per model | Not needed. Coded as `single`, not measured. |
| d. Q8 copies of both, always loaded (not in the spec) | **Recommended.** Nothing moves on a switch. Measured as `both`. |

`swap` puts Schnell on CUDA at startup, so the default model should start fastest; a fresh worker asked
for Dev loads Schnell first and then drops it. `cpu` treats both models equally.

## Measurements

`both` mode on ZeroGPU `large`, 1024x1024, one image per run, 2026-12-23:

| Run | Worker | Wait before start | Generate | Total |
|---|---|---|---|---|
| Schnell, 4 steps | fresh | 6.18 s | 4.35 s | 10.62 s |
| Dev, 50 steps | fresh | 2.61 s | 44.89 s | 47.57 s |
| Schnell, 4 steps | fresh | 2.98 s | 4.28 s | 7.31 s |
| Schnell, 4 steps | reused | 0.11 s | 3.64 s | 3.80 s |

- Peak GPU memory was 38.2 GB in every run.
- A fresh worker adds about 3 to 6 s of waiting, whichever model is used. A reused one adds almost nothing.
- Dev takes about 0.9 s per step, so step count decides its cost.
- The startup before these runs took 77.0 s, plus packing.

First start of `both` on 2026-12-23, including downloads: Schnell 32.0 s, Dev 27.3 s, shared parts 18.2 s.
The startup pack was 35.3 GB. From container start to `RUNNING` took about 2 minutes, after a 1 minute build.
The Space reported 104 GB of RAM (62 GB in use after loading) and 1.6 TB of free disk.

## Build notes

Spaces install their own `spaces` (0.52.1 here) and `gradio[oauth,mcp]`. Pinning a different `spaces`, or
a `pydantic` newer than those extras allow, breaks the build. `requirements.txt` is resolved to match.

## Still to check in later milestones

- How Dev looks at fewer steps, for the Speed and Balanced presets.
- Whether FLUX.1 LoRAs work on the Q8 models.
- Whether Stop interrupts a running GPU job.
