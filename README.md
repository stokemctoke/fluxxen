# Fluxxen

A Fooocus inspired clean and minimalist UI for the Flux series of models.

## IN PROGRESS

The first aim of the project is to get T2I working with the original Flux 1 Dev and Schnell models.
Schnell is the default. There is no usable app yet.

Tests on Hugging Face ZeroGPU favour compact Q8 copies of both models. They are about half the size, need no
Hugging Face token, and fit on the GPU together, so there is no wait to switch. A 1024x1024 image took about
4 s with Schnell (4 steps) and 45 s with Dev (50 steps), plus up to 6 s of startup.

Flux 1 Dev is for non-commercial use only, whichever copy is used.

| Milestone | Status |
|---|---|
| M0. Test model switching on Hugging Face ZeroGPU | Measured, awaiting review: load both models together as Q8 copies |
| M1. Minimal app: prompt, Generate, image, history | Not started |
| M2. Setup panel: models, aspect ratios, image count, quality | Not started |
| M3. Styles and advanced settings | Not started |
| M4. LoRAs | Not started |
| M5. Prompt helper | Not started |
| M6. Local and rented GPU release | Not started |

- Test Space and how to run it: [spikes/m0-zerogpu](spikes/m0-zerogpu)
- Findings so far: [docs/zerogpu-notes.md](docs/zerogpu-notes.md)
