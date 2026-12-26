"""Turn a request into images."""

from dataclasses import dataclass, replace
from pathlib import Path

from PIL import Image, ImageDraw

from .models import MODELS
from .styles import apply_styles

MAX_SEED = 2**32 - 1

# ZeroGPU time besides the steps: moving weights to a fresh worker, text encoding, decoding.
OVERHEAD_SECONDS = 12

# Each LoRA takes time to load and slows every step. Cautious guesses until measured.
LORA_SECONDS = 4
LORA_SLOWDOWN = 0.25


@dataclass(frozen=True)
class GenerationRequest:
    prompt: str
    model: str
    width: int
    height: int
    steps: int
    guidance: float
    seed: int
    count: int = 1
    styles: tuple = ()
    loras: tuple = ()

    @property
    def final_prompt(self):
        """What the model is given."""
        return apply_styles(self.prompt, self.styles)

    def each(self):
        """One request per image, each with its own seed, so any image can be made again on its own."""
        return [replace(self, seed=(self.seed + i) % (MAX_SEED + 1), count=1) for i in range(self.count)]


class Stopped(Exception):
    pass


def estimate_seconds(request, stop_file=None, steps_file=None):
    """GPU time to reserve on ZeroGPU for one image. Shorter reservations wait less in the queue."""
    megapixels = request.width * request.height / 1024**2
    # Time grows faster than the number of pixels.
    step_time = MODELS[request.model].seconds_per_step * max(megapixels, 0.5) ** 1.5
    step_time *= 1 + LORA_SLOWDOWN * len(request.loras)
    return round(OVERHEAD_SECONDS + LORA_SECONDS * len(request.loras) + request.steps * step_time + 1)


def note_step(steps_file):
    with open(steps_file, "ab") as file:
        file.write(b".")


def generate(request, manager, stop_file=None, steps_file=None):
    """Make one image, or return None if `stop_file` appears first. `steps_file` grows by a byte per step.

    Files work everywhere: on ZeroGPU this runs in another process, which can't see our variables.
    """
    import torch

    def check(pipe=None, step=None, timestep=None, kwargs=None):
        if stop_file and Path(stop_file).exists():
            raise Stopped
        if step is not None and steps_file:
            note_step(steps_file)
        return kwargs or {}

    with manager.lock:
        try:
            check()
            pipe = manager.ensure(request.model)
            manager.use_loras(request.loras)
            max_length = MODELS[request.model].max_sequence_length
            encoded = manager.encode(request.final_prompt, max_length, request.loras)
            check()
            return pipe(
                **encoded,
                width=request.width,
                height=request.height,
                num_inference_steps=request.steps,
                guidance_scale=request.guidance,
                max_sequence_length=max_length,
                generator=torch.Generator("cpu").manual_seed(request.seed),
                callback_on_step_end=check,
            ).images[0]
        except Stopped:
            manager.release()
            return None
        except Exception:
            manager.release()
            raise


def generate_placeholder(request):
    """Stand-in image for dry-run mode. The colour follows the seed."""
    image = Image.new("HSV", (request.width, request.height), (request.seed % 256, 110, 90)).convert("RGB")
    text = f"DRY RUN\n\n{request.final_prompt[:60]}\nseed {request.seed}"
    ImageDraw.Draw(image).multiline_text(
        (request.width / 2, request.height / 2), text, fill="#F4F6F8", anchor="mm", align="center", font_size=32
    )
    return image
