"""Turn a request into images."""

from dataclasses import dataclass

from PIL import Image, ImageDraw

from .models import MODELS

MAX_SEED = 2**32 - 1

# ZeroGPU time besides the steps: moving weights to a fresh worker, text encoding, decoding.
OVERHEAD_SECONDS = 12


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

    def seeds(self):
        """One seed per image, so each image can be made again on its own."""
        return [(self.seed + i) % (MAX_SEED + 1) for i in range(self.count)]


def estimate_seconds(request):
    """GPU time to reserve on ZeroGPU. Shorter reservations wait less in the queue."""
    megapixels = request.width * request.height / 1024**2
    step_time = MODELS[request.model].seconds_per_step * max(megapixels, 0.5)
    return round(OVERHEAD_SECONDS + request.count * (request.steps * step_time + 1))


def generate(request, manager):
    import torch

    pipe = manager.ensure(request.model)
    return [
        pipe(
            request.prompt,
            width=request.width,
            height=request.height,
            num_inference_steps=request.steps,
            guidance_scale=request.guidance,
            max_sequence_length=MODELS[request.model].max_sequence_length,
            generator=torch.Generator("cpu").manual_seed(seed),
        ).images[0]
        for seed in request.seeds()
    ]


def generate_placeholder(request):
    """Stand-in images for dry-run mode. The colour follows the seed."""
    images = []
    for seed in request.seeds():
        image = Image.new("HSV", (request.width, request.height), (seed % 256, 110, 90)).convert("RGB")
        text = f"DRY RUN\n\n{request.prompt[:60]}\nseed {seed}"
        ImageDraw.Draw(image).multiline_text(
            (request.width / 2, request.height / 2), text, fill="#F4F6F8", anchor="mm", align="center", font_size=32
        )
        images.append(image)
    return images
