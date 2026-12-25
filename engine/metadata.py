"""Settings stored inside each PNG."""

import json

from PIL import Image
from PIL.PngImagePlugin import PngInfo

from .models import MODELS

KEY = "fluxxen"


def describe(request, copy):
    """Everything needed to make this one image again."""
    model = MODELS[request.model]
    return {
        "prompt": request.prompt,
        "enhanced_prompt": request.enhanced,
        "final_prompt": request.final_prompt,
        "styles": list(request.styles),
        "model": request.model,
        "copy": copy,
        "model_file": f"{model.repo}/{model.files[copy]}@{model.revision}",
        "seed": request.seed,
        "steps": request.steps,
        "guidance": request.guidance,
        "width": request.width,
        "height": request.height,
        "loras": [
            {"source": lora.source, "file": lora.file, "revision": lora.revision, "weight": lora.weight}
            for lora in request.loras
        ],
    }


def save_png(image, path, settings):
    info = PngInfo()
    info.add_itxt(KEY, json.dumps(settings, ensure_ascii=False))
    image.save(path, format="PNG", pnginfo=info)


def read_png(path):
    """The settings in a Fluxxen PNG, or None if it has none."""
    with Image.open(path) as image:
        image.load()
        raw = getattr(image, "text", {}).get(KEY)
    return json.loads(raw) if raw else None
