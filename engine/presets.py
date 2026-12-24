"""Image shapes and quality levels from config/presets.yaml."""

import yaml

from .models import CONFIG

_config = yaml.safe_load((CONFIG / "presets.yaml").read_text(encoding="utf-8"))
ASPECTS = {name: tuple(size) for name, size in _config["aspects"].items()}
DEFAULT_ASPECT = next(iter(ASPECTS))
CUSTOM = "Custom"
QUALITIES = _config["qualities"]
DEFAULT_QUALITY = _config["default_quality"]
MAX_IMAGES = _config["max_images"]

MULTIPLE = 16
MIN_SIDE = 256


def fit_size(width, height, max_megapixels):
    """The nearest size the model can make: multiples of 16, not too small and not too many pixels."""
    width, height = max(width, MIN_SIDE), max(height, MIN_SIDE)
    most = max_megapixels * 1024**2
    if width * height > most:
        # A very long image loses length first, so that the short side stays usable.
        scale = (most / (width * height)) ** 0.5
        short = max(min(width, height) * scale, MIN_SIDE)
        long = min(max(width, height) * scale, most / short)
        width, height = (long, short) if width >= height else (short, long)
        return int(width // MULTIPLE * MULTIPLE), int(height // MULTIPLE * MULTIPLE)
    width, height = (round(side / MULTIPLE) * MULTIPLE for side in (width, height))
    while width * height > most:
        if width >= height:
            width -= MULTIPLE
        else:
            height -= MULTIPLE
    return width, height


def steps_for(model, quality, custom_steps):
    """The steps for a quality level, or the number chosen under Custom."""
    if quality != CUSTOM:
        return model.steps[quality]
    return min(max(int(custom_steps or 1), 1), model.max_steps)


def guidance_for(model, guidance):
    """The chosen guidance, or the model's own if it has no such setting."""
    if model.guidance_range is None or guidance is None:
        return model.guidance
    low, high = model.guidance_range
    return min(max(float(guidance), low), high)


def size_for(aspect, width, height, max_megapixels):
    """The size for a preset, or for the width and height typed under Custom."""
    if aspect != CUSTOM:
        return ASPECTS[aspect]
    return fit_size(width or MIN_SIDE, height or MIN_SIDE, max_megapixels)
