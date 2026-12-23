"""Where the app is running, and what changes because of it. Import before torch."""

import os
import tempfile
from datetime import date
from pathlib import Path

try:
    import spaces  # has to come before torch on ZeroGPU
except ImportError:
    spaces = None

ROOT = Path(__file__).parent
ON_SPACE = bool(os.getenv("SPACE_ID"))
ON_ZEROGPU = os.getenv("SPACES_ZERO_GPU", "").lower() in ("1", "t", "true")
DRY_RUN = os.getenv("FLUXXEN_DRY_RUN") == "1"

# Schnell alone peaks at about 26 GB, so smaller cards need offloading.
LOW_VRAM_BELOW_GB = 28


def gpu(duration):
    """`spaces.GPU` on ZeroGPU, nothing elsewhere. `duration` gets the function's arguments."""
    if ON_ZEROGPU and not DRY_RUN:
        return spaces.GPU(duration=duration)
    return lambda fn: fn


def low_vram():
    """Whether to keep models in RAM and move each part to the GPU only when needed."""
    if ON_ZEROGPU:
        return False
    if os.getenv("FLUXXEN_LOWVRAM") == "1":
        return True
    import torch

    if not torch.cuda.is_available():
        raise SystemExit(
            "Fluxxen needs an NVIDIA GPU, and PyTorch can't find one.\n"
            "To try the interface without a GPU, run: python launch.py --dry-run"
        )
    return torch.cuda.get_device_properties(0).total_memory / 1e9 < LOW_VRAM_BELOW_GB


_space_outputs = None


def outputs_dir():
    """Dated folder locally. On a Space, a temporary folder that visitors can't browse."""
    global _space_outputs
    if ON_SPACE:
        if _space_outputs is None:
            _space_outputs = Path(tempfile.mkdtemp(prefix="fluxxen-"))
        return _space_outputs
    folder = ROOT / "outputs" / date.today().isoformat()
    folder.mkdir(parents=True, exist_ok=True)
    return folder
