"""Where the app is running, and what changes because of it. Import before torch."""

import os
import shutil
import subprocess
import tempfile
from dataclasses import replace
from datetime import date
from pathlib import Path

try:
    import spaces  # has to come before torch on ZeroGPU
except ImportError:
    spaces = None

from engine.models import ZEROGPU_PLAN, plan_for

ROOT = Path(__file__).parent
ON_SPACE = bool(os.getenv("SPACE_ID"))
ON_ZEROGPU = os.getenv("SPACES_ZERO_GPU", "").lower() in ("1", "t", "true")
DRY_RUN = os.getenv("FLUXXEN_DRY_RUN") == "1"


def gpu(duration):
    """`spaces.GPU` on ZeroGPU, nothing elsewhere. `duration` gets the function's arguments."""
    if ON_ZEROGPU and not DRY_RUN:
        return spaces.GPU(duration=duration)
    return lambda fn: fn


def _driver_sees_gpu():
    if not shutil.which("nvidia-smi"):
        return False
    result = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
    return result.returncode == 0 and "GPU" in result.stdout


def memory_plan():
    """Which copy of the model to load, and how, to suit this GPU."""
    if ON_ZEROGPU or DRY_RUN:
        return ZEROGPU_PLAN
    import torch

    if not torch.cuda.is_available():
        if _driver_sees_gpu():
            raise SystemExit(
                f"Your NVIDIA GPU was found, but PyTorch (built for CUDA {torch.version.cuda}) can't use it.\n"
                "The driver is probably too old. Update it, or on a rented machine see "
                "\"Run it on Vast.ai\" in README.md."
            )
        raise SystemExit(
            "Fluxxen needs an NVIDIA GPU, and PyTorch can't find one.\n"
            "To try the interface without a GPU, run: python launch.py --dry-run"
        )
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    plan = plan_for(total_gb)
    if copy := os.getenv("FLUXXEN_COPY"):
        plan = replace(plan, copy=copy)
    if mode := os.getenv("FLUXXEN_LOWVRAM"):
        plan = replace(plan, low_vram=mode == "1")
    print(f"GPU memory: {total_gb:.0f} GB. Using {plan.copy}, {'low-memory' if plan.low_vram else 'normal'} mode.", flush=True)
    return plan


def is_public_space():
    """Whether anyone can open this Space. If Hugging Face can't say, assume they can."""
    if not ON_SPACE:
        return False
    from huggingface_hub import HfApi
    from huggingface_hub.errors import RepositoryNotFoundError

    try:
        HfApi(token=False).space_info(os.environ["SPACE_ID"])
        return True
    except RepositoryNotFoundError:
        return False  # hidden from anyone who isn't signed in
    except Exception:
        return True


_jobs = Path(tempfile.mkdtemp(prefix="fluxxen-jobs-"))


def stop_file(job):
    """Creating this file tells the GPU to give up on a job. See `generate`."""
    return _jobs / job


def steps_file(job):
    """The GPU adds a byte to this file after every step, so its size is the number of steps done."""
    return _jobs / f"{job}.steps"


def steps_done(job):
    try:
        return steps_file(job).stat().st_size
    except FileNotFoundError:
        return 0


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
