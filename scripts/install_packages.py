"""Install the packages that suit this computer. Run by install.bat, install.sh and the Dockerfile.

Uses only Python's standard library, because nothing else is installed yet.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).parent.parent
DRIVERS = "https://www.nvidia.com/drivers"
SPACE_GB = 40  # packages, Schnell and the shared parts, with some room
SMALLEST_GB = 11.5  # a 12 GB card reports a little less than 12

# Packages that differ between CUDA versions. `uv` adds the right ones along with torch.
CUDA_PACKAGES = re.compile(r"^(torch|cuda-|nvidia-|triton)")


def find_gpu():
    """The driver's main version and the card's memory in GB, or None without an NVIDIA GPU."""
    if not shutil.which("nvidia-smi"):
        return None
    query = ["nvidia-smi", "--query-gpu=driver_version,memory.total", "--format=csv,noheader,nounits"]
    result = subprocess.run(query, capture_output=True, text=True)
    first = re.match(r"\s*(\d+)[\d.]*\s*,\s*(\d+)", result.stdout)
    if result.returncode or not first:
        return None
    return int(first[1]), int(first[2]) / 1024


def choose_backend(driver, windows):
    """The PyTorch build for a driver. There is no CUDA 12.9 build for Windows."""
    if driver >= 580:
        return "cu130"
    if driver >= 570 and not windows:
        return "cu129"
    needed = 580 if windows else 570
    raise SystemExit(
        f"Your NVIDIA driver ({driver}) is too old. Fluxxen needs version {needed} or newer.\n"
        f"Get the latest one from {DRIVERS}, restart, then run the installer again."
    )


def packages():
    """requirements.txt without the CUDA packages, but with the same version of torch."""
    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    return [line for line in lines if line.startswith("torch==") or not CUDA_PACKAGES.match(line)]


def main():
    done = Path(sys.prefix) / ".installed"  # run.sh and run.bat look for this
    done.unlink(missing_ok=True)
    backend = os.getenv("FLUXXEN_TORCH")  # set when building on a computer without the GPU
    gpu = find_gpu()
    if not backend:
        if not gpu:
            raise SystemExit(
                "Fluxxen needs an NVIDIA graphics card, and none was found.\n"
                f"If you have one, install its driver from {DRIVERS}, restart, then run the installer again."
            )
        driver, memory = gpu
        backend = choose_backend(driver, windows=os.name == "nt")
        print(f"Found an NVIDIA card with {memory:.0f} GB of memory, driver {driver}.", flush=True)
        if memory < SMALLEST_GB:
            print("Warning: Fluxxen needs a card with 12 GB or more. It will probably run out of memory on this one.")
    free = shutil.disk_usage(ROOT).free / 1e9
    if free < SPACE_GB:
        print(f"Warning: only {free:.0f} GB of disk space is free. Fluxxen needs about {SPACE_GB} GB to start with.")

    print(f"Installing packages ({backend}). This downloads several GB.", flush=True)
    with tempfile.TemporaryDirectory() as folder:
        wanted = Path(folder) / "requirements.txt"
        wanted.write_text("\n".join(packages()), encoding="utf-8")
        uv = os.getenv("UV") or shutil.which("uv") or "uv"
        command = [uv, "pip", "install", "--python", sys.executable, f"--torch-backend={backend}", "-r", str(wanted)]
        if subprocess.run(command).returncode:
            raise SystemExit("The installation didn't finish. Check your internet connection and run the installer again.")

    if gpu:
        check = "import torch, sys; sys.exit(not torch.cuda.is_available())"
        if subprocess.run([sys.executable, "-c", check]).returncode:
            raise SystemExit(f"Everything is installed, but PyTorch can't use your card. Update its driver: {DRIVERS}")
    done.touch()


if __name__ == "__main__":
    main()
