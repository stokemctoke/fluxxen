"""Finds, downloads and checks LoRAs."""

import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .models import LORA_BASES

FOLDER = Path(__file__).parent.parent / "loras"
MAX_LORAS = 3
MAX_WEIGHT = 2.0
MAX_BYTES = 3e9

# Private LoRAs need HF_TOKEN. A token saved by `hf auth login` is never used, because the page may be shared.
_token = os.getenv("HF_TOKEN") or False


class LoraError(Exception):
    """Something the visitor can fix. The message is shown on the page."""


@dataclass(frozen=True)
class Lora:
    source: str  # Hugging Face repo, or a file name in loras/
    file: str
    revision: str
    weight: float
    path: str


@dataclass(frozen=True)
class Found:
    source: str
    files: dict  # name -> bytes
    revision: str = ""
    trigger: str = ""
    base: tuple = ()  # what its model card says it was made for

    @property
    def best_file(self):
        """The finished LoRA: the file named after the repo, or else the one with the most training steps."""
        name = self.source.split("/")[-1].lower()
        for file in self.files:
            if Path(file).stem.lower() == name:
                return file
        return max(self.files, key=lambda file: (int((re.findall(r"\d+", Path(file).stem) or [0])[-1]), file))


def ignore_token():
    global _token
    _token = False


def parse_source(text):
    """Turn what was typed into (source, file). Accepts repo names, links and files in loras/."""
    text = (text or "").strip()
    text = re.sub(r"^(https?://)?(www\.)?(huggingface\.co|hf\.co)/", "", text).split("?")[0].strip("/")
    if text.endswith(".safetensors") and "/" not in text:
        return text, text
    parts = text.split("/")
    if len(parts) < 2 or not all(re.fullmatch(r"[\w.-]+", part) for part in parts[:2]):
        raise LoraError("Type a Hugging Face LoRA as owner/name, or paste its link.")
    rest = parts[2:]
    if rest and rest[0] in ("blob", "resolve", "tree"):
        rest = rest[2:]
    file = "/".join(rest)
    return "/".join(parts[:2]), file if file.endswith(".safetensors") else ""


def local_files():
    return sorted(path.name for path in FOLDER.glob("*.safetensors"))


def my_loras():
    """The token owner's LoRAs for the models we have."""
    if not _token:
        return []
    from huggingface_hub import HfApi

    try:
        api = HfApi(token=_token)
        wanted = {f"base_model:{base}" for bases in LORA_BASES.values() for base in bases}
        models = api.list_models(author=api.whoami()["name"], expand=["tags"])
        return sorted((m.id for m in models if wanted & set(m.tags or [])), key=str.lower)
    except Exception as error:
        print(f"Could not list your LoRAs: {type(error).__name__}", flush=True)
        return []


@lru_cache(maxsize=256)
def find(source):
    """What a repo or local file holds, without downloading it."""
    if "/" not in source:
        if source not in local_files():
            raise LoraError(f"{source} is not in the loras folder.")
        return Found(source, {source: (FOLDER / source).stat().st_size})

    from huggingface_hub import HfApi
    from huggingface_hub.errors import RepositoryNotFoundError

    try:
        info = HfApi(token=_token).model_info(source, files_metadata=True)
    except RepositoryNotFoundError:
        raise LoraError(f"Can't find {source}. Check the name. If it is private, it needs your HF_TOKEN.") from None
    except Exception as error:
        raise LoraError(f"Hugging Face didn't answer for {source} ({type(error).__name__}). Try again.") from error
    files = {s.rfilename: s.size or 0 for s in info.siblings if s.rfilename.endswith(".safetensors")}
    if not files:
        raise LoraError(f"{source} has no .safetensors files.")
    card = info.card_data or {}
    base = card.get("base_model") or ()
    trigger = card.get("instance_prompt")
    return Found(
        source, files, info.sha, trigger.strip() if isinstance(trigger, str) else "",
        (base,) if isinstance(base, str) else tuple(base),
    )


def choose(source, file, weight, download=True):
    """The chosen LoRA, downloaded if needed."""
    source, named = parse_source(source)
    found = find(source)
    file = file or named or found.best_file
    if file not in found.files:
        raise LoraError(f"{source} has no file called {file}.")
    if found.files[file] > MAX_BYTES:
        raise LoraError(f"{file} is {found.files[file] / 1e9:.0f} GB, which is too big to be a LoRA.")
    if not download:
        path = ""
    elif "/" not in source:
        path = str(FOLDER / file)
    else:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import GatedRepoError

        try:
            path = hf_hub_download(source, file, revision=found.revision, token=_token)
        except GatedRepoError:
            raise LoraError(f"{source} needs you to accept its terms on Hugging Face, and an HF_TOKEN.") from None
        except Exception as error:
            raise LoraError(f"Could not download {source} ({type(error).__name__}). Try again.") from error
    weight = max(-MAX_WEIGHT, min(MAX_WEIGHT, float(weight)))
    return Lora(source, file, found.revision, weight, path)


def check_fits(lora, transformer):
    """Raise LoraError unless every part of the LoRA has a matching part in the model."""
    from diffusers import FluxPipeline

    problem = LoraError(f"{lora.source} doesn't fit this model. Fluxxen needs LoRAs made for FLUX.1.")
    try:
        state = FluxPipeline.lora_state_dict(str(Path(lora.path).parent), weight_name=Path(lora.path).name, local_files_only=True)
    except Exception as error:
        raise problem from error
    layers = dict(transformer.named_modules())
    matched = 0
    for key, down in state.items():
        if not key.startswith("transformer.") or not key.endswith(".lora_A.weight"):
            continue
        name = key.removeprefix("transformer.").removesuffix(".lora_A.weight")
        if "guidance_embedder" in name:
            continue  # Schnell has no guidance, so this part of a Dev LoRA has nowhere to go
        up = state.get(key.replace(".lora_A.", ".lora_B."))
        layer = layers.get(name)
        layer = getattr(layer, "base_layer", layer)  # if a LoRA is in use already
        size = (getattr(layer, "in_features", None), getattr(layer, "out_features", None))
        if up is None or (down.shape[-1], up.shape[0]) != size:
            raise problem
        matched += 1
    if not matched:
        raise problem
