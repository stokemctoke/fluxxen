"""Model settings from config/models.yaml."""

from dataclasses import dataclass
from pathlib import Path

import yaml

CONFIG = Path(__file__).parent.parent / "config"


@dataclass(frozen=True)
class Model:
    key: str
    name: str
    family: str
    licence: str
    repo: str
    file: str
    revision: str
    steps: int
    guidance: float
    max_sequence_length: int
    seconds_per_step: float
    scheduler: dict


_config = yaml.safe_load((CONFIG / "models.yaml").read_text(encoding="utf-8"))
MODELS = {key: Model(key=key, **values) for key, values in _config["models"].items()}
DEFAULT_MODEL = _config["default"]
SHARED = _config["shared"]
