"""Checks that need no GPU. Run from the repo root: python -m pytest tests"""

import os
import re
import sys
from pathlib import Path

os.environ["FLUXXEN_DRY_RUN"] = "1"
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest

import app
import runtime
from engine.generate import MAX_SEED, GenerationRequest, estimate_seconds
from engine.metadata import read_png
from engine.models import CONFIG, DEFAULT_MODEL, MODELS, SHARED


@pytest.fixture(autouse=True)
def outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "outputs_dir", lambda: tmp_path)
    monkeypatch.setattr(app.time, "sleep", lambda seconds: None)
    return tmp_path


def request(**changes):
    values = dict(prompt="a cat", model=DEFAULT_MODEL, width=1024, height=1024, steps=4, guidance=0.0, seed=1)
    return GenerationRequest(**values | changes)


def test_every_model_has_its_config():
    assert DEFAULT_MODEL in MODELS
    for key, model in MODELS.items():
        assert (CONFIG / "transformers" / key / "config.json").is_file()
        assert model.family in SHARED


def test_gradio_is_pinned_to_one_version():
    root = CONFIG.parent
    readme = re.search(r"^sdk_version: (.+)$", (root / "README.md").read_text(encoding="utf-8"), re.M)[1]
    assert f"\ngradio=={readme}\n" in (root / "requirements.txt").read_text(encoding="utf-8")


def test_image_carries_its_settings():
    *_, last = app.create("  un café 猫 ", [])
    path, info, _, history, _ = last
    settings = read_png(path)
    assert settings["prompt"] == "un café 猫"
    assert settings["model"] == DEFAULT_MODEL
    assert str(settings["seed"]) in info
    assert settings == history[0]["settings"]


def test_history_is_newest_first():
    *_, first = app.create("one", [])
    *_, second = app.create("two", first[3])
    assert [item["settings"]["prompt"] for item in second[3]] == ["two", "one"]


def test_empty_prompt_makes_nothing(outputs):
    list(app.create("   ", []))
    assert not list(outputs.iterdir())


def test_each_image_has_its_own_seed():
    assert request(seed=MAX_SEED, count=2).seeds() == [MAX_SEED, 0]


def test_default_gpu_reservation_is_short():
    assert estimate_seconds(request()) <= 20


def test_visitor_images_are_removed_only_on_a_space(monkeypatch):
    *_, last = app.create("one", [])
    path = Path(last[0])
    app.forget(last[3])
    assert path.exists()
    monkeypatch.setattr(runtime, "ON_SPACE", True)
    app.forget(last[3])
    assert not path.exists()
