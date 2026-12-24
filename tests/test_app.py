"""Checks that need no GPU. Run from the repo root: python -m pytest tests"""

import os
import re
import socket
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ["FLUXXEN_DRY_RUN"] = "1"
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest

import app
import launch
import runtime
from engine.generate import MAX_SEED, GenerationRequest, estimate_seconds
from engine.metadata import read_png
from engine.models import BEST_PLAN, CONFIG, DEFAULT_MODEL, MODELS, SHARED, MemoryPlan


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
        assert set(model.files) == {"Q8", "Q6", "Q5"}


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


@pytest.mark.parametrize("driver_sees_gpu, message", [(True, "driver is probably too old"), (False, "can't find one")])
def test_unusable_gpu_is_explained(monkeypatch, driver_sees_gpu, message):
    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False), version=SimpleNamespace(cuda="13.0"))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(runtime, "ON_ZEROGPU", False)
    monkeypatch.setattr(runtime, "DRY_RUN", False)
    monkeypatch.setattr(runtime, "_driver_sees_gpu", lambda: driver_sees_gpu)
    with pytest.raises(SystemExit, match=message):
        runtime.memory_plan()


def test_busy_port_is_explained():
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        port = other.getsockname()[1]
        other.listen()
        with pytest.raises(SystemExit, match="may already be running"):
            launch.check_port("127.0.0.1", port)
    launch.check_port("127.0.0.1", port)


@pytest.mark.parametrize(
    "total_gb, env, expected",
    [
        (33.7, {}, MemoryPlan("Q8", False)),  # 5090
        (25.3, {}, MemoryPlan("Q8", True)),  # 3090
        (16.7, {}, MemoryPlan("Q6", True)),
        (12.5, {}, MemoryPlan("Q5", True)),  # 3060
        (33.7, {"FLUXXEN_LOWVRAM": "1"}, MemoryPlan("Q8", True)),
        (25.3, {"FLUXXEN_LOWVRAM": "0", "FLUXXEN_COPY": "Q6"}, MemoryPlan("Q6", False)),
    ],
)
def test_memory_plan_suits_the_card(monkeypatch, total_gb, env, expected):
    device = SimpleNamespace(total_memory=total_gb * 1e9)
    cuda = SimpleNamespace(is_available=lambda: True, get_device_properties=lambda index: device)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(runtime, "ON_ZEROGPU", False)
    monkeypatch.setattr(runtime, "DRY_RUN", False)
    for name in ("FLUXXEN_LOWVRAM", "FLUXXEN_COPY"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert runtime.memory_plan() == expected


def test_zerogpu_always_uses_the_best_copy(monkeypatch):
    monkeypatch.setattr(runtime, "ON_ZEROGPU", True)
    monkeypatch.setenv("FLUXXEN_COPY", "Q5")
    assert runtime.memory_plan() == BEST_PLAN
