"""CPU checks for the M0 spike: uv run pytest spikes/m0-zerogpu"""

import os
import sys
from pathlib import Path

import pytest
import torch
from diffusers import FluxPipeline, FluxTransformer2DModel

sys.path.insert(0, str(Path(__file__).parent))
os.environ["FLUXXEN_DRY_RUN"] = "1"

from swap import SwappableModule, TransformerSwitcher

TINY = "optimum-internal-testing/tiny-random-flux"


def render(pipe):
    return pipe(
        "a cat", width=32, height=32, num_inference_steps=2, max_sequence_length=16,
        generator=torch.Generator("cpu").manual_seed(0), output_type="np",
    ).images[0]


def test_switching_restores_each_model_exactly():
    pipe = FluxPipeline.from_pretrained(TINY)
    first = pipe.transformer
    second = FluxTransformer2DModel.from_config(first.config)
    switcher = TransformerSwitcher(
        pipe, {"a": SwappableModule(first), "b": SwappableModule(second)}, device="cpu"
    )
    assert switcher.ensure("a") is True
    image_a = render(pipe)
    assert switcher.ensure("a") is False
    assert switcher.ensure("b") is True
    assert pipe.transformer is second
    assert [m.on_gpu for m in switcher.modules.values()] == [False, True]
    image_b = render(pipe)
    assert switcher.ensure("a") is True
    assert (render(pipe) == image_a).all()
    assert (image_a != image_b).any()


def test_dry_run_benchmark():
    app = pytest.importorskip("app")
    updates = list(app.run_benchmark("a cat", 0, []))
    assert [row["model"] for row in updates[-1][1]] == app.BENCHMARK
    assert updates[-1][0].size == (1024, 1024)
