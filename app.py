"""Fluxxen's page. Model code lives in engine/."""

import runtime  # first: it imports `spaces`, which must come before torch

import random
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import gradio as gr

from engine.generate import MAX_SEED, GenerationRequest, estimate_seconds, generate, generate_placeholder
from engine.metadata import describe, save_png
from engine.models import DEFAULT_MODEL, MODELS
from engine.pipeline_manager import PipelineManager
from engine.presets import (
    ASPECTS, CUSTOM, DEFAULT_ASPECT, DEFAULT_QUALITY, MAX_IMAGES, MIN_SIDE, MULTIPLE, QUALITIES, size_for,
)
from ui import theme

plan = runtime.memory_plan()
manager = None
if not runtime.DRY_RUN:
    manager = PipelineManager(copy=plan.copy, low_vram=plan.low_vram, keep_all=runtime.ON_ZEROGPU)
    manager.load(DEFAULT_MODEL)


@runtime.gpu(duration=estimate_seconds)
def generate_on_gpu(request, stop_file):
    return generate(request, manager, stop_file)


def make_image(request, stop_file):
    if runtime.DRY_RUN:
        time.sleep(1)
        return generate_placeholder(request)
    try:
        return generate_on_gpu(request, stop_file)
    except Exception as error:
        if "OutOfMemory" in type(error).__name__:
            raise gr.Error("The GPU ran out of memory. Try a smaller image.") from error
        raise


def create(prompt, model_key, aspect, width, height, count, quality, history, job):
    """Make images one at a time, adding each to the session's history, newest first."""
    prompt = (prompt or "").strip()
    if not prompt:
        gr.Warning("Type a prompt first.")
        yield gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()
        return

    model = MODELS[model_key]
    width, height = size_for(aspect, width, height, model.max_megapixels)
    batch = GenerationRequest(
        prompt=prompt,
        model=model.key,
        width=width,
        height=height,
        steps=model.steps[quality],
        guidance=model.guidance,
        seed=random.randint(0, MAX_SEED),
        count=count,
    )
    stop_file = str(runtime.stop_file(job))

    if manager and not manager.is_loaded(model.key):
        yield gr.skip(), f"Loading {model.name}. The first time, this is a large download…", gr.skip(), gr.skip(), gr.skip()
        manager.ensure(model.key)  # here, so that the image's time doesn't include it

    for number, request in enumerate(batch.each(), start=1):
        progress = f"Creating image {number} of {count}" if count > 1 else "Creating"
        yield gr.skip(), f"{progress} with {model.name}…", gr.skip(), gr.skip(), gr.skip()

        started = time.perf_counter()
        image = make_image(request, stop_file)
        seconds = time.perf_counter() - started
        if image is None:  # stopped
            return

        settings = describe(request, plan.copy)
        path = runtime.outputs_dir() / f"{datetime.now():%H%M%S}-{request.seed}-{uuid4().hex[:6]}.png"
        save_png(image, path, settings)
        history = [{"path": str(path), "settings": settings, "seconds": seconds}, *history]
        yield *show(history[0]), history, gallery(history)


def describe_setup(model_key, aspect, width, height, quality):
    """What the chosen settings add up to, and whether the custom size boxes are needed."""
    model = MODELS[model_key]
    width, height = size_for(aspect, width, height, model.max_megapixels)
    note = f"{width} × {height} · {model.steps[quality]} steps · {model.licence} licence"
    return note, gr.update(visible=aspect == CUSTOM)


def show(item):
    """Image, info line and download button for one history item."""
    settings = item["settings"]
    info = f"Seed {settings['seed']} · {MODELS[settings['model']].name} {settings['copy']} · {item['seconds']:.1f} s"
    return item["path"], info, gr.update(value=item["path"], visible=True)


def gallery(history):
    return gr.update(
        value=[(item["path"], None) for item in history], visible=bool(history), selected_index=None
    )


def select(history, event: gr.SelectData):
    return show(history[event.index])


def forget(history):
    """On a Space, remove a visitor's images once their session is over."""
    if runtime.ON_SPACE:
        for item in history or []:
            Path(item["path"]).unlink(missing_ok=True)


def running(active):
    return gr.update(visible=not active), gr.update(visible=active)


def begin():
    return *running(True), uuid4().hex


def stop(job):
    if job:
        runtime.stop_file(job).touch()
    return *running(False), "Stopped"


with gr.Blocks(title="Fluxxen", delete_cache=(3600, 86400)) as demo:
    history = gr.State([], time_to_live=86400, delete_callback=forget)
    job = gr.State()
    gr.Markdown("# Fluxxen", elem_id="title")
    with gr.Row(equal_height=True):
        prompt = gr.Textbox(
            placeholder="Describe your image", lines=3, max_lines=8, autofocus=True,
            show_label=False, label="Prompt", container=False, scale=5, elem_id="prompt",
        )
        generate_button = gr.Button("Generate", variant="primary", scale=1, min_width=130, elem_id="generate")
        stop_button = gr.Button("Stop", variant="stop", scale=1, min_width=130, visible=False, elem_id="stop")
    with gr.Accordion("Setup", open=False, elem_id="setup"):
        model = gr.Radio(
            [(f"{m.name} ({m.licence})", key) for key, m in MODELS.items()], value=DEFAULT_MODEL, label="Model",
        )
        aspect = gr.Radio([*ASPECTS, CUSTOM], value=DEFAULT_ASPECT, label="Shape")
        with gr.Row(visible=False) as custom_size:
            width = gr.Number(1024, label="Width", precision=0, minimum=MIN_SIDE, step=MULTIPLE)
            height = gr.Number(1024, label="Height", precision=0, minimum=MIN_SIDE, step=MULTIPLE)
        with gr.Row():
            quality = gr.Radio(QUALITIES, value=DEFAULT_QUALITY, label="Quality")
            count = gr.Radio(list(range(1, MAX_IMAGES + 1)), value=1, label="Images")
        setup_note = gr.Markdown(
            describe_setup(DEFAULT_MODEL, DEFAULT_ASPECT, None, None, DEFAULT_QUALITY)[0], elem_id="setup-note"
        )
    result = gr.Image(
        type="filepath", format="png", interactive=False, show_label=False, label="Result",
        buttons=["fullscreen"], elem_id="result",
    )
    with gr.Row():
        info = gr.Markdown(elem_id="info")
        download = gr.DownloadButton("Download", size="sm", visible=False, elem_id="download")
    strip = gr.Gallery(
        label="History", show_label=False, format="png", columns=8, fit_columns=False, height="auto", object_fit="cover", allow_preview=False,
        interactive=False, visible=False, buttons=[], elem_id="history",
    )

    buttons = [generate_button, stop_button]
    creating = generate_button.click(
        begin, outputs=[*buttons, job], show_progress="hidden", queue=False, api_visibility="private"
    ).then(
        create, [prompt, model, aspect, width, height, count, quality, history, job], [result, info, download, history, strip],
        show_progress_on=result, api_visibility="private",
        # Workers are separate on ZeroGPU; elsewhere everyone shares one GPU.
        concurrency_limit=4 if runtime.ON_ZEROGPU else 1,
    )
    creating.then(lambda: running(False), outputs=buttons, show_progress="hidden", queue=False, api_visibility="private")
    stop_button.click(
        stop, job, [*buttons, info], cancels=creating,
        show_progress="hidden", queue=False, api_visibility="private",
    )
    sizing = [model, aspect, width, height, quality]
    gr.on(
        [control.change for control in sizing], describe_setup, sizing, [setup_note, custom_size],
        show_progress="hidden", queue=False, api_visibility="private",
    )
    strip.select(select, history, [result, info, download], show_progress="hidden", api_visibility="private")

LAUNCH = {"theme": theme.theme, "css": theme.css, "head": theme.head, "ssr_mode": False, "footer_links": ["gradio", "settings"]}

if __name__ == "__main__":
    demo.launch(**LAUNCH)
