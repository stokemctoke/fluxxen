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
from ui import theme

SIZE = 1024

plan = runtime.memory_plan()
manager = None
if not runtime.DRY_RUN:
    manager = PipelineManager([DEFAULT_MODEL], copy=plan.copy, low_vram=plan.low_vram)
    manager.load()


@runtime.gpu(duration=estimate_seconds)
def generate_on_gpu(request):
    return generate(request, manager)


def create(prompt, history):
    """Make images, save them and add them to the session's history, newest first."""
    prompt = (prompt or "").strip()
    if not prompt:
        gr.Warning("Type a prompt first.")
        yield gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()
        return

    model = MODELS[DEFAULT_MODEL]
    request = GenerationRequest(
        prompt=prompt,
        model=model.key,
        width=SIZE,
        height=SIZE,
        steps=model.steps,
        guidance=model.guidance,
        seed=random.randint(0, MAX_SEED),
    )
    yield gr.skip(), f"Creating with {model.name}…", gr.skip(), gr.skip(), gr.skip()

    started = time.perf_counter()
    if runtime.DRY_RUN:
        time.sleep(1)
        images = generate_placeholder(request)
    else:
        images = generate_on_gpu(request)
    seconds = time.perf_counter() - started

    items = []
    for image, seed in zip(images, request.seeds()):
        settings = describe(request, seed, plan.copy)
        name = f"{datetime.now():%H%M%S}-{seed}-{uuid4().hex[:6]}.png"
        path = runtime.outputs_dir() / name
        save_png(image, path, settings)
        items.append({"path": str(path), "settings": settings, "seconds": seconds})
    history = items + history
    yield *show(items[0]), history, gallery(history)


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


with gr.Blocks(title="Fluxxen", delete_cache=(3600, 86400)) as demo:
    history = gr.State([], time_to_live=86400, delete_callback=forget)
    gr.Markdown("# Fluxxen", elem_id="title")
    with gr.Row(equal_height=True):
        prompt = gr.Textbox(
            placeholder="Describe your image", lines=3, max_lines=8, autofocus=True,
            show_label=False, label="Prompt", container=False, scale=5, elem_id="prompt",
        )
        generate_button = gr.Button("Generate", variant="primary", scale=1, min_width=130, elem_id="generate")
        stop_button = gr.Button("Stop", variant="stop", scale=1, min_width=130, visible=False, elem_id="stop")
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
        lambda: running(True), outputs=buttons, show_progress="hidden", queue=False, api_visibility="private"
    ).then(
        create, [prompt, history], [result, info, download, history, strip],
        show_progress_on=result, api_visibility="private",
        # Workers are separate on ZeroGPU; elsewhere everyone shares one GPU.
        concurrency_limit=4 if runtime.ON_ZEROGPU else 1,
    )
    creating.then(lambda: running(False), outputs=buttons, show_progress="hidden", queue=False, api_visibility="private")
    stop_button.click(
        lambda: (*running(False), "Stopped"), outputs=[*buttons, info], cancels=creating,
        show_progress="hidden", queue=False, api_visibility="private",
    )
    strip.select(select, history, [result, info, download], show_progress="hidden", api_visibility="private")

LAUNCH = {"theme": theme.theme, "css": theme.css, "head": theme.head, "ssr_mode": False, "footer_links": ["gradio", "settings"]}

if __name__ == "__main__":
    demo.launch(**LAUNCH)
