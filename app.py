"""Fluxxen's page. Model code lives in engine/."""

import runtime  # first: it imports `spaces`, which must come before torch

import random
import re
import tempfile
import time
import zipfile
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

import gradio as gr
from PIL import Image

from engine.generate import (
    MAX_SEED, GenerationRequest, estimate_seconds, generate, generate_placeholder, note_step,
)
from engine import loras, prompt_helper
from engine.metadata import describe, save_png
from engine.models import DEFAULT_MODEL, MODELS
from engine.pipeline_manager import PipelineManager
from engine.presets import (
    ASPECTS, CUSTOM, DEFAULT_ASPECT, DEFAULT_QUALITY, MAX_IMAGES, MIN_SIDE, MULTIPLE, QUALITIES, guidance_for,
    size_for, steps_for,
)
from engine.styles import STYLES, apply_styles, in_order
from ui import theme
from ui.session import Session

plan = runtime.memory_plan()
manager = helper = None
if not runtime.DRY_RUN:
    manager = PipelineManager(copy=plan.copy, low_vram=plan.low_vram, keep_all=runtime.ON_ZEROGPU)
    manager.load(DEFAULT_MODEL)
    helper = prompt_helper.PromptHelper()
    if runtime.ON_ZEROGPU:
        helper.load()  # elsewhere it waits until someone uses it
if runtime.is_public_space():
    loras.ignore_token()  # or visitors could use the owner's private LoRAs


@runtime.gpu(duration=estimate_seconds)
def generate_on_gpu(request, stop_file, steps_file):
    return generate(request, manager, stop_file, steps_file)


def make_image(request, stop_file, steps_file):
    if runtime.DRY_RUN:
        for _ in range(request.steps):
            time.sleep(2 / request.steps)
            note_step(steps_file)
        return generate_placeholder(request)
    try:
        return generate_on_gpu(request, stop_file, steps_file)
    except Exception as error:
        if "OutOfMemory" in type(error).__name__:
            raise gr.Error("The GPU ran out of memory. Try a smaller image.") from error
        raise


@runtime.gpu(duration=prompt_helper.SECONDS)
def write_on_gpu(prompt, seed):
    with manager.lock:
        if helper.model is None:
            helper.load()
        return helper.write(prompt, seed)


def enhance_prompt(prompt, sources):
    """A richer version of the prompt, or "" if that didn't work."""
    if runtime.DRY_RUN:
        time.sleep(1)
        text = f"{prompt}, as the prompt helper would describe it ({random.randint(100, 999)})."
    else:
        try:
            text = write_on_gpu(prompt, random.randint(0, MAX_SEED))
        except Exception as error:
            print(f"Prompt helper failed: {type(error).__name__}: {error}", flush=True)
            text = ""
    if not text:
        gr.Warning("The prompt helper didn't work this time, so your prompt is unchanged.")
        return ""
    text = prompt_helper.drop_unwanted(text, prompt) or prompt
    return prompt_helper.keep_words(text, prompt, trigger_words(sources))


def improve(prompt, rewrite, *sources):
    """The wand: replace the prompt with a richer one. `rewrite` holds the visitor's own words and the last result."""
    prompt = (prompt or "").strip()
    if not prompt:
        gr.Warning("Type a prompt first.")
        return
    own, written = rewrite
    if prompt != written:  # typed or edited since, so start from this
        own = prompt
    if helper and helper.model is None:
        gr.Info("Loading the prompt helper. The first time, this is a large download.")
    yield gr.update(interactive=False), *wand(busy=True), gr.skip(), gr.skip()
    text = enhance_prompt(own, sources)
    if text:
        yield gr.update(value=text, interactive=True), *wand(), gr.update(visible=True), (own, text)
    else:
        yield gr.update(interactive=True), *wand(), gr.skip(), gr.skip()


def wand(busy=False):
    """The wand button, and Generate, which waits for it."""
    return gr.update(interactive=not busy, elem_classes=["tool", "busy"] if busy else ["tool"]), gr.update(interactive=not busy)


def undo_improve(rewrite):
    return rewrite[0], gr.update(visible=False), ("", "")


def lora_slots(values):
    """The slots in use, as (source, file, weight)."""
    slots = [values[i : i + 3] for i in range(0, len(values), 3)]
    return [(source.strip(), file, weight) for source, file, weight in slots if (source or "").strip() and weight]


def get_lora(source, file, weight, model_key):
    try:
        lora = loras.choose(source, file, weight, download=not runtime.DRY_RUN)
        if manager:
            loras.check_fits(lora, manager.transformers[model_key])
        return lora
    except loras.LoraError as error:
        raise gr.Error(str(error), print_exception=False) from error


def within_range(slider, value, original=gr.Slider.preprocess):
    """Bring a value outside a slider's range back inside it.

    Gradio raises an error instead. That happened on switching from Dev to Schnell, when the page still sent
    Dev's 28 steps although the most for Schnell is 12.
    """
    if value is not None:
        value = min(max(value, slider.minimum), slider.maximum)
    return original(slider, value)


# Replaced here rather than in a subclass, because Gradio writes a .pyi file into the project for each subclass.
gr.Slider.preprocess = within_range

NO_FILE = gr.update(choices=[], value=None, visible=False)
EMPTY_SLOT = (None, NO_FILE, 1.0)  # source, file, weight


def look_up_lora(source, file=None):
    """After a LoRA is chosen: its files to pick from, what to know about it, and its Remove button."""
    if not (source or "").strip():
        return NO_FILE, "", gr.update(visible=False)
    remove = gr.update(visible=True)
    try:
        name, typed = loras.parse_source(source)
        found = loras.find(name)
    except loras.LoraError as error:
        return NO_FILE, f"⚠ {error}", remove
    file = next((f for f in (file, typed) if f in found.files), found.best_file)
    trigger = found.trigger.replace("`", "")[:200]
    hint = f"Trigger words: `{trigger}`" if trigger else "No trigger words listed."
    if found.base and not any(base in bases for bases in loras.LORA_BASES.values() for base in found.base):
        hint = f"⚠ Made for `{found.base[0].replace('`', '')[:100]}`, so it may not fit."
    return gr.update(choices=sorted(found.files), value=file, visible=len(found.files) > 1), hint, remove


def trigger_words(sources):
    words = []
    for source in sources:
        try:
            words.append(loras.find(loras.parse_source(source)[0]).trigger)
        except loras.LoraError:
            continue
    return [word for word in words if word]


def add_triggers(prompt, added, *sources):
    """Put the chosen LoRAs' trigger words in the prompt, unless they are there already. Also returns what was added."""
    prompt, added = (prompt or "").strip(), list(added)
    for trigger in trigger_words(sources):
        if trigger.lower() not in prompt.lower():
            prompt = f"{trigger}, {prompt}" if prompt else trigger
            added.append(trigger)
    return prompt, added


def drop_triggers(prompt, added, *sources):
    """After a LoRA is removed or swapped, take out the trigger words the button added for it.

    Words that were typed, or that are part of a sentence by now, stay.
    """
    kept = trigger_words(sources)
    unused = [trigger for trigger in added if trigger not in kept]
    if not unused:
        return gr.skip(), gr.skip()
    text = prompt or ""
    for trigger in unused:
        words = re.escape(trigger)
        text = re.sub(rf"(?:^|(?<=, )){words}, |(?:^|, ){words}\s*$", "", text, count=1)
    return text if text != prompt else gr.skip(), [trigger for trigger in added if trigger in kept]


def create(
    session, prompt, model_key, aspect, width, height, count, quality, custom_steps, styles, random_seed, seed, guidance,
    *lora_values,
):
    """Make a batch of images one at a time, updating the page after each."""
    prompt = (prompt or "").strip()
    if not prompt:
        gr.Warning("Type a prompt first.")
        return

    model = MODELS[model_key]
    size = size_for(aspect, width, height, model.max_megapixels)
    stop_file = runtime.stop_file(session.job)
    steps = steps_for(model, quality, custom_steps)
    batch = session.start(count, size, f"{model.name} {plan.copy}", steps)

    if manager and not manager.is_loaded(model.key):
        session.status = f"Loading {model.name}. The first time, this is a large download…"
        yield render(session)
        manager.ensure(model.key)  # here, so that the image's time doesn't include it

    chosen = []
    for source, file, weight in lora_slots(lora_values):
        session.status = f"Getting LoRA {source}…"
        yield render(session)
        chosen.append(get_lora(source, file, weight, model.key))
    if len({(lora.source, lora.file) for lora in chosen}) < len(chosen):
        raise gr.Error("The same LoRA is in two slots. Use one slot and raise its weight.", print_exception=False)

    requests = GenerationRequest(
        prompt=prompt,
        model=model.key,
        width=size[0],
        height=size[1],
        steps=steps,
        guidance=guidance_for(model, guidance),
        seed=random.randint(0, MAX_SEED) if random_seed or seed is None else int(seed),
        count=count,
        styles=in_order(styles),
        loras=tuple(chosen),
    ).each()

    for number, request in enumerate(requests, start=1):
        progress = f"Creating image {number} of {count}" if count > 1 else "Creating"
        session.status = f"{progress} with {model.name}…"
        yield render(session)

        started = time.perf_counter()
        image = make_image(request, str(stop_file), str(runtime.steps_file(session.job)))
        seconds = time.perf_counter() - started
        if image is None or stop_file.exists():
            return

        settings = describe(request, plan.copy)
        path = runtime.outputs_dir() / f"{datetime.now():%H%M%S}-{request.seed}-{uuid4().hex[:6]}.png"
        save_png(image, path, settings)
        batch.items.append({"path": str(path), "settings": settings, "seconds": seconds})
    session.status = ""
    yield render(session)


@lru_cache(maxsize=32)
def waiting_image(size):
    """An empty slot with the right shape. The page colours it, makes it pulse and fills it."""
    folder = Path(tempfile.mkdtemp(prefix="fluxxen-waiting-"))
    path = folder / f"{size[0]}x{size[1]}.png"
    Image.new("RGBA", size, (0, 0, 0, 0)).save(path)
    return str(path)


def batch_zip(batch):
    """A finished batch as one file, or None if there is nothing to gain from one."""
    if not batch or batch.running or len(batch.items) < 2:
        return None
    if not batch.zip:
        first = Path(batch.items[0]["path"])
        path = Path(tempfile.mkdtemp(prefix="fluxxen-batch-")) / f"fluxxen-{first.stem}.zip"
        with zipfile.ZipFile(path, "w") as file:  # PNGs are compressed already
            for item in batch.items:
                file.write(item["path"], Path(item["path"]).name)
        batch.zip = str(path)
    return batch.zip


def render(session):
    """Everything on the page that depends on the session, in the order of `view`."""
    batch, shown = session.batch, session.shown()
    grid = [item["path"] for item in batch.items] + [waiting_image(batch.size)] * batch.waiting if batch else []
    items = session.items()
    zipped = batch_zip(batch)
    return (
        gr.update(value=shown and shown["path"], visible=bool(shown) or not batch),
        gr.update(
            value=[(path, None) for path in grid], visible=bool(batch) and not shown,
            columns=1 if len(grid) < 2 else 2, selected_index=None,
        ),
        session.status or describe_view(batch, shown),
        gr.update(visible=bool(shown) and batch.slots > 1),
        *[gr.update(visible=bool(shown))] * 3,
        gr.update(value=shown and shown["path"], visible=bool(shown)),
        gr.update(value=zipped, visible=bool(zipped)),
        gr.update(value=[(item["path"], None) for item in items], visible=bool(items), selected_index=None),
        theme.batch_css(session),
    )


def describe_view(batch, shown):
    if shown:
        settings = shown["settings"]
        return f"Seed {settings['seed']} · {batch.model_name} · {shown['seconds']:.1f} s"
    if batch:
        return f"{len(batch.items)} images · {batch.model_name} · {sum(i['seconds'] for i in batch.items):.1f} s"
    return ""


def open_from_grid(session, event: gr.SelectData):
    if session.batch and event.index < len(session.batch.items):  # not an empty slot
        session.open(session.batch.items[event.index])
    return render(session)


def open_from_history(session, event: gr.SelectData):
    session.open(session.items()[event.index])
    return render(session)


def back_to_batch(session):
    session.close()
    return render(session)


def describe_setup(model_key, aspect, width, height, quality, custom_steps):
    """What the chosen settings add up to, and which custom controls are needed."""
    model = MODELS[model_key]
    width, height = size_for(aspect, width, height, model.max_megapixels)
    note = f"{width} × {height} · {steps_for(model, quality, custom_steps)} steps · {model.licence} licence"
    return note, gr.update(visible=aspect == CUSTOM), gr.update(visible=quality == CUSTOM)


def model_controls(model_key, steps=None, guidance=None):
    """The steps and guidance sliders for a model, at its own defaults unless told otherwise."""
    model = MODELS[model_key]
    if model.guidance_range is None:
        guidance_slider = gr.update(visible=False)
    else:
        low, high = model.guidance_range
        guidance_slider = gr.update(
            minimum=low, maximum=high, value=model.guidance if guidance is None else guidance, visible=True
        )
    return gr.update(maximum=model.max_steps, value=steps or model.steps[DEFAULT_QUALITY]), guidance_slider


def step_choices(model_key):
    """The step settings, each with its number of steps for this model."""
    return [*((f"{name} ({MODELS[model_key].steps[name]})", name) for name in QUALITIES), CUSTOM]


def preview_prompt(prompt, styles):
    prompt = (prompt or "").strip()
    return gr.update(value=apply_styles(prompt, styles) if prompt else "", visible=bool(styles))


def use_seed(session):
    """Fix the seed to the open image's."""
    gr.Info("Seed copied to Setup.")
    return False, gr.update(value=session.shown()["settings"]["seed"], visible=True)


def reuse_settings(session):
    """Every control as it was for the open image, in the order of `controls`."""
    settings = session.shown()["settings"]
    model = MODELS[settings["model"]]
    size = (settings["width"], settings["height"])
    aspect = next((name for name, preset in ASPECTS.items() if preset == size), CUSTOM)
    quality = next((name for name, steps in model.steps.items() if steps == settings["steps"]), CUSTOM)
    steps_slider, guidance_slider = model_controls(model.key, settings["steps"], settings["guidance"])
    restored = []
    for number in range(loras.MAX_LORAS):
        if number < len(settings["loras"]):
            lora = settings["loras"][number]
            file = gr.update(choices=[lora["file"]], value=lora["file"], visible=True)
            restored += [lora["source"], file, lora["weight"]]
        else:
            restored += EMPTY_SLOT
    gr.Info("Settings restored. Generate will make this image again.")
    return (
        settings["prompt"], model.key, aspect, *size, 1, quality, steps_slider, settings["styles"],
        False, gr.update(value=settings["seed"], visible=True), guidance_slider, *restored,
        [],  # the restored prompt's trigger words belong to it
    )


def forget(session):
    """On a Space, remove a visitor's images once their session is over."""
    if runtime.ON_SPACE and session:
        for item in session.items():
            Path(item["path"]).unlink(missing_ok=True)
        for batch in session.batches:
            if batch.zip:
                Path(batch.zip).unlink(missing_ok=True)


def running(active):
    """The buttons, the timer that fills Stop, and an empty Stop to start from."""
    return gr.update(visible=not active), gr.update(visible=active), gr.update(active=active), theme.progress_css(0)


def show_progress(session):
    batch = session.running()
    if not batch or not batch.steps:
        return theme.progress_css(0)
    done = max(runtime.steps_done(batch.id), len(batch.items) * batch.steps)
    slot = None
    if batch is session.batch and not session.item:  # the grid on screen is the one being made
        slot = len(batch.items), done / batch.steps - len(batch.items)
    return theme.progress_css(done / (batch.steps * batch.count), slot)


def begin(session):
    session.job = uuid4().hex
    return *running(True), session  # returned so that Gradio starts the session's expiry clock


def finish(session):
    """Runs after every job, including failed ones."""
    session.finish()
    if session.status != "Stopped":
        session.status = ""
    return *running(False), *render(session)


def stop(session):
    if session.job:
        runtime.stop_file(session.job).touch()
    session.status = "Stopped"
    return finish(session)


with gr.Blocks(title="Fluxxen", delete_cache=(3600, 86400)) as demo:
    session = gr.State(Session(), time_to_live=86400, delete_callback=forget)
    batch_style = gr.HTML(theme.batch_css(Session()), elem_id="batch-style", padding=False)
    progress_style = gr.HTML(theme.progress_css(0), elem_id="progress-style", padding=False)
    ticker = gr.Timer(0.5, active=False)
    gr.Markdown("# Fluxxen", elem_id="title")
    with gr.Row(equal_height=True):
        with gr.Column(scale=5, elem_id="prompt-box"):
            prompt = gr.Textbox(
                placeholder="Describe your image. Shift+Enter to generate.", lines=3, max_lines=8, autofocus=True,
                show_label=False, label="Prompt", container=False, elem_id="prompt",
            )
            with gr.Column(elem_id="prompt-tools"):
                # The text is for screen readers and the tooltip. The page shows icons.
                wand_button = gr.Button("Improve prompt", size="sm", elem_id="wand", elem_classes="tool")
                undo_button = gr.Button("Undo", size="sm", visible=False, elem_id="undo", elem_classes="tool")
            rewrite = gr.State(("", ""))
            added_triggers = gr.State([])
        generate_button = gr.Button("Generate", variant="primary", scale=1, min_width=130, elem_id="generate")
        stop_button = gr.Button("Stop", variant="stop", scale=1, min_width=130, visible=False, elem_id="stop")
    with gr.Accordion("Setup", open=False, elem_id="setup"):
        model = gr.Radio(
            [(f"{m.name} ({m.licence})", key) for key, m in MODELS.items()], value=DEFAULT_MODEL, label="Model",
        )
        aspect = gr.Radio([*ASPECTS, CUSTOM], value=DEFAULT_ASPECT, label="Aspect Ratio")
        with gr.Row(visible=False) as custom_size:
            width = gr.Number(1024, label="Width", precision=0, minimum=MIN_SIDE, step=MULTIPLE)
            height = gr.Number(1024, label="Height", precision=0, minimum=MIN_SIDE, step=MULTIPLE)
        with gr.Row():
            quality = gr.Radio(step_choices(DEFAULT_MODEL), value=DEFAULT_QUALITY, label="Steps", scale=3)
            count = gr.Radio(list(range(1, MAX_IMAGES + 1)), value=1, label="Images", scale=2)
        custom_steps = gr.Slider(
            1, MODELS[DEFAULT_MODEL].max_steps, value=MODELS[DEFAULT_MODEL].steps[DEFAULT_QUALITY], step=1,
            label="Number of steps", visible=False, elem_id="steps",
        )
        with gr.Row():
            random_seed = gr.Checkbox(True, label="Random seed", info="Untick to repeat an image or compare settings")
            seed = gr.Number(0, label="Seed", precision=0, minimum=0, maximum=MAX_SEED, visible=False, elem_id="seed")
            guidance = gr.Slider(
                1, 10, value=3.5, step=0.1, label="Guidance", info="How closely to follow the prompt",
                visible=MODELS[DEFAULT_MODEL].guidance_range is not None, elem_id="guidance",
            )
        setup_note = gr.Markdown(
            describe_setup(DEFAULT_MODEL, DEFAULT_ASPECT, None, None, DEFAULT_QUALITY, None)[0], elem_id="setup-note"
        )
    with gr.Accordion("Styles", open=False, elem_id="styles-panel"):
        styles = gr.CheckboxGroup(list(STYLES), show_label=False, label="Styles", container=False, elem_id="styles")
        final_prompt = gr.Textbox(
            label="Final prompt", interactive=False, visible=False, lines=2, max_lines=6, elem_id="final-prompt"
        )
    with gr.Accordion("LoRAs", open=False, elem_id="loras-panel"):
        own_loras = [*loras.local_files(), *loras.my_loras()]
        gr.Markdown(
            f"{'Choose one of yours, or type' if own_loras else 'Type'} a Hugging Face LoRA made for FLUX.1 as "
            "`owner/name`. Links work too.",
            elem_id="loras-note",
        )
        lora_rows = []
        for number in range(1, loras.MAX_LORAS + 1):
            with gr.Row(elem_classes="lora"):
                source = gr.Dropdown(
                    own_loras, value=None, label=f"LoRA {number}", allow_custom_value=True, scale=5, min_width=260,
                )
                # Custom values, because the page can still send the old file just after a slot is emptied.
                file = gr.Dropdown(
                    [], value=None, label="File", visible=False, allow_custom_value=True, scale=4, min_width=220,
                )
                weight = gr.Slider(
                    -loras.MAX_WEIGHT, loras.MAX_WEIGHT, value=1.0, step=0.05, label="Weight", scale=3, min_width=200,
                )
                remove = gr.Button("Remove", size="sm", min_width=90, visible=False, elem_classes="remove")
            lora_rows.append((source, file, weight, remove, gr.Markdown(elem_classes="lora-hint")))
        trigger_button = gr.Button("Add trigger words to prompt", size="sm", elem_id="add-triggers")
    with gr.Column(elem_id="stage"):
        result = gr.Image(
            type="filepath", format="png", interactive=False, show_label=False, label="Result", buttons=[],
            elem_id="result",
        )
        grid = gr.Gallery(
            label="Batch", show_label=False, format="png", columns=2, object_fit="contain", allow_preview=False,
            interactive=False, visible=False, buttons=[], elem_id="batch",
        )
        info = gr.Markdown(elem_id="info")
        with gr.Row(elem_id="actions"):
            back = gr.Button("Back to batch", size="sm", visible=False, elem_id="back")
            full_size = gr.Button("Full size", size="sm", visible=False, elem_id="full-size")
            seed_button = gr.Button("Use seed", size="sm", visible=False, elem_id="use-seed")
            reuse = gr.Button("Reuse settings", size="sm", visible=False, elem_id="reuse")
            download = gr.DownloadButton("Download", size="sm", visible=False, elem_id="download")
            download_batch = gr.DownloadButton("Download batch", size="sm", visible=False, elem_id="download-batch")
    strip = gr.Gallery(
        label="History", show_label=False, format="png", columns=8, fit_columns=False, height="auto", object_fit="cover", allow_preview=False,
        interactive=False, visible=False, buttons=[], elem_id="history",
    )

    view = [result, grid, info, back, full_size, seed_button, reuse, download, download_batch, strip, batch_style]
    controls = [
        prompt, model, aspect, width, height, count, quality, custom_steps, styles, random_seed, seed, guidance,
        *[control for source, file, weight, *_ in lora_rows for control in (source, file, weight)],
    ]
    buttons = [generate_button, stop_button, ticker, progress_style]
    quick = {"show_progress": "hidden", "api_visibility": "private"}

    # Workers are separate on ZeroGPU; elsewhere everyone shares one GPU.
    on_gpu = {"concurrency_id": "gpu", "concurrency_limit": 4 if runtime.ON_ZEROGPU else 1}

    creating = generate_button.click(begin, session, [*buttons, session], queue=False, **quick).then(
        create, [session, *controls], view, **quick, **on_gpu,
    )
    # Gradio 6.34 doesn't run `then` after an error, so each outcome is handled separately.
    creating.success(finish, session, [*buttons, *view], queue=False, **quick)
    creating.failure(finish, session, [*buttons, *view], queue=False, **quick)
    stop_button.click(stop, session, [*buttons, *view], cancels=creating, queue=False, **quick)

    ticker.tick(show_progress, session, progress_style, queue=False, **quick)

    sizing = [model, aspect, width, height, quality, custom_steps]
    gr.on(
        [control.change for control in sizing], describe_setup, sizing, [setup_note, custom_size, custom_steps],
        queue=False, **quick,
    )
    # `input` is only the visitor's own choice, so that Reuse settings isn't overwritten by the defaults.
    model.change(lambda key: gr.update(choices=step_choices(key)), model, quality, queue=False, **quick)
    model.input(model_controls, model, [custom_steps, guidance], queue=False, **quick)
    gr.on([prompt.change, styles.change], preview_prompt, [prompt, styles], final_prompt, trigger_mode="always_last", queue=False, **quick)
    wand_button.click(
        improve, [prompt, rewrite, *[row[0] for row in lora_rows]],
        [prompt, wand_button, generate_button, undo_button, rewrite], **quick, **on_gpu,
    )
    undo_button.click(undo_improve, rewrite, [prompt, undo_button, rewrite], queue=False, **quick)
    random_seed.change(lambda on: gr.update(visible=not on), random_seed, seed, queue=False, **quick)
    lora_sources = [row[0] for row in lora_rows]
    for source, file, weight, remove, hint in lora_rows:
        # `file` is passed so that Reuse settings keeps the file it restored.
        source.change(look_up_lora, [source, file], [file, hint, remove], queue=False, **quick)
        source.change(
            drop_triggers, [prompt, added_triggers, *lora_sources], [prompt, added_triggers], queue=False, **quick,
        )
        remove.click(lambda: EMPTY_SLOT, None, [source, file, weight], queue=False, **quick)
    trigger_button.click(
        add_triggers, [prompt, added_triggers, *lora_sources], [prompt, added_triggers], queue=False, **quick,
    )
    seed_button.click(use_seed, session, [random_seed, seed], queue=False, **quick)
    reuse.click(reuse_settings, session, [*controls, added_triggers], queue=False, **quick)
    grid.select(open_from_grid, session, view, queue=False, **quick)
    strip.select(open_from_history, session, view, queue=False, **quick)
    back.click(back_to_batch, session, view, queue=False, **quick)
    full_size.click(None, js="() => window.fluxxenFullSize()")

LAUNCH = {"theme": theme.theme, "css": theme.css, "head": theme.head, "ssr_mode": False, "footer_links": ["gradio", "settings"]}

if __name__ == "__main__":
    demo.launch(**LAUNCH)
