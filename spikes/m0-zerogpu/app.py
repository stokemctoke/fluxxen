"""Fluxxen M0: measure FLUX.1 model switching on ZeroGPU. Throwaway code.

FLUXXEN_STRATEGY selects what is placed on CUDA at startup:
  swap    text encoders, VAE and Schnell; Dev moves in when asked for (default)
  cpu     text encoders and VAE only; both transformers move in when asked for
  single  FLUXXEN_MODEL only (baseline for one Space per model)
  both    Q8 copies of Schnell and Dev, all on CUDA; nothing moves on a switch.
          Uses only ungated files, so it needs no HF_TOKEN.
FLUXXEN_DRY_RUN=1 skips the models, for checking the page without a GPU.
"""

import time

BOOT = time.perf_counter()

import spaces  # must be imported before torch

import json
import os
import shutil
from pathlib import Path

import gradio as gr
from PIL import Image

DRY_RUN = os.getenv("FLUXXEN_DRY_RUN") == "1"
STRATEGY = os.getenv("FLUXXEN_STRATEGY", "swap")
SINGLE_MODEL = os.getenv("FLUXXEN_MODEL", "flux1-schnell")
PROMPT = "a tiny astronaut hatching from an egg on the moon"

# Text encoders and VAE identical to the ones in both FLUX.1 repos, but not gated.
SHARED_REPO = "ostris/Flex.1-alpha"
SHARED_REVISION = "5dd0b1bc2a9421b891abcf7c9218993f696dd550"

# Defaults from the diffusers Flux documentation (the model cards are gated).
# The two models need different schedulers.
MODELS = {
    "flux1-schnell": {
        "repo": "black-forest-labs/FLUX.1-schnell",
        "revision": "169573f54945f633efbe126a40a5676b4228363c",
        "steps": 4,
        "guidance": 0.0,
        "max_sequence_length": 256,
        "duration": 45,
        "scheduler": {"shift": 1.0, "use_dynamic_shifting": False},
        "gguf": ("city96/FLUX.1-schnell-gguf", "flux1-schnell-Q8_0.gguf", "f495746ed9c5efcf4661f53ef05401dceadc17d2"),
    },
    "flux1-dev": {
        "repo": "black-forest-labs/FLUX.1-dev",
        "revision": "45d95c497444bbaebe766e1528792fc9158c0c3a",
        "steps": 50,
        "guidance": 3.5,
        "max_sequence_length": 512,
        "duration": 110,
        "scheduler": {
            "shift": 3.0,
            "use_dynamic_shifting": True,
            "base_shift": 0.5,
            "max_shift": 1.15,
            "base_image_seq_len": 256,
            "max_image_seq_len": 4096,
        },
        "gguf": ("city96/FLUX.1-dev-gguf", "flux1-dev-Q8_0.gguf", "3c60ac659f4b1f2ab3ca8bd4488272069b36a148"),
    },
}
BENCHMARK = ["flux1-schnell", "flux1-schnell", "flux1-dev", "flux1-dev", "flux1-schnell"]

if STRATEGY not in ("swap", "cpu", "single", "both"):
    raise SystemExit(f"Unknown FLUXXEN_STRATEGY: {STRATEGY!r}")
if SINGLE_MODEL not in MODELS:
    raise SystemExit(f"Unknown FLUXXEN_MODEL: {SINGLE_MODEL!r}")

ACTIVE = [SINGLE_MODEL] if STRATEGY == "single" else list(MODELS)
startup = {"strategy": STRATEGY, "dry_run": DRY_RUN}
pipe = switcher = None
schedulers = {}
worker_calls = 0  # changes only inside a ZeroGPU worker, so 1 means a fresh worker


def load_transformer(key):
    import torch
    from diffusers import FluxTransformer2DModel, GGUFQuantizationConfig
    from huggingface_hub import hf_hub_download

    cfg = MODELS[key]
    if STRATEGY == "both":
        repo, filename, revision = cfg["gguf"]
        return FluxTransformer2DModel.from_single_file(
            hf_hub_download(repo, filename, revision=revision),
            config=str(Path(__file__).parent / "configs" / key),  # the default config is in the gated repo
            quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
            dtype=torch.bfloat16,
        )
    return FluxTransformer2DModel.from_pretrained(
        cfg["repo"], revision=cfg["revision"], subfolder="transformer", dtype=torch.bfloat16
    )


def load_models():
    global pipe, switcher
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler, FluxPipeline

    from swap import LoadedModules, SwappableModule, TransformerSwitcher

    transformers = {}
    for key in ACTIVE:
        cfg = MODELS[key]
        started = time.perf_counter()
        try:
            transformers[key] = load_transformer(key)
        except OSError as error:  # includes gated and missing repos
            raise SystemExit(
                f"Could not load {key}: {error}\n"
                f"If this is an access error, sign in as the HF_TOKEN account, accept the licence at "
                f"https://huggingface.co/{cfg['repo']}, then restart."
            ) from error
        startup[f"load_{key}_s"] = round(time.perf_counter() - started, 1)

    started = time.perf_counter()
    pipe = FluxPipeline.from_pretrained(
        SHARED_REPO, revision=SHARED_REVISION, transformer=None, dtype=torch.bfloat16
    )
    pipe.to("cuda")
    startup["load_shared_s"] = round(time.perf_counter() - started, 1)

    for key in ACTIVE:
        schedulers[key] = FlowMatchEulerDiscreteScheduler(**MODELS[key]["scheduler"])

    if STRATEGY == "both":
        switcher = LoadedModules(pipe, transformers)
        return
    modules = {key: SwappableModule(model) for key, model in transformers.items()}
    switcher = TransformerSwitcher(pipe, modules)
    if STRATEGY != "cpu":
        switcher.ensure(ACTIVE[0])


def duration(key, prompt, steps, seed):
    return MODELS[key]["duration"]


@spaces.GPU(duration=duration)
def generate(key, prompt, steps, seed):
    global worker_calls
    entered = time.time()
    worker_calls += 1
    stats = {"worker_pid": os.getpid(), "worker_call": worker_calls, "entered": entered}
    if DRY_RUN:
        time.sleep(0.05)
        return Image.new("RGB", (1024, 1024), "#2B2B2B"), stats | {"switch_s": 0.0, "generate_s": 0.05}

    import torch

    cfg = MODELS[key]
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    stats["moved_weights"] = switcher.ensure(key)
    pipe.scheduler = schedulers[key]
    torch.cuda.synchronize()
    stats["switch_s"] = round(time.perf_counter() - started, 2)

    started = time.perf_counter()
    image = pipe(
        prompt,
        width=1024,
        height=1024,
        num_inference_steps=int(steps),
        guidance_scale=cfg["guidance"],
        max_sequence_length=cfg["max_sequence_length"],
        generator=torch.Generator("cpu").manual_seed(int(seed)),
    ).images[0]
    stats["generate_s"] = round(time.perf_counter() - started, 2)
    stats["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
    return image, stats


def run_once(key, prompt, steps, seed):
    started = time.time()
    image, stats = generate(key, prompt, steps, seed)
    # Queueing plus, for a fresh worker, moving the startup weights to the GPU.
    stats["wait_s"] = round(stats.pop("entered") - started, 2)
    stats["total_s"] = round(time.time() - started, 2)
    return image, {"model": key, "steps": int(steps), **stats}


def run_single(key, prompt, steps, seed, log):
    image, row = run_once(key, prompt, steps, seed)
    log = log + [row]
    return image, log, report(log)


def run_benchmark(prompt, seed, log):
    for key in BENCHMARK:
        if key in ACTIVE:
            image, row = run_once(key, prompt, MODELS[key]["steps"], seed)
            log = log + [row]
            yield image, log, report(log)


def report(log):
    return json.dumps({"startup": startup, "runs": log}, indent=2)


def host_info():
    disk = shutil.disk_usage(os.path.expanduser("~"))
    info = {"disk_total_gb": round(disk.total / 1e9), "disk_free_gb": round(disk.free / 1e9)}
    for name in ("memory.max", "memory.current"):
        try:
            with open(f"/sys/fs/cgroup/{name}") as f:
                value = f.read().strip()
            info[name] = value if value == "max" else f"{int(value) / 1e9:.0f} GB"
        except OSError:
            pass
    return info


if not DRY_RUN:
    load_models()
startup["host"] = host_info()
startup["ready_s"] = round(time.perf_counter() - BOOT, 1)  # excludes ZeroGPU's own packing step
print(json.dumps(startup, indent=2), flush=True)

with gr.Blocks(title="Fluxxen M0") as demo:
    gr.Markdown(f"# Fluxxen M0: ZeroGPU spike\nStrategy: `{STRATEGY}`")
    runs = gr.State([])
    with gr.Row():
        with gr.Column():
            model = gr.Dropdown(ACTIVE, value=ACTIVE[0], label="Model")
            prompt = gr.Textbox(PROMPT, label="Prompt")
            steps = gr.Slider(1, 50, MODELS[ACTIVE[0]]["steps"], step=1, label="Steps")
            seed = gr.Number(0, label="Seed", precision=0)
            single = gr.Button("Generate", variant="primary")
            bench = gr.Button("Run benchmark")
        image = gr.Image(label="Result", format="png")
    results = gr.Code(report([]), language="json", label="Timings")

    model.change(lambda key: MODELS[key]["steps"], model, steps, show_progress="hidden")
    single.click(run_single, [model, prompt, steps, seed, runs], [image, runs, results], concurrency_id="gpu")
    bench.click(run_benchmark, [prompt, seed, runs], [image, runs, results], concurrency_id="gpu")

if __name__ == "__main__":
    demo.launch()
