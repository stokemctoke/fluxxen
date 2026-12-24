"""Loads the models and picks which one the pipeline uses."""

from .models import CONFIG, MODELS, SHARED


class PipelineManager:
    """Holds one pipeline and every requested transformer of the same family.

    Everything is loaded once, at startup: ZeroGPU workers are copies of this process, so a
    model loaded later would not reach the workers that are already running.
    """

    def __init__(self, keys, copy="Q8", low_vram=False):
        self.keys = list(keys)
        self.copy = copy
        self.low_vram = low_vram
        self.pipe = None
        self.transformers = {}
        self.schedulers = {}

    def load(self):
        import torch
        from diffusers import (
            FlowMatchEulerDiscreteScheduler,
            FluxPipeline,
            FluxTransformer2DModel,
            GGUFQuantizationConfig,
        )
        from huggingface_hub import hf_hub_download

        for key in self.keys:
            model = MODELS[key]
            print(f"Loading {model.name} {self.copy}. The first time, this is a large download.", flush=True)
            self.transformers[key] = FluxTransformer2DModel.from_single_file(
                hf_hub_download(model.repo, model.files[self.copy], revision=model.revision),
                config=str(CONFIG / "transformers" / key),
                quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
                dtype=torch.bfloat16,
            )
            self.schedulers[key] = FlowMatchEulerDiscreteScheduler(**model.scheduler)

        shared = SHARED[MODELS[self.keys[0]].family]
        print("Loading text encoders. The first time, this downloads about 10 GB.", flush=True)
        self.pipe = FluxPipeline.from_pretrained(
            shared["repo"],
            revision=shared["revision"],
            transformer=self.transformers[self.keys[0]],
            dtype=torch.bfloat16,
        )
        self.pipe.set_progress_bar_config(disable=True)
        if self.low_vram:
            self.pipe.enable_model_cpu_offload()
        else:
            for transformer in self.transformers.values():
                transformer.to("cuda")
            self.pipe.to("cuda")

    def ensure(self, key):
        """Return the pipeline, set up for `key`."""
        if key not in self.transformers:
            raise ValueError(f"{key} is not loaded")
        if self.pipe.transformer is not self.transformers[key]:
            self.pipe.register_modules(transformer=self.transformers[key])
            if self.low_vram:
                self.pipe.enable_model_cpu_offload()  # its hooks belong to the previous transformer
        self.pipe.scheduler = self.schedulers[key]
        return self.pipe
