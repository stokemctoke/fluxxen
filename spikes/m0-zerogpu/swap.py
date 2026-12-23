"""Swap FLUX.1 transformers on the GPU while keeping the CPU copies."""

from itertools import chain


class SwappableModule:
    """A module whose weights can visit the GPU and be dropped again.

    The CPU tensors are never modified, so evicting only drops the GPU copy;
    nothing is copied back.
    """

    def __init__(self, module):
        self.module = module
        self.cpu = {name: t.data for name, t in self._tensors()}
        self.on_gpu = False

    def _tensors(self):
        return chain(self.module.named_parameters(), self.module.named_buffers())

    def load(self, device="cuda"):
        if not self.on_gpu:
            for name, t in self._tensors():
                t.data = self.cpu[name].to(device)
            self.on_gpu = True

    def evict(self):
        for name, t in self._tensors():
            t.data = self.cpu[name]
        self.on_gpu = False


class TransformerSwitcher:
    """Keeps at most one transformer on the GPU and attaches it to the pipeline."""

    def __init__(self, pipe, modules, device="cuda"):
        self.pipe = pipe
        self.modules = modules
        self.device = device

    def ensure(self, key):
        """Make `key` active. Returns True if weights had to be moved."""
        target = self.modules[key]
        moved = not target.on_gpu
        # Evict first: two transformers plus the text encoders exceed 48 GB.
        for other_key, other in self.modules.items():
            if other_key != key and other.on_gpu:
                other.evict()
        target.load(self.device)
        self.pipe.register_modules(transformer=target.module)
        return moved


class LoadedModules:
    """Keeps every transformer on the GPU; switching only changes which one is attached."""

    def __init__(self, pipe, modules, device="cuda"):
        self.pipe = pipe
        self.modules = {key: module.to(device) for key, module in modules.items()}

    def ensure(self, key):
        self.pipe.register_modules(transformer=self.modules[key])
        return False
