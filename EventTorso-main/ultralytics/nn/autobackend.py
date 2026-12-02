# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
from torch import nn
from ultralytics.nn.backends.pytorch import PyTorchBackend


def check_class_names(names):
    names = dict(enumerate(names)) if isinstance(names, list) else names
    names = dict(sorted(((int(key), str(value)) for (key, value) in names.items())))
    if not names or list(names) != list(range(len(names))):
        raise ValueError("Class names must use consecutive indices starting at zero.")
    return names


class AutoBackend(nn.Module):
    def __init__(self, model, device, fp16=False, end2end=None):
        super().__init__()
        if not isinstance(model, nn.Module) and Path(model).suffix.lower() != ".pt":
            raise ValueError("Validation requires a local .pt checkpoint.")
        self.backend = PyTorchBackend(
            deepcopy(model) if isinstance(model, nn.Module) else model,
            device=device,
            fp16=fp16 and device.type == "cuda",
            end2end=end2end,
        )
        self.format = "pt"
        self.backend.names = check_class_names(self.backend.names)

    def __getattr__(self, name):
        if "backend" in self.__dict__ and hasattr(self.backend, name):
            return getattr(self.backend, name)
        return super().__getattr__(name)

    def forward(self, image, **kwargs):
        return self.backend.forward(image, **kwargs)

    def eval(self):
        self.backend.model.eval()
        return super().eval()
