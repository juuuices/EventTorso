# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
from __future__ import annotations


class BaseBackend:
    def __init__(self, weight, device, fp16=False):
        (self.device, self.fp16) = (device, fp16)
        self.load_model(weight)

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
