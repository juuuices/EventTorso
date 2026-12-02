# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
from __future__ import annotations
from pathlib import Path
from typing import Any
import torch
from torch import nn
from ultralytics.utils.torch_utils import unwrap_model
from .base import BaseBackend


class PyTorchBackend(BaseBackend):
    def __init__(
        self,
        weight: str | Path | nn.Module,
        device: torch.device,
        fp16: bool = False,
        fuse: bool = True,
        verbose: bool = True,
        end2end: bool | None = None,
    ):
        self.fuse = fuse
        self.verbose = verbose
        self.end2end_override = end2end
        super().__init__(weight, device, fp16)

    def load_model(self, weight: str | Path | nn.Module) -> None:
        from ultralytics.nn.tasks import BaseModel, load_checkpoint

        model = weight if isinstance(weight, torch.nn.Module) else load_checkpoint(weight, device=self.device)[0]
        if self.end2end_override is not None and hasattr(model, "end2end"):
            model.end2end = self.end2end_override
        if self.fuse and hasattr(model, "fuse"):
            model = model.fuse(verbose=self.verbose) if isinstance(model, BaseModel) else model.fuse()
        model = model.to(self.device)
        if hasattr(model, "kpt_shape"):
            self.kpt_shape = model.kpt_shape
        self.stride = max(int(model.stride.max()), 32) if hasattr(model, "stride") else 32
        self.names = model.module.names if hasattr(model, "module") else getattr(model, "names", {})
        self.colors = getattr(model, "colors", None)
        self.channels = model.yaml.get("channels", 3) if hasattr(model, "yaml") else 3
        model.half() if self.fp16 else model.float()
        for p in model.parameters():
            p.requires_grad = False
        self.model = model
        self.end2end = getattr(model, "end2end", False)
        self.base_model = isinstance(unwrap_model(model), BaseModel)

    def forward(
        self, im: torch.Tensor, augment: bool = False, embed: list | None = None, **kwargs: Any
    ) -> torch.Tensor | list[torch.Tensor]:
        if not self.base_model:
            return self.model(im, **kwargs)
        return self.model(im, augment=augment, embed=embed, **kwargs)
