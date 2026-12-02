# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
from __future__ import annotations
from copy import copy
from typing import Any
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.models.yolo.pose.val import PoseValidator
from ultralytics.nn.tasks import PoseModel
from ultralytics.utils import DEFAULT_CFG


class PoseTrainer(DetectionTrainer):
    def __init__(self, cfg=DEFAULT_CFG, overrides: dict[str, Any] | None = None):
        if overrides is None:
            overrides = {}
        overrides["task"] = "pose"
        super().__init__(cfg, overrides)

    def get_model(self, cfg=None, weights=None, verbose=True):
        return PoseModel(
            cfg, nc=self.data["nc"], ch=self.data["channels"], data_kpt_shape=self.data["kpt_shape"], verbose=verbose
        )

    def set_model_attributes(self):
        super().set_model_attributes()
        self.model.kpt_shape = self.data["kpt_shape"]
        self.model.kpt_oks_sigmas = self.data.get("kpt_oks_sigmas")
        kpt_names = self.data.get("kpt_names")
        if not kpt_names:
            names = list(map(str, range(self.model.kpt_shape[0])))
            kpt_names = {i: names for i in range(self.model.nc)}
        self.model.kpt_names = kpt_names

    def get_validator(self):
        return PoseValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args))

    def get_dataset(self) -> dict[str, Any]:
        data = super().get_dataset()
        if "kpt_shape" not in data:
            raise KeyError(f"No `kpt_shape` in the {self.args.data}. See https://docs.ultralytics.com/datasets/pose")
        return data
