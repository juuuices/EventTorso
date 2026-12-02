# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
from __future__ import annotations
from copy import deepcopy
import numpy as np
import torch
from ultralytics.cfg import get_cfg, get_save_dir
from ultralytics.data.utils import check_det_dataset
from ultralytics.nn.autobackend import AutoBackend
from ultralytics.utils import TQDM
from ultralytics.utils.checks import check_imgsz
from ultralytics.utils.ops import Profile
from ultralytics.utils.torch_utils import autocast, select_device, smart_inference_mode, unwrap_model


class BaseValidator:
    def __init__(self, dataloader=None, save_dir=None, args=None):
        self.args = get_cfg(overrides=args)
        self.dataloader = dataloader
        self.stride = None
        self.data = None
        self.device = None
        self.batch_i = None
        self.training = True
        self.names = None
        self.seen = None
        self.nc = None
        self.iouv = None
        self.speed = {"preprocess": 0.0, "inference": 0.0, "loss": 0.0, "postprocess": 0.0}
        self.save_dir = save_dir or get_save_dir(self.args)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        if self.args.conf is None:
            self.args.conf = 0.001
        if self.args.iou is None:
            self.args.iou = 0.7
        self.args.imgsz = check_imgsz(self.args.imgsz, max_dim=1)

    @property
    def num_images(self):
        return len(self.dataloader.dataset)

    @smart_inference_mode()
    def __call__(self, trainer=None, model=None):
        self.training = trainer is not None
        model = self.get_model(model, trainer)
        if self.training:
            (self.device, self.data) = (trainer.device, trainer.data)
            model.end2end = self.args.nms is False
            self.args.quantize = 16 if trainer.amp else None
            model = model.float().eval()
            self.loss = {key: torch.zeros_like(value) for (key, value) in trainer.loss_items.items()}
        else:
            model = AutoBackend(
                model=model or self.args.model,
                device=select_device(self.args.device),
                fp16=False,
                end2end=self.args.nms is False,
            )
            self.device = model.device
            self.args.quantize = None
            (self.stride, self.names) = (model.stride, model.names)
            self.args.imgsz = check_imgsz(self.args.imgsz, stride=self.stride, max_dim=1)
            self.data = check_det_dataset(self.args.data, split=self.args.split)
            if self.device.type == "cpu":
                self.args.workers = 0
            self.dataloader = self.dataloader or self.get_dataloader(self.data[self.args.split], self.args.batch)
            model.eval()
        dt = tuple((Profile(device=self.device) for _ in range(4)))
        bar = TQDM(self.dataloader, desc=self.get_desc(), total=len(self.dataloader))
        self.init_metrics(unwrap_model(model))
        for batch_i, batch in enumerate(bar):
            self.batch_i = batch_i
            with dt[0]:
                batch = self.preprocess(batch)
            with autocast(self.training and self.args.quantize == 16, device=self.device.type):
                with dt[1]:
                    preds = model(batch["img"])
                with dt[2]:
                    if self.training:
                        for key, value in model.loss(batch, preds)[1].items():
                            self.loss[key] += value
            with dt[3]:
                preds = self.postprocess(preds)
            self.update_metrics(preds, batch)
        stats = self.get_stats()
        self.speed = dict(zip(self.speed, (item.t / self.num_images * 1000.0 for item in dt)))
        self.finalize_metrics()
        self.print_results()
        if self.training:
            loss = {key: value.cpu() / len(self.dataloader) for (key, value) in self.loss.items()}
            return {
                key: round(float(value), 5)
                for (key, value) in {**stats, **trainer.label_loss_items(loss, prefix="val")}.items()
            }
        return stats

    def match_predictions(self, pred_classes, true_classes, iou):
        correct = np.zeros((pred_classes.shape[0], self.iouv.shape[0]), dtype=bool)
        iou = (iou * (true_classes[:, None] == pred_classes)).cpu().numpy()
        thresholds = self.iouv.cpu().numpy()
        matched = np.zeros((iou.shape[0], len(thresholds)), dtype=bool)
        for index in np.flatnonzero((iou >= thresholds.min()).any(0)):
            available = np.where(matched, 0, iou[:, index, None])
            target = available.argmax(0)
            correct[index] = available[target, range(len(thresholds))] >= thresholds
            matched[target, range(len(thresholds))] |= correct[index]
        return torch.from_numpy(correct)

    @smart_inference_mode(False)
    def get_model(self, model, trainer=None):
        return trainer.ema.ema if trainer is not None else deepcopy(model)

    def preprocess_targets(self, batch: dict) -> dict:
        for key, value in batch.items():
            if key != "img" and isinstance(value, torch.Tensor):
                batch[key] = value.to(self.device, non_blocking=self.device.type == "cuda")
        return batch
