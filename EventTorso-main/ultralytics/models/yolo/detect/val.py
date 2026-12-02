# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
from __future__ import annotations
from pathlib import Path
from typing import Any
import numpy as np
import torch
from ultralytics.data import build_dataloader, build_yolo_dataset
from ultralytics.engine.validator import BaseValidator
from ultralytics.utils import DEFAULT_CFG, LOGGER, nms, ops
from ultralytics.utils.metrics import box_iou


class DetectionValidator(BaseValidator):
    def __init__(self, dataloader=None, save_dir=None, args=None):
        super().__init__(dataloader, save_dir, args)
        self.iouv = torch.linspace(0.5, 0.95, 10)
        self.niou = self.iouv.numel()

    @staticmethod
    def _check_max_det(args, datasets: dict[str, torch.utils.data.Dataset]) -> None:
        maxima = {
            split: max(
                (
                    len(label["cls"])
                    for subset in getattr(dataset, "datasets", [dataset])
                    if hasattr(subset, "labels")
                    for label in subset.labels
                    if isinstance(label, dict) and getattr(label.get("cls"), "ndim", 0) > 0
                ),
                default=0,
            )
            for (split, dataset) in datasets.items()
        }
        observed = max(maxima.values())
        if observed <= args.max_det:
            return
        split_counts = ", ".join((f"{split}={count}" for (split, count) in maxima.items()))
        message = f"Dataset images contain up to {observed} objects ({split_counts}), but max_det={args.max_det}. This mismatch can cap recall and produce invalid validation metrics. Raising it may increase validation cost but cannot increase model or export capacity, which may cap recall."
        if args.max_det == DEFAULT_CFG.max_det:
            args.max_det = observed
            message += f" Setting max_det={observed} to match the observed maximum."
        else:
            message += f" Keeping the user-specified max_det={args.max_det}."
        LOGGER.warning(message)

    def preprocess(self, batch: dict[str, Any]) -> dict[str, Any]:
        batch = self.preprocess_targets(batch)
        batch["img"] = batch["img"].to(self.device, non_blocking=self.device.type not in {"cpu", "mps"})
        batch["img"] = (batch["img"].half() if self.args.quantize == 16 else batch["img"].float()) / 255
        return batch

    def init_metrics(self, model):
        if not self.training:
            self._check_max_det(self.args, {self.args.split: self.dataloader.dataset})
        (self.names, self.nc) = (model.names, len(model.names))
        self.end2end = getattr(model, "end2end", False)
        native_model = model.model if getattr(model, "format", None) == "pt" else model
        if self.end2end:
            native_model.set_head_attr(max_det=self.args.max_det, agnostic_nms=self.args.agnostic_nms)
        self.seen = 0
        self.metrics.names = self.names
        self.metrics.clear_stats()
        self.metrics.clear_image_metrics()

    def postprocess(self, preds: torch.Tensor) -> list[dict[str, torch.Tensor]]:
        outputs = nms.non_max_suppression(
            preds,
            self.args.conf,
            self.args.iou,
            nc=self.nc,
            multi_label=True,
            agnostic=self.args.single_cls or self.args.agnostic_nms,
            max_det=self.args.max_det,
            end2end=self.end2end,
            rotated=False,
        )
        return [{"bboxes": x[:, :4], "conf": x[:, 4], "cls": x[:, 5], "extra": x[:, 6:]} for x in outputs]

    def _prepare_batch(self, si: int, batch: dict[str, Any]) -> dict[str, Any]:
        idx = batch["batch_idx"] == si
        cls = batch["cls"][idx].squeeze(-1)
        bbox = batch["bboxes"][idx]
        ori_shape = batch["ori_shape"][si]
        imgsz = batch["img"].shape[2:]
        ratio_pad = batch["ratio_pad"][si]
        if cls.shape[0]:
            bbox = ops.xywh2xyxy(bbox) * torch.tensor(imgsz, device=self.device)[[1, 0, 1, 0]]
        return {
            "cls": cls,
            "bboxes": bbox,
            "ori_shape": ori_shape,
            "imgsz": imgsz,
            "ratio_pad": ratio_pad,
            "im_file": batch["im_file"][si],
        }

    def _prepare_pred(self, pred: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if self.args.single_cls:
            pred["cls"] *= 0
        return pred

    def update_metrics(self, preds, batch):
        for index, pred in enumerate(preds):
            self.seen += 1
            target = self._prepare_batch(index, batch)
            pred = self._prepare_pred(pred)
            classes = target["cls"].cpu().numpy()
            self.metrics.update_stats(
                {
                    **self._process_batch(pred, target),
                    "target_cls": classes,
                    "target_img": np.unique(classes),
                    "conf": pred["conf"].cpu().numpy(),
                    "pred_cls": pred["cls"].cpu().numpy(),
                    "im_name": Path(target["im_file"]).name,
                }
            )

    def finalize_metrics(self):
        self.metrics.speed = self.speed
        self.metrics.save_dir = self.save_dir

    def get_stats(self):
        self.metrics.process(save_dir=self.save_dir, plot=False)
        stats = self.metrics.results_dict
        self.metrics.clear_stats()
        return stats

    def print_results(self) -> None:
        pf = "%22s" + "%11i" * 2 + "%11.3g" * len(self.metrics.keys)
        LOGGER.info(pf % ("all", self.seen, self.metrics.nt_per_class.sum(), *self.metrics.mean_results()))
        if self.metrics.nt_per_class.sum() == 0:
            LOGGER.warning(f"no labels found in {self.args.task} set, cannot compute metrics without labels")
        if self.args.verbose and (not self.training) and (self.nc > 1):
            for i, c in enumerate(self.metrics.ap_class_index):
                LOGGER.info(
                    pf
                    % (
                        self.names[c],
                        self.metrics.nt_per_image[c],
                        self.metrics.nt_per_class[c],
                        *self.metrics.class_result(i),
                    )
                )

    def _process_batch(self, preds: dict[str, torch.Tensor], batch: dict[str, Any]) -> dict[str, np.ndarray]:
        if batch["cls"].shape[0] == 0 or preds["cls"].shape[0] == 0:
            return {"tp": np.zeros((preds["cls"].shape[0], self.niou), dtype=bool)}
        iou = box_iou(batch["bboxes"], preds["bboxes"])
        return {"tp": self.match_predictions(preds["cls"], batch["cls"], iou).cpu().numpy()}

    def build_dataset(self, img_path, mode="val", batch=None):
        return build_yolo_dataset(self.args, img_path, batch, self.data, mode=mode, stride=self.stride)

    def get_dataloader(self, dataset_path: str, batch_size: int) -> torch.utils.data.DataLoader:
        dataset = self.build_dataset(dataset_path, batch=batch_size, mode="val")
        if self.names and len(self.names) < self.data["nc"]:
            LOGGER.warning(f"Skipping labels of classes the model (nc={len(self.names)}) cannot predict.")
            dataset.update_labels(list(range(len(self.names))))
        return build_dataloader(
            dataset, batch_size, self.args.workers, shuffle=False, rank=-1, pin_memory=self.training, device=self.device
        )
