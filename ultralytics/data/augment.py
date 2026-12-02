# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
from __future__ import annotations
import math
import random
from typing import Any
import cv2
import numpy as np
import torch
from ultralytics.utils.instance import Instances


class BaseTransform:
    def __call__(self, labels):
        params = self.get_params(labels)
        labels = self.apply_image(labels, params)
        labels = self.apply_instances(labels, params)
        return labels

    def get_params(self, labels):
        return {}

    def apply_image(self, labels, params=None):
        return labels

    def apply_instances(self, labels, params=None):
        return labels


class Compose:
    def __init__(self, transforms):
        self.transforms = transforms if isinstance(transforms, list) else [transforms]

    def __call__(self, data):
        for t in self.transforms:
            data = t(data)
        return data

    def append(self, transform):
        self.transforms.append(transform)


class BaseMixTransform(BaseTransform):
    def __init__(self, dataset, p=0.0) -> None:
        self.dataset = dataset
        self.p = p

    def __call__(self, labels: dict[str, Any]) -> dict[str, Any]:
        if random.uniform(0, 1) > self.p:
            return labels
        params = self.get_params(labels)
        labels = self.apply_image(labels, params)
        labels = self.apply_instances(labels, params)
        labels.pop("mix_labels", None)
        return labels

    def get_params(self, labels: dict[str, Any]) -> dict[str, Any]:
        indexes = self.get_indexes()
        if isinstance(indexes, int):
            indexes = [indexes]
        mix_labels = [self.dataset.get_image_and_label(i) for i in indexes]
        labels["mix_labels"] = mix_labels
        return {"mix_labels": mix_labels}


class Mosaic(BaseMixTransform):
    def __init__(self, dataset, imgsz: int = 640, p: float = 1.0):
        assert 0 <= p <= 1.0, f"The probability should be in range [0, 1], but got {p}."
        super().__init__(dataset=dataset, p=p)
        self.imgsz = imgsz
        self.border = (-imgsz // 2, -imgsz // 2)

    def get_indexes(self):
        return random.choices(list(self.dataset.buffer), k=3)

    def get_params(self, labels: dict[str, Any]) -> dict[str, Any]:
        params = super().get_params(labels)
        assert labels.get("rect_shape") is None, "rect and mosaic are mutually exclusive."
        assert len(labels.get("mix_labels", [])), "There are no other images for mosaic augment."
        s = self.imgsz
        layout = []
        (yc, xc) = (int(random.uniform(-x, 2 * s + x)) for x in self.border)
        for i in range(4):
            labels_patch = labels if i == 0 else labels["mix_labels"][i - 1]
            img = labels_patch["img"]
            (h, w) = labels_patch.get("resized_shape", img.shape[:2])
            if i == 0:
                (x1a, y1a, x2a, y2a) = (max(xc - w, 0), max(yc - h, 0), xc, yc)
                (x1b, y1b, x2b, y2b) = (w - (x2a - x1a), h - (y2a - y1a), w, h)
            elif i == 1:
                (x1a, y1a, x2a, y2a) = (xc, max(yc - h, 0), min(xc + w, s * 2), yc)
                (x1b, y1b, x2b, y2b) = (0, h - (y2a - y1a), min(w, x2a - x1a), h)
            elif i == 2:
                (x1a, y1a, x2a, y2a) = (max(xc - w, 0), yc, xc, min(s * 2, yc + h))
                (x1b, y1b, x2b, y2b) = (w - (x2a - x1a), 0, w, min(y2a - y1a, h))
            elif i == 3:
                (x1a, y1a, x2a, y2a) = (xc, yc, min(xc + w, s * 2), min(s * 2, yc + h))
                (x1b, y1b, x2b, y2b) = (0, 0, min(w, x2a - x1a), min(y2a - y1a, h))
            padw = x1a - x1b
            padh = y1a - y1b
            layout.append(
                {
                    "labels_patch": labels_patch,
                    "x1a": x1a,
                    "y1a": y1a,
                    "x2a": x2a,
                    "y2a": y2a,
                    "x1b": x1b,
                    "y1b": y1b,
                    "x2b": x2b,
                    "y2b": y2b,
                    "padw": padw,
                    "padh": padh,
                    "img_shape": (h, w),
                }
            )
        params["layout"] = layout
        return params

    def apply_image(self, labels: dict[str, Any], params: dict[str, Any] | None = None) -> dict[str, Any]:
        layout = params["layout"]
        img4 = np.full((self.imgsz * 2, self.imgsz * 2, labels["img"].shape[2]), 114, dtype=np.uint8)
        for item in layout:
            labels_patch = item["labels_patch"]
            img = labels_patch["img"]
            (x1a, y1a, x2a, y2a) = (item["x1a"], item["y1a"], item["x2a"], item["y2a"])
            (x1b, y1b, x2b, y2b) = (item["x1b"], item["y1b"], item["x2b"], item["y2b"])
            img4[y1a:y2a, x1a:x2a] = img[y1b:y2b, x1b:x2b]
        labels["img"] = img4
        return labels

    def apply_instances(self, labels: dict[str, Any], params: dict[str, Any] | None = None) -> dict[str, Any]:
        layout = params["layout"]
        mosaic_labels = []
        for item in layout:
            padw = item["padw"]
            padh = item["padh"]
            labels_patch = self._update_labels(item["labels_patch"], padw, padh, item.get("img_shape"))
            mosaic_labels.append(labels_patch)
        final_labels = self._cat_labels(mosaic_labels)
        labels.update(final_labels)
        return labels

    @staticmethod
    def _update_labels(labels, padw: int, padh: int, img_shape: tuple[int, int] | None = None) -> dict[str, Any]:
        (nh, nw) = img_shape if img_shape is not None else labels["img"].shape[:2]
        labels["instances"].convert_bbox(format="xyxy")
        labels["instances"].denormalize(nw, nh)
        labels["instances"].add_padding(padw, padh)
        return labels

    def _cat_labels(self, mosaic_labels: list[dict[str, Any]]) -> dict[str, Any]:
        if not mosaic_labels:
            return {}
        cls = []
        instances = []
        imgsz = self.imgsz * 2
        for labels in mosaic_labels:
            cls.append(labels["cls"])
            instances.append(labels["instances"])
        final_labels = {
            "im_file": mosaic_labels[0]["im_file"],
            "ori_shape": mosaic_labels[0]["ori_shape"],
            "resized_shape": (imgsz, imgsz),
            "cls": np.concatenate(cls, 0),
            "instances": Instances.concatenate(instances, axis=0),
        }
        final_labels["instances"].clip(imgsz, imgsz)
        good = final_labels["instances"].remove_zero_area_boxes()
        final_labels["cls"] = final_labels["cls"][good]
        return final_labels


class RandomPerspective(BaseTransform):
    def __init__(
        self,
        degrees: float = 0.0,
        translate: float = 0.1,
        scale: float | tuple[float, float] = 0.5,
        shear: float = 0.0,
        perspective: float = 0.0,
        size: tuple[int, int] | None = None,
    ):
        self.degrees = degrees
        self.translate = translate
        self.scale = scale
        self.shear = shear
        self.perspective = perspective
        self.size = size

    def _compute_affine_matrix(self, img: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, float]:
        C = np.eye(3, dtype=np.float32)
        C[0, 2] = -img.shape[1] / 2
        C[1, 2] = -img.shape[0] / 2
        P = np.eye(3, dtype=np.float32)
        P[2, 0] = random.uniform(-self.perspective, self.perspective)
        P[2, 1] = random.uniform(-self.perspective, self.perspective)
        R = np.eye(3, dtype=np.float32)
        a = random.uniform(-self.degrees, self.degrees)
        if isinstance(self.scale, (tuple, list)):
            s = random.uniform(self.scale[0], self.scale[1])
        else:
            s = random.uniform(1 - self.scale, 1 + self.scale)
        R[:2] = cv2.getRotationMatrix2D(angle=a, center=(0, 0), scale=s)
        S = np.eye(3, dtype=np.float32)
        S[0, 1] = math.tan(random.uniform(-self.shear, self.shear) * math.pi / 180)
        S[1, 0] = math.tan(random.uniform(-self.shear, self.shear) * math.pi / 180)
        T = np.eye(3, dtype=np.float32)
        T[0, 2] = random.uniform(0.5 - self.translate, 0.5 + self.translate) * size[0]
        T[1, 2] = random.uniform(0.5 - self.translate, 0.5 + self.translate) * size[1]
        M = T @ S @ R @ P @ C
        return (M, s)

    def get_params(self, labels: dict[str, Any]) -> dict[str, Any]:
        img = labels["img"]
        if (rect_shape := labels.get("rect_shape")) is not None:
            size = (int(rect_shape[1]), int(rect_shape[0]))
        else:
            size = (img.shape[1], img.shape[0]) if self.size is None else self.size
        orig_shape = img.shape[:2]
        (M, scale) = self._compute_affine_matrix(img, size)
        return {"M": M, "scale": scale, "orig_shape": orig_shape, "size": size}

    def apply_image(self, labels: dict[str, Any], params: dict[str, Any] | None = None) -> dict[str, Any]:
        img = labels["img"]
        M = params["M"]
        size = params["size"]
        if self.perspective:
            img = cv2.warpPerspective(img, M, dsize=size, borderValue=(114, 114, 114, 114))
        else:
            img = cv2.warpAffine(img, M[:2], dsize=size, borderValue=(114, 114, 114, 114))
        if img.ndim == 2:
            img = img[..., None]
        labels["img"] = img
        labels["resized_shape"] = img.shape[:2]
        return labels

    def apply_instances(self, labels, params):
        classes = labels["cls"]
        instances = labels.pop("instances")
        instances.convert_bbox("xyxy")
        instances.denormalize(*params["orig_shape"][::-1])
        (matrix, scale) = (params["M"], params["scale"])
        boxes = self.apply_bboxes(instances.bboxes, matrix)
        points = instances.bboxes[:, [0, 1, 2, 3, 0, 3, 2, 1]].reshape(-1, 4, 2)
        homogeneous_w = points @ matrix[2, :2] + matrix[2, 2]
        keypoints = (
            self.apply_keypoints(instances.keypoints, matrix, params["size"])
            if instances.keypoints is not None
            else None
        )
        transformed = Instances(boxes, keypoints, bbox_format="xyxy", normalized=False)
        transformed.clip(*params["size"])
        instances.scale(scale_w=scale, scale_h=scale, bbox_only=True)
        keep = (homogeneous_w.min(1) * homogeneous_w.max(1) > 0) & self.box_candidates(
            box1=instances.bboxes.T, box2=transformed.bboxes.T, area_thr=0.1
        )
        labels["instances"] = transformed[keep]
        labels["cls"] = classes[keep]
        return labels

    def apply_bboxes(self, bboxes: np.ndarray, M: np.ndarray) -> np.ndarray:
        n = len(bboxes)
        if n == 0:
            return bboxes
        xy = np.ones((n * 4, 3), dtype=bboxes.dtype)
        xy[:, :2] = bboxes[:, [0, 1, 2, 3, 0, 3, 2, 1]].reshape(n * 4, 2)
        xy = xy @ M.T
        xy = (xy[:, :2] / xy[:, 2:3] if self.perspective else xy[:, :2]).reshape(n, 8)
        x = xy[:, [0, 2, 4, 6]]
        y = xy[:, [1, 3, 5, 7]]
        return np.concatenate((x.min(1), y.min(1), x.max(1), y.max(1)), dtype=bboxes.dtype).reshape(4, n).T

    def apply_keypoints(self, keypoints: np.ndarray, M: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        (n, nkpt) = keypoints.shape[:2]
        if n == 0:
            return keypoints
        xy = np.ones((n * nkpt, 3), dtype=keypoints.dtype)
        visible = keypoints[..., 2].reshape(n * nkpt, 1)
        xy[:, :2] = keypoints[..., :2].reshape(n * nkpt, 2)
        xy = xy @ M.T
        xy = xy[:, :2] / xy[:, 2:3]
        out_mask = (xy[:, 0] < 0) | (xy[:, 1] < 0) | (xy[:, 0] > size[0]) | (xy[:, 1] > size[1])
        visible[out_mask] = 0
        return np.concatenate([xy, visible], axis=-1).reshape(n, nkpt, 3)

    @staticmethod
    def box_candidates(
        box1: np.ndarray,
        box2: np.ndarray,
        wh_thr: int = 2,
        ar_thr: int = 100,
        area_thr: float = 0.1,
        eps: float = 1e-16,
    ) -> np.ndarray:
        (w1, h1) = (box1[2] - box1[0], box1[3] - box1[1])
        (w2, h2) = (box2[2] - box2[0], box2[3] - box2[1])
        ar = np.maximum(w2 / (h2 + eps), h2 / (w2 + eps))
        return (w2 > wh_thr) & (h2 > wh_thr) & (w2 * h2 / (w1 * h1 + eps) > area_thr) & (ar < ar_thr)


class RandomHSV(BaseTransform):
    def __init__(self, hgain: float = 0.5, sgain: float = 0.5, vgain: float = 0.5) -> None:
        self.hgain = hgain
        self.sgain = sgain
        self.vgain = vgain

    def apply_image(self, labels, params: dict[str, Any] | None = None):
        img = labels["img"]
        if img.shape[-1] != 3:
            return labels
        if self.hgain or self.sgain or self.vgain:
            dtype = img.dtype
            r = np.random.uniform(-1, 1, 3) * [self.hgain, self.sgain, self.vgain]
            x = np.arange(0, 256, dtype=r.dtype)
            lut_hue = ((x + r[0] * 180) % 180).astype(dtype)
            lut_sat = np.clip(x * (r[1] + 1), 0, 255).astype(dtype)
            lut_val = np.clip(x * (r[2] + 1), 0, 255).astype(dtype)
            lut_sat[0] = 0
            im_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            lut = np.stack((lut_hue, lut_sat, lut_val), -1).reshape(1, 256, 3)
            cv2.cvtColor(cv2.LUT(im_hsv, lut), cv2.COLOR_HSV2BGR, dst=img)
        return labels


class RandomFlip(BaseTransform):
    def __init__(self, p: float = 0.5, direction: str = "horizontal", flip_idx: list[int] | None = None) -> None:
        assert direction in {"horizontal", "vertical"}, f"Support direction `horizontal` or `vertical`, got {direction}"
        assert 0 <= p <= 1.0, f"The probability should be in range [0, 1], but got {p}."
        self.p = p
        self.direction = direction
        self.flip_idx = flip_idx

    def get_params(self, labels: dict[str, Any]) -> dict[str, Any]:
        img = labels["img"]
        instances = labels["instances"]
        (h, w) = img.shape[:2]
        h = 1 if instances.normalized else h
        w = 1 if instances.normalized else w
        return {
            "flip": random.random() < self.p,
            "h": h,
            "w": w,
            "direction": self.direction,
            "flip_idx": self.flip_idx,
        }

    def apply_image(self, labels: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        img = labels["img"]
        if params["flip"]:
            if params["direction"] == "vertical":
                img = np.flipud(img)
            elif params["direction"] == "horizontal":
                img = np.fliplr(img)
        labels["img"] = img
        return labels

    def apply_instances(self, labels: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        instances = labels.pop("instances")
        instances.convert_bbox(format="xywh")
        if params["flip"]:
            if params["direction"] == "vertical":
                instances.flipud(params["h"])
            elif params["direction"] == "horizontal":
                instances.fliplr(params["w"])
            if params["flip_idx"] is not None and instances.keypoints is not None:
                instances.keypoints = np.ascontiguousarray(instances.keypoints[:, params["flip_idx"], :])
        labels["instances"] = instances
        return labels


class LetterBox(BaseTransform):
    def __init__(
        self,
        new_shape: int | tuple[int, int] = (640, 640),
        auto: bool = False,
        scale_fill: bool = False,
        scaleup: bool = True,
        center: bool = True,
        stride: int = 32,
        padding_value: int = 114,
        interpolation: int = cv2.INTER_LINEAR,
    ):
        self.new_shape = new_shape
        self.auto = auto
        self.scale_fill = scale_fill
        self.scaleup = scaleup
        self.stride = stride
        self.center = center
        self.padding_value = padding_value
        self.interpolation = interpolation

    def __call__(
        self, labels: dict[str, Any] | None = None, image: np.ndarray | None = None
    ) -> dict[str, Any] | np.ndarray:
        if labels is None:
            labels = {}
        return_image_only = len(labels) == 0
        if image is not None:
            labels["img"] = image
        params = self.get_params(labels)
        labels = self.apply_image(labels, params)
        if not return_image_only:
            labels = self.apply_instances(labels, params)
        if return_image_only:
            return labels["img"]
        return labels

    def get_params(self, labels: dict[str, Any]) -> dict[str, Any]:
        img = labels["img"]
        shape = img.shape[:2]
        new_shape = labels.pop("rect_shape", self.new_shape)
        if isinstance(new_shape, int):
            new_shape = (new_shape, new_shape)
        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
        if not self.scaleup:
            r = min(r, 1.0)
        ratio = (r, r)
        new_unpad = (max(round(shape[1] * r), 1), max(round(shape[0] * r), 1))
        (dw, dh) = (new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1])
        if self.auto:
            (dw, dh) = (np.mod(dw, self.stride), np.mod(dh, self.stride))
        elif self.scale_fill:
            (dw, dh) = (0.0, 0.0)
            new_unpad = (new_shape[1], new_shape[0])
            ratio = (new_shape[1] / shape[1], new_shape[0] / shape[0])
        if self.center:
            dw /= 2
            dh /= 2
        (top, bottom) = (round(dh - 0.1) if self.center else 0, round(dh + 0.1))
        (left, right) = (round(dw - 0.1) if self.center else 0, round(dw + 0.1))
        return {
            "orig_shape": shape,
            "new_shape": new_shape,
            "ratio": ratio,
            "new_unpad": new_unpad,
            "top": top,
            "bottom": bottom,
            "left": left,
            "right": right,
        }

    def apply_image(self, labels: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        img = labels["img"]
        shape = img.shape[:2]
        new_unpad = params["new_unpad"]
        if shape[::-1] != new_unpad:
            img = cv2.resize(img, new_unpad, interpolation=self.interpolation)
        if img.ndim == 2:
            img = img[..., None]
        (h, w, c) = img.shape
        (top, bottom) = (params["top"], params["bottom"])
        (left, right) = (params["left"], params["right"])
        if c == 3:
            img = cv2.copyMakeBorder(
                img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(self.padding_value,) * 3
            )
        else:
            pad_img = np.full((h + top + bottom, w + left + right, c), fill_value=self.padding_value, dtype=img.dtype)
            pad_img[top : top + h, left : left + w] = img
            img = pad_img
        labels["img"] = img
        labels["resized_shape"] = params["new_shape"]
        return labels

    def apply_instances(self, labels: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        if "instances" in labels:
            labels = self._update_labels(labels, params["ratio"], params["left"], params["top"], params["orig_shape"])
        if labels.get("ratio_pad"):
            (gain_h, gain_w) = labels["ratio_pad"]
            (ratio_w, ratio_h) = params["ratio"]
            labels["ratio_pad"] = ((gain_h * ratio_h, gain_w * ratio_w), (params["left"], params["top"]))
        return labels

    @staticmethod
    def _update_labels(
        labels: dict[str, Any], ratio: tuple[float, float], padw: float, padh: float, orig_shape: tuple[int, int]
    ) -> dict[str, Any]:
        labels["instances"].convert_bbox(format="xyxy")
        labels["instances"].denormalize(*orig_shape[::-1])
        labels["instances"].scale(*ratio)
        labels["instances"].add_padding(padw, padh)
        return labels


class Format(BaseTransform):
    def __init__(self, bbox_format="xywh", normalize=True, return_keypoint=True, batch_idx=True, bgr=0.0):
        self.bbox_format = bbox_format
        self.normalize = normalize
        self.return_keypoint = return_keypoint
        self.batch_idx = batch_idx
        self.bgr = bgr

    def get_params(self, labels: dict[str, Any]) -> dict[str, Any]:
        img = labels.get("img")
        (h, w) = img.shape[:2] if img is not None else (0, 0)
        cls = labels.pop("cls", np.array([]))
        instances = labels.pop("instances", None)
        if instances is not None:
            instances.convert_bbox(format=self.bbox_format)
            instances.denormalize(w, h)
        return {"h": h, "w": w, "cls": cls, "instances": instances, "nl": len(instances) if instances else 0}

    def apply_image(self, labels: dict[str, Any], params: dict[str, Any] | None = None) -> dict[str, Any]:
        img = labels.pop("img", None)
        if img is not None:
            labels["img"] = self._format_img(img)
        return labels

    def apply_instances(self, labels: dict[str, Any], params: dict[str, Any] | None = None) -> dict[str, Any]:
        cls = params.get("cls", np.array([]))
        instances = params.get("instances")
        assert instances is not None, "instances are required for Format.apply_instances"
        h = params.get("h", 0)
        w = params.get("w", 0)
        nl = params.get("nl", 0)
        labels["cls"] = torch.from_numpy(cls) if nl else torch.zeros(nl, 1)
        labels["bboxes"] = torch.from_numpy(instances.bboxes) if nl else torch.zeros((nl, 4))
        if self.return_keypoint:
            labels["keypoints"] = (
                torch.empty(0, 3) if instances.keypoints is None else torch.from_numpy(instances.keypoints)
            )
            if self.normalize:
                labels["keypoints"][..., 0] /= w
                labels["keypoints"][..., 1] /= h
        if self.normalize:
            labels["bboxes"][:, [0, 2]] /= w
            labels["bboxes"][:, [1, 3]] /= h
        if self.batch_idx:
            labels["batch_idx"] = torch.zeros(nl)
        return labels

    def _format_img(self, img: np.ndarray) -> torch.Tensor:
        if len(img.shape) < 3:
            img = img[..., None]
        img = img.transpose(2, 0, 1)
        img = np.ascontiguousarray(img[::-1] if random.uniform(0, 1) > self.bgr and img.shape[0] == 3 else img)
        img = torch.from_numpy(img)
        return img


def v8_transforms(dataset, imgsz, hyp):
    flip_idx = dataset.data.get("flip_idx", [])
    if len(flip_idx) != dataset.data["kpt_shape"][0]:
        raise ValueError("flip_idx must match kpt_shape in data.yaml")
    return Compose(
        [
            Mosaic(dataset, imgsz=imgsz, p=hyp.mosaic),
            RandomPerspective(
                degrees=hyp.degrees,
                translate=hyp.translate,
                scale=hyp.scale,
                shear=hyp.shear,
                perspective=hyp.perspective,
                size=(imgsz, imgsz),
            ),
            RandomHSV(hgain=hyp.hsv_h, sgain=hyp.hsv_s, vgain=hyp.hsv_v),
            RandomFlip(direction="vertical", p=hyp.flipud, flip_idx=flip_idx),
            RandomFlip(direction="horizontal", p=hyp.fliplr, flip_idx=flip_idx),
        ]
    )
