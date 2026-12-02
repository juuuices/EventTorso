# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
from __future__ import annotations
import glob
import math
import os
from copy import copy, deepcopy
from pathlib import Path
from typing import Any
import cv2
import numpy as np
from torch.utils.data import Dataset
from ultralytics.data.utils import FORMATS_HELP_MSG, HELP_URL, IMG_FORMATS, check_file_speeds, get_split_fraction
from ultralytics.utils import DEFAULT_CFG, IterableSimpleNamespace
from ultralytics.utils.patches import imread


class BaseDataset(Dataset):
    def __init__(
        self,
        img_path: str | list[str],
        imgsz: int | tuple[int, int] = 640,
        augment: bool = True,
        hyp: IterableSimpleNamespace = DEFAULT_CFG,
        prefix: str = "",
        rect: bool = False,
        batch_size: int = 16,
        stride: int = 32,
        pad: float = 0.5,
        single_cls: bool = False,
        classes: list[int] | None = None,
        fraction: float = 1.0,
        channels: int = 3,
    ):
        super().__init__()
        self.img_path = img_path
        self.imgsz = imgsz
        self.augment = augment
        self.single_cls = single_cls
        self.prefix = prefix
        self.fraction = get_split_fraction(fraction, "train")
        self.channels = channels
        self.cv2_flag = {1: cv2.IMREAD_GRAYSCALE, 3: cv2.IMREAD_COLOR}.get(channels, cv2.IMREAD_UNCHANGED)
        self.im_files = self.get_img_files(self.img_path)
        self.labels = self.get_labels()
        self.update_labels(include_class=classes)
        self.ni = len(self.labels)
        self.rect = rect
        self.batch_size = batch_size
        self.stride = stride
        self.pad = pad
        if self.rect:
            assert self.batch_size is not None
            self.set_rectangle()
        self.buffer = []
        self.max_buffer_length = min((self.ni, self.batch_size * 8, 1000)) if self.augment else 0
        (self.ims, self.im_hw0, self.im_hw) = ([None] * self.ni, [None] * self.ni, [None] * self.ni)
        self.transforms = self.build_transforms(hyp=copy(hyp))

    def get_img_files(self, img_path: str | list[str]) -> list[str]:
        try:
            f = []
            for p in img_path if isinstance(img_path, list) else [img_path]:
                p = Path(p)
                if p.is_dir():
                    f += glob.glob(str(Path(glob.escape(p)) / "**" / "*.*"), recursive=True)
                elif p.is_file() and p.suffix[1:].lower() in IMG_FORMATS:
                    f.append(str(p))
                elif p.is_file():
                    with open(p, encoding="utf-8") as t:
                        t = t.read().strip().splitlines()
                        parent = str(p.parent) + os.sep
                        f += [x.replace("./", parent, 1) if x.startswith("./") else x for x in t]
                else:
                    raise FileNotFoundError(f"{self.prefix}{p} does not exist")
            im_files = sorted((x.replace("/", os.sep) for x in f if x.rpartition(".")[-1].lower() in IMG_FORMATS))
            assert im_files, f"{self.prefix}No images found in {img_path}. {FORMATS_HELP_MSG}"
        except Exception as e:
            raise FileNotFoundError(f"{self.prefix}Error loading data from {img_path}\n{HELP_URL}") from e
        count = self.fraction if isinstance(self.fraction, int) else max(1, round(len(im_files) * self.fraction))
        im_files = im_files[:count] if count < len(im_files) else im_files
        check_file_speeds(im_files, prefix=self.prefix)
        return im_files

    def update_labels(self, include_class: list[int] | None) -> None:
        include_class_array = np.array(include_class).reshape(1, -1)
        for i in range(len(self.labels)):
            if include_class is not None:
                cls = self.labels[i]["cls"]
                bboxes = self.labels[i]["bboxes"]
                keypoints = self.labels[i].get("keypoints")
                j = (cls == include_class_array).any(1)
                self.labels[i]["cls"] = cls[j]
                self.labels[i]["bboxes"] = bboxes[j]
                if keypoints is not None:
                    self.labels[i]["keypoints"] = keypoints[j]
            if self.single_cls:
                self.labels[i]["cls"][:] = 0

    def _load_source(self, i):
        image = imread(self.im_files[i], flags=self.cv2_flag)
        if image is None:
            raise FileNotFoundError(f"Image Not Found {self.im_files[i]}")
        return image

    def load_image(self, i):
        image = self.ims[i]
        if image is not None:
            return (image, self.im_hw0[i], self.im_hw[i])
        image = self._load_source(i)
        (h0, w0) = image.shape[:2]
        ratio = self.imgsz / max(h0, w0)
        if ratio != 1:
            (width, height) = (min(math.ceil(w0 * ratio), self.imgsz), min(math.ceil(h0 * ratio), self.imgsz))
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
        if image.ndim == 2:
            image = image[..., None]
        if self.augment:
            (self.ims[i], self.im_hw0[i], self.im_hw[i]) = (image, (h0, w0), image.shape[:2])
            self.buffer.append(i)
            if 1 < len(self.buffer) >= self.max_buffer_length:
                oldest = self.buffer.pop(0)
                (self.ims[oldest], self.im_hw0[oldest], self.im_hw[oldest]) = (None, None, None)
        return (image, (h0, w0), image.shape[:2])

    def set_rectangle(self) -> None:
        bi = np.floor(np.arange(self.ni) / self.batch_size).astype(int)
        nb = bi[-1] + 1
        s = np.array([x.pop("shape") for x in self.labels])
        ar = s[:, 0] / s[:, 1]
        irect = ar.argsort()
        self.im_files = [self.im_files[i] for i in irect]
        self.labels = [self.labels[i] for i in irect]
        ar = ar[irect]
        shapes = [[1, 1]] * nb
        for i in range(nb):
            ari = ar[bi == i]
            (mini, maxi) = (ari.min(), ari.max())
            if maxi < 1:
                shapes[i] = [maxi, 1]
            elif mini > 1:
                shapes[i] = [1, 1 / mini]
        self.batch_shapes = np.ceil(np.array(shapes) * self.imgsz / self.stride + self.pad).astype(int) * self.stride
        self.batch = bi

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.transforms(self.get_image_and_label(index))

    def get_image_and_label(self, index):
        label = deepcopy(self.labels[index])
        label.pop("shape", None)
        (label["img"], label["ori_shape"], label["resized_shape"]) = self.load_image(index)
        label["ratio_pad"] = (
            label["resized_shape"][0] / label["ori_shape"][0],
            label["resized_shape"][1] / label["ori_shape"][1],
        )
        if self.rect:
            label["rect_shape"] = self.batch_shapes[self.batch[index]]
        return self.update_labels_info(label)

    def __len__(self) -> int:
        return len(self.labels)

    def update_labels_info(self, label: dict[str, Any]) -> dict[str, Any]:
        return label

    def build_transforms(self, hyp: IterableSimpleNamespace):
        raise NotImplementedError

    def get_labels(self) -> list[dict[str, Any]]:
        raise NotImplementedError
