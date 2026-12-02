# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
from __future__ import annotations
from itertools import repeat
from multiprocessing.pool import ThreadPool
from pathlib import Path
import torch
from ultralytics.utils import LOCAL_RANK, LOGGER, NUM_THREADS, TQDM
from ultralytics.utils.instance import Instances
from .augment import Compose, Format, LetterBox, v8_transforms
from .base import BaseDataset
from .utils import (
    HELP_URL,
    get_hash,
    img2label_paths,
    load_dataset_cache_file,
    save_dataset_cache_file,
    verify_image_label,
)

DATASET_CACHE_VERSION = "1.0.12"


class YOLODataset(BaseDataset):
    def __init__(self, *args, data: dict, **kwargs):
        self.data = data
        (nkpt, ndim) = self.data.get("kpt_shape", (0, 0))
        if nkpt <= 0 or ndim not in {2, 3}:
            raise ValueError(
                "'kpt_shape' in data.yaml missing or incorrect. Should be a list with [number of keypoints, number of dims (2 for x,y or 3 for x,y,visible)], i.e. 'kpt_shape: [17, 3]'"
            )
        super().__init__(*args, channels=self.data.get("channels", 3), **kwargs)

    def cache_labels(self, path: Path = Path("./labels.cache")) -> dict:
        x = {"labels": []}
        (nm, nf, ne, nc, msgs) = (0, 0, 0, 0, [])
        desc = f"{self.prefix}Scanning {path.parent / path.stem}..."
        total = len(self.im_files)
        with ThreadPool(NUM_THREADS) as pool:
            (func, iterable) = self.verify_args()
            results = pool.imap(func=func, iterable=iterable)
            pbar = TQDM(results, desc=desc, total=total)
            for result in pbar:
                (label, nm_f, nf_f, ne_f, nc_f, msg) = self.result_to_label(result)
                nm += nm_f
                nf += nf_f
                ne += ne_f
                nc += nc_f
                if label is not None:
                    x["labels"].append(label)
                if msg:
                    msgs.append(msg)
                pbar.desc = f"{desc} {self.scan_summary(nf, nm, ne, nc)}"
            pbar.close()
        if msgs:
            LOGGER.info("\n".join(msgs))
        if nf == 0 and x["labels"]:
            if self.augment:
                raise ValueError(f"{self.prefix}No labels found in {path}. {HELP_URL}")
            LOGGER.warning(f"{self.prefix}No labels found in {path}. {HELP_URL}")
        x["hash"] = self.get_cache_hash()
        x["results"] = (nf, nm, ne, nc, total)
        x["msgs"] = msgs
        if x["labels"]:
            save_dataset_cache_file(self.prefix, path, x, DATASET_CACHE_VERSION)
        return x

    def get_label_files(self) -> list[str]:
        self.label_files = img2label_paths(self.im_files)
        return self.label_files

    def get_cache_hash(self) -> str:
        nc = self.data.get("bg_class_idx") or len(self.data["names"])
        scan_args = (True, nc, self.data.get("kpt_shape"), self.single_cls)
        return get_hash(self.label_files + self.im_files + [str(scan_args)])

    def scan_summary(self, nf: int, nm: int, ne: int, nc: int) -> str:
        return f"{nf} images, {nm + ne} backgrounds, {nc} corrupt"

    def verify_args(self) -> tuple:
        (nkpt, ndim) = self.data.get("kpt_shape", (0, 0))
        return (
            verify_image_label,
            zip(
                self.im_files,
                self.label_files,
                repeat(self.prefix),
                repeat(self.data.get("bg_class_idx") or len(self.data["names"])),
                repeat(nkpt),
                repeat(ndim),
                repeat(self.single_cls),
            ),
        )

    def result_to_label(self, result: list) -> tuple[dict | None, int, int, int, int, str]:
        (im_file, lb, shape, keypoint, nm_f, nf_f, ne_f, nc_f, msg) = result
        label = (
            {
                "im_file": im_file,
                "shape": shape,
                "cls": lb[:, 0:1],
                "bboxes": lb[:, 1:],
                "keypoints": keypoint,
                "normalized": True,
                "bbox_format": "xywh",
            }
            if im_file
            else None
        )
        return (label, nm_f, nf_f, ne_f, nc_f, msg)

    def verify_labels(self, labels, cache_path):
        if not sum((len(label["cls"]) for label in labels)) and self.augment:
            raise ValueError(f"No labels found in {cache_path}")

    def _load_or_scan_cache(self, cache_path: Path, cache_hash: str) -> tuple[dict, bool]:
        try:
            (cache, exists) = (load_dataset_cache_file(cache_path), True)
            assert cache["version"] == DATASET_CACHE_VERSION
            assert cache["hash"] == cache_hash
        except Exception:
            (cache, exists) = (self.cache_labels(cache_path), False)
        return (cache, exists)

    def get_labels(self) -> list[dict]:
        label_files = self.get_label_files()
        cache_path = Path(label_files[0]).parent.with_suffix(".cache")
        (cache, exists) = self._load_or_scan_cache(cache_path, self.get_cache_hash())
        (nf, nm, ne, nc, n) = cache.pop("results")
        if exists and LOCAL_RANK in {-1, 0}:
            d = f"Scanning {cache_path}... {self.scan_summary(nf, nm, ne, nc)}"
            TQDM(None, desc=self.prefix + d, total=n, initial=n)
            if cache["msgs"]:
                LOGGER.info("\n".join(cache["msgs"]))
        labels = cache["labels"]
        if not labels:
            issues = "\n  ".join(sorted(set(cache["msgs"]))) or "no error details"
            raise RuntimeError(f"No valid images found in {cache_path}.\n  {issues}\n{HELP_URL}")
        [cache.pop(k) for k in ("hash", "version", "msgs")]
        self.im_files = [lb["im_file"] for lb in labels]
        self.verify_labels(labels, cache_path)
        return labels

    def build_transforms(self, hyp):
        if self.augment:
            hyp.mosaic = hyp.mosaic if not self.rect else 0.0
            transforms = v8_transforms(self, self.imgsz, hyp)
        else:
            transforms = Compose([LetterBox(new_shape=self.imgsz, scaleup=False)])
        transforms.append(
            Format(
                bbox_format="xywh",
                normalize=True,
                return_keypoint=True,
                batch_idx=True,
                bgr=hyp.bgr if self.augment else 0.0,
            )
        )
        return transforms

    def close_mosaic(self, hyp):
        hyp.mosaic = 0.0
        self.transforms = self.build_transforms(hyp)

    def update_labels_info(self, label):
        bboxes = label.pop("bboxes")
        label.pop("segments", None)
        keypoints = label.pop("keypoints", None)
        label["instances"] = Instances(
            bboxes, keypoints, bbox_format=label.pop("bbox_format"), normalized=label.pop("normalized")
        )
        return label

    @staticmethod
    def collate_fn(batch):
        result = {}
        for key in batch[0]:
            values = [item[key] for item in batch]
            if key == "img":
                result[key] = torch.stack(values, 0)
            elif key in {"keypoints", "bboxes", "cls"}:
                result[key] = torch.cat(values, 0)
            elif key == "batch_idx":
                result[key] = torch.cat([value + i for (i, value) in enumerate(values)], 0)
            else:
                result[key] = tuple(values)
        return result
