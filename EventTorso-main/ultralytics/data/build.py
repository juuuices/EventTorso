# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
from __future__ import annotations
import math
import os
import random
from collections.abc import Iterator
from typing import Any
import numpy as np
import torch
from torch.utils.data import dataloader
from ultralytics.data.dataset import YOLODataset
from ultralytics.data.utils import get_split_fraction
from ultralytics.utils import colorstr
from ultralytics.utils.torch_utils import TORCH_2_0


class InfiniteDataLoader(dataloader.DataLoader):
    def __init__(self, *args: Any, **kwargs: Any):
        if not TORCH_2_0:
            kwargs.pop("prefetch_factor", None)
        super().__init__(*args, **kwargs)
        object.__setattr__(self, "batch_sampler", _RepeatSampler(self.batch_sampler))
        self.iterator = None

    def __len__(self) -> int:
        return len(self.batch_sampler.sampler)

    def __iter__(self) -> Iterator:
        if self.iterator is None:
            self.iterator = self._get_iterator()
        for _ in range(len(self)):
            yield next(self.iterator)

    def __del__(self):
        try:
            for w in getattr(self.iterator, "_workers", ()):
                if w.is_alive():
                    w.terminate()
            self.close()
        except Exception:
            pass

    def close(self):
        if hasattr(self.iterator, "_workers"):
            self.iterator._shutdown_workers()

    def reset(self):
        self.close()
        self.iterator = None


class _RepeatSampler:
    def __init__(self, sampler: Any):
        self.sampler = sampler

    def __iter__(self) -> Iterator:
        while True:
            yield from iter(self.sampler)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_yolo_dataset(cfg, img_path, batch, data, mode="train", rect=False, stride=32):
    return YOLODataset(
        img_path=img_path,
        imgsz=cfg.imgsz,
        batch_size=batch,
        augment=mode == "train",
        hyp=cfg,
        rect=cfg.rect or rect,
        single_cls=cfg.single_cls,
        stride=stride,
        pad=0.0 if mode == "train" else 0.5,
        prefix=colorstr(f"{mode}: "),
        classes=cfg.classes,
        data=data,
        fraction=get_split_fraction(cfg.fraction, "train" if mode == "train" else cfg.split),
    )


def build_dataloader(dataset, batch, workers, shuffle=True, rank=-1, drop_last=False, pin_memory=True, device="cuda"):
    batch = min(batch, len(dataset))
    drop_last = drop_last and len(dataset) > batch > 0 and (len(dataset) % batch != 0)
    batches = (len(dataset) // batch if drop_last else math.ceil(len(dataset) / batch)) if batch else 0
    nw = min(os.cpu_count() or 1, workers, 0 if batches <= 1 else batches)
    generator = torch.Generator()
    generator.manual_seed((6148914691236517205 + torch.initial_seed() - 1) % (1 << 64))
    return InfiniteDataLoader(
        dataset=dataset,
        batch_size=batch,
        shuffle=shuffle,
        num_workers=nw,
        prefetch_factor=(4 if shuffle else 2) if nw else None,
        pin_memory=str(device).startswith("cuda") and pin_memory,
        collate_fn=dataset.collate_fn,
        worker_init_fn=seed_worker,
        generator=generator,
        drop_last=drop_last,
    )
