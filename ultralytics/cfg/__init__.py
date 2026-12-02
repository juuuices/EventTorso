# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
from ultralytics.utils import DEFAULT_CFG_DICT, ROOT, YAML, IterableSimpleNamespace


def cfg2dict(cfg):
    if isinstance(cfg, (str, Path)):
        return YAML.load(cfg)
    return vars(cfg) if isinstance(cfg, SimpleNamespace) else cfg


def get_cfg(cfg=DEFAULT_CFG_DICT, overrides=None):
    values = dict(cfg2dict(cfg))
    overrides = cfg2dict(overrides) if overrides else {}
    unknown = overrides.keys() - DEFAULT_CFG_DICT.keys() - {"save_dir"}
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    values.update(overrides)
    for key, value in values.items():
        default = DEFAULT_CFG_DICT.get(key)
        if value is None:
            if default is not None:
                raise TypeError(f"{key} cannot be None")
            continue
        if isinstance(default, bool) and (not isinstance(value, bool)):
            raise TypeError(f"{key} must be bool")
        if (
            isinstance(default, int)
            and (not isinstance(default, bool))
            and (not isinstance(value, int) or isinstance(value, bool))
        ):
            raise TypeError(f"{key} must be int")
        if isinstance(default, float) and (not isinstance(value, (int, float)) or isinstance(value, bool)):
            raise TypeError(f"{key} must be numeric")
        if key in {"epochs", "batch", "imgsz", "nbs", "max_det"} and value <= 0:
            raise ValueError(f"{key} must be positive")
        if key in {"workers", "close_mosaic", "seed"} and value < 0:
            raise ValueError(f"{key} must be nonnegative")
        if key in {
            "lr0",
            "lrf",
            "momentum",
            "weight_decay",
            "hsv_h",
            "hsv_s",
            "hsv_v",
            "translate",
            "perspective",
            "flipud",
            "fliplr",
            "bgr",
            "mosaic",
            "conf",
            "iou",
            "fraction",
            "multi_scale",
        } and (not 0 <= value <= 1):
            raise ValueError(f"{key} must be in [0, 1]")
    if values["task"] != "pose" or values["mode"] not in {"train", "val"}:
        raise ValueError("Only pose train and val are supported")
    return IterableSimpleNamespace(**values)


def get_save_dir(args, name=None):
    from ultralytics.utils.files import increment_path

    if getattr(args, "save_dir", None):
        return Path(args.save_dir).resolve()
    project = Path(args.project) if args.project else ROOT.parent / "runs" / "pose"
    return increment_path(project / (name or args.name or args.mode), exist_ok=args.exist_ok).resolve()
