# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
from __future__ import annotations
import functools
import math
import os
import platform
import random
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any
import numpy as np
import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_weights
from ultralytics import __version__
from ultralytics.utils import DEFAULT_CFG_DICT, DEFAULT_CFG_KEYS, LOGGER, NUM_THREADS, TORCH_VERSION, colorstr
from ultralytics.utils.checks import check_version
from ultralytics.utils.patches import torch_load

TORCH_1_11 = check_version(TORCH_VERSION, "1.11.0")
TORCH_2_0 = check_version(TORCH_VERSION, "2.0.0")
TORCH_2_2 = check_version(TORCH_VERSION, "2.2.0")


def smart_inference_mode(mode=True):
    if mode:
        return torch.inference_mode()

    def decorate(fn):
        @functools.wraps(fn)
        def call(*args, **kwargs):
            with torch.inference_mode(False), torch.no_grad():
                return fn(*args, **kwargs)

        return call

    return decorate


def autocast(enabled, device="cuda"):
    dtype = enabled if isinstance(enabled, torch.dtype) else torch.float16
    return torch.amp.autocast(device, enabled=bool(enabled) and device == "cuda", dtype=dtype)


def parse_device(device=""):
    if isinstance(device, torch.device):
        device = "cpu" if device.type == "cpu" else str(device)
    device = str(device).lower().replace("cuda:", "").strip()
    if device in {"none", "cuda"}:
        device = "" if device == "none" else "0"
    if device not in {"", "cpu"} and (not device.isdigit()):
        raise ValueError("Use device=cpu or one CUDA index such as device=0")
    return device


def select_device(device="", newline=False, verbose=True):
    device = parse_device(device)
    if device == "cpu" or (not device and (not torch.cuda.is_available())):
        selected = torch.device("cpu")
        torch.set_num_threads(NUM_THREADS)
        label = platform.processor() or "CPU"
    else:
        index = int(device) if device else torch.cuda.current_device()
        if not torch.cuda.is_available() or index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {index} is unavailable")
        torch.cuda.set_device(index)
        selected = torch.device("cuda", index)
        label = torch.cuda.get_device_name(index)
    if verbose:
        LOGGER.info(f"Ultralytics {__version__} torch-{TORCH_VERSION} {selected} ({label})")
    return selected


def unwrap_model(model):
    return model


def fuse_conv_and_bn(conv, bn):
    (conv.weight, conv.bias) = fuse_conv_bn_weights(
        conv.weight, conv.bias, bn.running_mean, bn.running_var, bn.eps, bn.weight, bn.bias
    )
    q = getattr(conv, "weight_quantizer", None)
    if q is not None:
        q.amax = q.amax * (bn.weight / torch.sqrt(bn.running_var + bn.eps)).abs().view_as(q.amax)
    return conv.requires_grad_(False)


# def model_info(model, detailed=False, verbose=True, imgsz=640):
#     params = sum((p.numel() for p in model.parameters()))
#     gradients = sum((p.numel() for p in model.parameters() if p.requires_grad))
#     layers = sum((not m._modules for m in model.modules()))
#     if verbose:
#         LOGGER.info(f"Model summary: {layers:,} layers, {params:,} parameters, {gradients:,} gradients")
#     return (layers, params, gradients)


def model_info(model, detailed=False, verbose=True, imgsz=640, return_gflops=True):
    params = sum(p.numel() for p in model.parameters())
    gradients = sum(p.numel() for p in model.parameters() if p.requires_grad)
    layers = sum(not m._modules for m in model.modules())
    summary = (layers, params, gradients)

    if not verbose and not return_gflops:
        return summary

    from thop import profile
    from itertools import chain

    height, width = (imgsz, imgsz) if isinstance(imgsz, int) else imgsz

    with torch.no_grad():
        net = deepcopy(model).eval()
        ref = next(chain(net.parameters(), net.buffers()), torch.empty(0))
        dtype = ref.dtype if ref.is_floating_point() else torch.float32
        x = torch.zeros((1, 3, height, width), device=ref.device, dtype=dtype)

        macs, _ = profile(net, inputs=(x,), verbose=False)

    gflops = 2.0 * macs / 1e9

    if verbose:
        LOGGER.info(
            f"Model summary: {layers:,} layers, {params:,} parameters, "
            f"{gradients:,} gradients, {gflops:.3f} GFLOPs "
            f"(input {list(x.shape)})"
        )

    if return_gflops:
        return layers, params, gradients, gflops
    return summary


def initialize_weights(model):
    for m in model.modules():
        t = type(m)
        if t is nn.Conv2d:
            pass
        elif t is nn.BatchNorm2d:
            m.eps = 0.001
            m.momentum = 0.03


def copy_attr(a, b, include=(), exclude=()):
    for k, v in b.__dict__.items():
        if len(include) and k not in include or k.startswith("_") or k in exclude:
            continue
        else:
            setattr(a, k, v)


def intersect_dicts(da, db, exclude=()):
    return {
        k: v for (k, v) in da.items() if k in db and all((x not in k for x in exclude)) and (v.shape == db[k].shape)
    }


def one_cycle(y1=0.0, y2=1.0, steps=100):
    return lambda x: max((1 - math.cos(x * math.pi / steps)) / 2, 0) * (y2 - y1) + y1


def init_seeds(seed=0, deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if deterministic:
        if TORCH_2_0:
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.deterministic = True
            if TORCH_2_2:
                torch.utils.deterministic.fill_uninitialized_memory = False
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
            os.environ["PYTHONHASHSEED"] = str(seed)
        else:
            LOGGER.warning("Upgrade to torch>=2.0.0 for deterministic training.")
    else:
        unset_deterministic()


def unset_deterministic():
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False
    if TORCH_2_2:
        torch.utils.deterministic.fill_uninitialized_memory = True
    os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
    os.environ.pop("PYTHONHASHSEED", None)


class ModelEMA:
    def __init__(self, model, decay=0.9999, tau=2000, updates=0):
        self.ema = deepcopy(unwrap_model(model)).eval()
        self.updates = updates
        self.decay = lambda x: decay * (1 - math.exp(-x / tau))
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.enabled = True
        self._pairs = None

    def update(self, model):
        if self.enabled:
            self.updates += 1
            d = self.decay(self.updates)
            if self._pairs is None:
                msd = unwrap_model(model).state_dict()
                (ema_v, model_v) = ([], [])
                for k, v in self.ema.state_dict().items():
                    if v.dtype.is_floating_point:
                        ema_v.append(v)
                        model_v.append(msd[k])
                self._pairs = (ema_v, model_v)
            (ema_v, model_v) = self._pairs
            if ema_v:
                torch._foreach_lerp_(ema_v, model_v, 1 - d)
            else:
                for v, m in zip(ema_v, model_v):
                    v.mul_(d).add_(m, alpha=1 - d)

    def update_attr(self, model, include=(), exclude=()):
        if self.enabled:
            copy_attr(self.ema, unwrap_model(model), include, exclude)


def strip_optimizer(f: str | Path = "best.pt", s: str = "", updates: dict[str, Any] | None = None) -> dict[str, Any]:
    try:
        x = torch_load(f, map_location=torch.device("cpu"))
        assert isinstance(x, dict), "checkpoint is not a Python dictionary"
        assert "model" in x, "'model' missing from checkpoint"
    except Exception as e:
        LOGGER.warning(f"Skipping {f}, not a valid Ultralytics model: {e}")
        return {}
    metadata = {
        "date": datetime.now().astimezone().isoformat(),
        "version": __version__,
        "license": "AGPL-3.0 License (https://ultralytics.com/license)",
        "docs": "https://docs.ultralytics.com",
    }
    if x.get("ema"):
        x["model"] = x["ema"]
    if hasattr(x["model"], "args"):
        x["model"].args = dict(x["model"].args)
    if hasattr(x["model"], "criterion"):
        x["model"].criterion = None
    x["model"].half()
    for p in x["model"].parameters():
        p.requires_grad = False
    args = {**DEFAULT_CFG_DICT, **x.get("train_args", {})}
    for k in ("optimizer", "best_fitness", "stopper", "ema", "updates", "scaler"):
        x[k] = None
    x["epoch"] = -1
    x["train_args"] = {k: v for (k, v) in args.items() if k in DEFAULT_CFG_KEYS}
    combined = {**metadata, **x, **(updates or {})}
    torch.save(combined, s or f)
    mb = os.path.getsize(s or f) / 1000000.0
    LOGGER.info(f"Optimizer stripped from {f},{(f' saved as {s},' if s else '')} {mb:.1f}MB")
    return combined


def convert_optimizer_state_dict_to_fp16(state_dict):
    for state in state_dict["state"].values():
        for k, v in state.items():
            if (
                k not in {"step", "exp_avg", "exp_avg_sq", "square_avg"}
                and isinstance(v, torch.Tensor)
                and (v.dtype is torch.float32)
            ):
                state[k] = v.half()
    return state_dict


class EarlyStopping:
    def __init__(self, patience=50):
        self.best_fitness = 0.0
        self.best_epoch = 0
        self.patience = patience or float("inf")
        self.possible_stop = False

    def __call__(self, epoch, fitness):
        if fitness is None:
            return False
        if fitness > self.best_fitness or self.best_fitness == 0:
            self.best_epoch = epoch
            self.best_fitness = fitness
        delta = epoch - self.best_epoch
        self.possible_stop = delta >= self.patience - 1
        stop = delta >= self.patience
        if stop:
            prefix = colorstr("EarlyStopping: ")
            LOGGER.info(
                f"{prefix}Training stopped early as no improvement observed in last {self.patience} epochs. Best results observed at epoch {self.best_epoch}, best model saved as best.pt.\nTo update EarlyStopping(patience={self.patience}) pass a new patience value, i.e. `patience=300` or use `patience=0` to disable EarlyStopping."
            )
        return stop
