# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
from __future__ import annotations
import ast
import functools
import inspect
import math
import re
from copy import deepcopy
from importlib import metadata
from pathlib import Path
import torch
from ultralytics.utils import LOGGER


@functools.lru_cache
def parse_version(version="0.0.0") -> tuple:
    try:
        nums = [int(x) for x in re.search("\\d+(?:\\.\\d+)*", version).group(0).split(".")]
        return tuple(nums + [0] * (3 - len(nums)))
    except Exception as e:
        LOGGER.warning(f"failure for parse_version({version}), returning (0, 0, 0): {e}")
        return (0, 0, 0)


def check_imgsz(imgsz, stride=32, min_dim=1, max_dim=2, floor=0):
    stride = int(stride.max() if isinstance(stride, torch.Tensor) else stride)
    if isinstance(imgsz, int):
        imgsz = [imgsz]
    elif isinstance(imgsz, (list, tuple)):
        imgsz = list(imgsz)
    elif isinstance(imgsz, str):
        try:
            imgsz = [int(imgsz)] if imgsz.isnumeric() else ast.literal_eval(imgsz)
        except (ValueError, SyntaxError):
            raise ValueError(
                f"'imgsz={imgsz}' is not a valid image size. Valid imgsz values are int i.e. 'imgsz=640' or list i.e. 'imgsz=[640,640]'"
            ) from None
    else:
        raise TypeError(
            f"'imgsz={imgsz}' is of invalid type {type(imgsz).__name__}. Valid imgsz types are int i.e. 'imgsz=640' or list i.e. 'imgsz=[640,640]'"
        )
    if len(imgsz) > max_dim:
        msg = "train and val imgsz must be an integer"
        if max_dim != 1:
            raise ValueError(f"imgsz={imgsz} is not a valid image size. {msg}")
        LOGGER.warning(f"updating to 'imgsz={max(imgsz)}'. {msg}")
        imgsz = [max(imgsz)]
    sz = [max(math.ceil(x / stride) * stride, floor, stride) for x in imgsz]
    if sz != imgsz:
        LOGGER.warning(f"imgsz={imgsz} must be multiple of max stride {stride}, updating to {sz}")
    sz = [sz[0], sz[0]] if min_dim == 2 and len(sz) == 1 else sz[0] if min_dim == 1 and len(sz) == 1 else sz
    return sz


@functools.lru_cache
def check_version(
    current: str = "0.0.0",
    required: str = "0.0.0",
    name: str = "version",
    hard: bool = False,
    verbose: bool = False,
    msg: str = "",
) -> bool:
    if not current:
        LOGGER.warning(f"invalid check_version({current}, {required}) requested, please check values.")
        return True
    elif not current[0].isdigit():
        try:
            name = current
            current = metadata.version(current)
        except metadata.PackageNotFoundError as e:
            if re.fullmatch(
                "v\\d+(\\.\\d+)*([-_.]?(a|b|c|rc|alpha|beta|pre|preview)[-_.]?\\d*)?([-_.]?(post|rev|r)[-_.]?\\d*)?([-_.]?dev[-_.]?\\d*)?(\\+[\\w.-]+)?",
                current,
                re.IGNORECASE,
            ):
                pass
            elif hard:
                raise ModuleNotFoundError(f"{current} package is required but not installed") from e
            else:
                return False
    if not required:
        return True
    result = True
    c = parse_version(current)
    for r in required.strip(",").split(","):
        (op, version) = re.match("([^0-9]*)([\\d.]+)", r).groups()
        if not op:
            op = ">="
        v = parse_version(version)
        n = max(len(c), len(v))
        (cn, vn) = (c + (0,) * (n - len(c)), v + (0,) * (n - len(v)))
        if (
            op == "=="
            and cn != vn
            or (op == "!=" and cn == vn)
            or (op in {">=", "~="} and (not cn >= vn))
            or (op == "<=" and (not cn <= vn))
            or (op == ">" and (not cn > vn))
            or (op == "<" and (not cn < vn))
        ):
            result = False
    if not result:
        warning = f"{name}{required} is required, but {name}=={current} is currently installed {msg}"
        if hard:
            raise ModuleNotFoundError(warning)
        if verbose:
            LOGGER.warning(warning)
    return result


def print_args(args=None, show_file=True, show_func=False):
    frame = inspect.currentframe().f_back
    if args is None:
        (names, _, _, values) = inspect.getargvalues(frame)
        args = {k: values[k] for k in names}
    prefix = Path(frame.f_code.co_filename).stem + ": " if show_file else ""
    if show_func:
        prefix += frame.f_code.co_name + ": "
    LOGGER.info(prefix + ", ".join((f"{k}={v}" for (k, v) in args.items())))


def check_amp(model):
    """Compare AMP layers on a training copy of the current pose model."""
    from ultralytics.nn.modules import Attention
    from ultralytics.utils.torch_utils import autocast

    device = next(model.parameters()).device
    if device.type != "cuda":
        return False
    if re.search(
        "(1660|1650|1630|t400|t550|t600|t1000|t1200|t2000|k40m)", torch.cuda.get_device_name(device), re.IGNORECASE
    ):
        LOGGER.warning("AMP disabled for this GPU")
        return False
    close = []

    def compare(layer, inputs, output):
        with autocast(True):
            actual = layer.forward(inputs[0])
        close.append(bool((output - actual.float()).norm() <= 0.05 * output.norm()))

    probe = deepcopy(model).float().train()
    for layer in probe.modules():
        if isinstance(layer, (torch.nn.Conv2d, Attention)):
            layer.register_forward_hook(compare)
    LOGGER.info("AMP: checking current model")
    with torch.no_grad():
        probe(torch.rand(8, 3, 256, 256, device=device))
    passed = bool(close) and all(close)
    LOGGER.info(f"AMP: {('passed' if passed else 'disabled after failed checks')}")
    return passed
