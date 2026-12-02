# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
"""Native YOLO26 pose model construction and local checkpoint loading."""
from __future__ import annotations
import ast
from copy import deepcopy
from pathlib import Path
import torch
from torch import nn
from ultralytics.nn.modules import (
    C2PSA,
    C3k2,
    C3k2Asymmetric,
    C3k2Coord,
    P_FDRR,
    C3k2Dropout,
    N_GCRGroupNorm,
    N_GCR,
    SPPF,
    Concat,
    Conv,
    Detect,
    DWConv,
    Pose26,
    Pose_LSCD,
)
from ultralytics.utils import DEFAULT_CFG_DICT, LOGGER, YAML
from ultralytics.utils.loss import E2ELoss, PoseLoss26
from ultralytics.utils.ops import make_divisible
from ultralytics.utils.patches import torch_load
from ultralytics.utils.torch_utils import fuse_conv_and_bn, initialize_weights, intersect_dicts, model_info


class BaseModel(nn.Module):
    """Forward, loss and checkpoint operations shared by the pose model."""

    def forward(self, x, *args, **kwargs):
        return self.loss(x, *args, **kwargs) if isinstance(x, dict) else self.predict(x, *args, **kwargs)

    def predict(self, x, augment=False, **kwargs):
        outputs = []
        for layer in self.model:
            if layer.f != -1:
                x = outputs[layer.f] if isinstance(layer.f, int) else [x if j == -1 else outputs[j] for j in layer.f]
            x = layer(x)

            outputs.append(x if layer.i in self.save else None)
        return x

    def loss(self, batch, preds=None):
        if getattr(self, "criterion", None) is None:
            self.criterion = self.init_criterion()
        if preds is None:
            preds = self.forward(batch["img"])
        return self.criterion(preds, batch)

    def fuse(self, verbose=True, imgsz=640):
        if not self.is_fused():
            for layer in self.model.modules():
                if isinstance(layer, (Conv, DWConv)) and hasattr(layer, "bn"):
                    layer.conv = fuse_conv_and_bn(layer.conv, layer.bn)
                    delattr(layer, "bn")
                    layer.forward = layer.forward_fuse
                if isinstance(layer, Detect):
                    layer.fuse()
            self.info(verbose=verbose, imgsz=imgsz)
        return self

    def is_fused(self):
        return not any(
            (
                isinstance(layer, Conv)
                and hasattr(layer, "bn")
                or (
                    isinstance(layer, Detect)
                    and layer.cv2 is not None
                    and (getattr(layer, "one2one_cv2", None) is not None)
                )
                for layer in self.modules()
            )
        )

    def info(self, detailed=False, verbose=True, imgsz=640):
        return model_info(self, detailed=detailed, verbose=verbose, imgsz=imgsz)

    def _apply(self, fn):
        super()._apply(fn)
        head = self.model[-1]
        head.stride = fn(head.stride)
        head.anchors = fn(head.anchors)
        head.strides = fn(head.strides)
        return self

    def load(self, weights, verbose=True):
        source = weights.get("ema") or weights["model"] if isinstance(weights, dict) else weights
        state = intersect_dicts(source.float().state_dict(), self.state_dict())
        self.load_state_dict(state, strict=False)
        if verbose:
            LOGGER.info(f"Transferred {len(state)}/{len(self.state_dict())} checkpoint tensors")


class DetectionModel(BaseModel):
    """Build the native multiscale network and initialize its output strides."""

    def __init__(self, cfg, ch=3, nc=None, verbose=True):
        super().__init__()
        self.yaml = deepcopy(cfg) if isinstance(cfg, dict) else yaml_model_load(cfg)
        self.yaml["channels"] = ch
        if nc is not None:
            self.yaml["nc"] = nc
        (self.model, self.save) = parse_model(deepcopy(self.yaml), ch=ch, verbose=verbose)
        self.names = {i: str(i) for i in range(self.yaml["nc"])}
        self.inplace = self.yaml.get("inplace", True)
        head = self.model[-1]
        head.inplace = self.inplace
        size = 256
        self.model.eval()
        head.training = True
        outputs = self.forward(torch.zeros(1, ch, size, size))
        head.stride = torch.tensor([size / x.shape[-2] for x in outputs["one2many"]["feats"]])
        self.stride = head.stride
        self.model.train()
        head.bias_init()
        initialize_weights(self)
        if verbose:
            self.info()

    @property
    def end2end(self):
        return self.model[-1].end2end

    @end2end.setter
    def end2end(self, value):
        self.model[-1].end2end = value

    def set_head_attr(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self.model[-1], key, value)


class PoseModel(DetectionModel):
    """YOLO26 pose model with native OKS assignment and RLE loss."""

    def __init__(self, cfg, ch=3, nc=None, data_kpt_shape=(None, None), verbose=True):
        cfg = deepcopy(cfg) if isinstance(cfg, dict) else yaml_model_load(cfg)
        if any(data_kpt_shape):
            cfg["kpt_shape"] = list(data_kpt_shape)
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
        self.kpt_shape = cfg["kpt_shape"]

    def init_criterion(self):
        return E2ELoss(self, PoseLoss26)


def torch_safe_load(weight):
    """Load an existing local Ultralytics PyTorch checkpoint."""
    path = Path(weight).expanduser().resolve()
    if path.suffix.lower() != ".pt" or not path.is_file():
        raise FileNotFoundError(f"Expected an existing local .pt checkpoint: {path}")
    checkpoint = torch_load(path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Expected a checkpoint dictionary: {path}")
    return (checkpoint, str(path))


def load_checkpoint(weight, device=None, inplace=True, fuse=False):
    (checkpoint, path) = torch_safe_load(weight)
    model = checkpoint.get("ema") or checkpoint.get("model")
    if not isinstance(model, PoseModel):
        raise TypeError("The checkpoint must contain a native YOLO26 pose model.")
    model = model.float()
    model.args = {**DEFAULT_CFG_DICT, **checkpoint.get("train_args", {})}
    model.pt_path = path
    model.task = "pose"
    model = (model.fuse() if fuse else model).eval().to(device)
    for layer in model.modules():
        if hasattr(layer, "inplace"):
            layer.inplace = inplace
    return (model, checkpoint)


def parse_model(config, ch, verbose=True):
    """Parse only the layers used by the native YOLO26n pose architecture."""
    if config.get("reg_max", 1) != 1 or not config.get("end2end", True):
        raise ValueError("This project supports the native reg_max=1, end2end YOLO26 pose model.")
    (nc, kpt_shape) = (config["nc"], config["kpt_shape"])
    if config.get("scale", "n") != "n":
        raise ValueError("This project supports the nano (n) pose architecture.")
    (depth, width, max_channels) = config["scales"]["n"]
    registry = {
        "Conv": Conv,
        "C3k2": C3k2,
        "C3k2Asymmetric": C3k2Asymmetric,
        "C3k2Coord": C3k2Coord,
        "P_FDRR": P_FDRR,
        "C3k2Dropout": C3k2Dropout,
        "N_GCRGroupNorm": N_GCRGroupNorm,
        "N_GCR": N_GCR,
        "SPPF": SPPF,
        "C2PSA": C2PSA,
        "Concat": Concat,
        "Pose26": Pose26,
        "Pose_LSCD": Pose_LSCD,
        "nn.Upsample": nn.Upsample,
    }
    repeat_modules = {
        C2PSA, C3k2, C3k2Asymmetric, C3k2Coord, P_FDRR, C3k2Dropout, N_GCRGroupNorm, N_GCR
    }
    channel_modules = repeat_modules | {Conv, SPPF}
    (channels, layers, save) = ([ch], [], [])
    for index, (source, repeats, name, args) in enumerate(config["backbone"] + config["head"]):
        if name not in registry:
            raise ValueError(f"Unsupported layer in the pose model: {name}")
        module = registry[name]
        for j, argument in enumerate(args):
            if isinstance(argument, str):
                if argument == "nc":
                    args[j] = nc
                elif argument == "kpt_shape":
                    args[j] = kpt_shape
                else:
                    try:
                        args[j] = ast.literal_eval(argument)
                    except (ValueError, SyntaxError):
                        pass
        repeats = max(round(repeats * depth), 1) if repeats > 1 else repeats
        if module in channel_modules:
            c2 = make_divisible(min(args[0], max_channels) * width, 8)
            args = [channels[source], c2, *args[1:]]
            if module in repeat_modules:
                args.insert(2, repeats)
                repeats = 1
        elif module is Concat:
            c2 = sum((channels[i] for i in source))
        elif module in {Pose26, Pose_LSCD}:
            args.extend([1, True, [channels[i] for i in source]])
            c2 = channels[-1]
        else:
            c2 = channels[source]
        layer = nn.Sequential(*(module(*args) for _ in range(repeats))) if repeats > 1 else module(*args)
        layer.np = sum((parameter.numel() for parameter in layer.parameters()))
        (layer.i, layer.f, layer.type) = (index, source, f"{module.__module__}.{module.__name__}")
        if verbose:
            LOGGER.info(f"{index:>3}{str(source):>16}{layer.np:>10}  {layer.type}")
        save.extend((i % index for i in ([source] if isinstance(source, int) else source) if i != -1))
        layers.append(layer)
        if index == 0:
            channels = []
        channels.append(c2)
    return (nn.Sequential(*layers), sorted(save))


def yaml_model_load(path):
    path = Path(path)
    config = YAML.load(path)
    config.setdefault("scale", "n")
    config["yaml_file"] = str(path)
    return config
