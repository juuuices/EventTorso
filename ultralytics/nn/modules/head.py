# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
from __future__ import annotations
import copy
import math
import torch
from torch import nn
from ultralytics.utils import LOGGER
from ultralytics.utils.tal import dist2bbox, make_anchors
from .block import RealNVP
from .conv import Conv, DWConv


class Detect(nn.Module):
    """YOLO Detect head for object detection models."""

    dynamic = False
    max_det = 300
    agnostic_nms = False
    shape = None
    anchors = torch.empty(0)
    strides = torch.empty(0)
    legacy = False
    xyxy = False

    def _gather(self, x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        """Select index (batch, k) rows of x (batch, n, channels) along dim 1."""
        return x.gather(1, index if x.ndim == 2 else index[..., None].expand(-1, -1, x.shape[-1]))

    def __init__(self, nc: int = 80, reg_max: int = 1, end2end: bool = False, ch: list[int] | tuple[int, ...] = ()):
        """Initialize the YOLO detection layer with specified number of classes and channels."""
        super().__init__()
        self.nc = nc
        self.nl = len(ch)
        self.reg_max = reg_max
        self.no = nc + self.reg_max * 4
        self.stride = torch.zeros(self.nl)
        self.cv2, self.cv3 = self._build_box_class_heads(ch)
        self.dfl = nn.Identity()
        if end2end:
            self.one2one_cv2 = copy.deepcopy(self.cv2)
            self.one2one_cv3 = copy.deepcopy(self.cv3)

    def _build_box_class_heads(self, ch):
        (c2, c3) = (max((16, ch[0] // 4, self.reg_max * 4)), max(ch[0], min(self.nc, 100)))
        box_head = nn.ModuleList(
            (nn.Sequential(Conv(x, c2, 3), Conv(c2, c2, 3), nn.Conv2d(c2, 4 * self.reg_max, 1)) for x in ch)
        )
        cls_head = nn.ModuleList(
            (
                nn.Sequential(
                    nn.Sequential(DWConv(x, x, 3), Conv(x, c3, 1)),
                    nn.Sequential(DWConv(c3, c3, 3), Conv(c3, c3, 1)),
                    nn.Conv2d(c3, self.nc, 1),
                )
                for x in ch
            )
        )
        return box_head, cls_head

    @property
    def end2end(self):
        """Select one-to-one inference when requested or when fusion has removed the one-to-many head."""
        return getattr(self, "one2one_cv2", None) is not None and (getattr(self, "_end2end", False) or self.cv2 is None)

    @end2end.setter
    def end2end(self, value):
        """Select the inference head without changing dual-head training."""
        if value and getattr(self, "one2one_cv2", None) is None:
            LOGGER.warning("This model has no one-to-one head; using one-to-many outputs.")
        elif not value and self.cv2 is None:
            LOGGER.warning("The one-to-many head was removed by fusion; using the remaining one-to-one head.")
        self._end2end = value

    def forward_head(
        self, x: list[torch.Tensor], box_head: nn.Module | None = None, cls_head: nn.Module | None = None
    ) -> dict[str, torch.Tensor]:
        """Concatenate and return predicted bounding boxes and class probabilities."""
        if box_head is None or cls_head is None:
            return {}
        bs = x[0].shape[0]
        boxes = torch.cat([box_head[i](x[i]).view(bs, 4 * self.reg_max, -1) for i in range(self.nl)], dim=-1)
        scores = torch.cat([cls_head[i](x[i]).view(bs, self.nc, -1) for i in range(self.nl)], dim=-1)
        return {"boxes": boxes, "scores": scores, "feats": x}

    def forward(
        self, x: list[torch.Tensor]
    ) -> dict[str, torch.Tensor] | torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run the detection head on multi-level feature maps."""
        preds = self.forward_head(x, **self.one2many)
        if getattr(self, "one2one_cv2", None) is not None:
            x_detach = [xi.detach() for xi in x] if self.training else x
            one2one = self.forward_head(x_detach, **self.one2one)
            preds = {"one2many": preds, "one2one": one2one}
        if self.training:
            return preds
        y = self._inference(preds["one2one" if self.end2end else "one2many"] if "one2one" in preds else preds)
        if self.end2end:
            y = self.postprocess(y.permute(0, 2, 1))
        return (y, preds)

    def _inference(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        """Decode predicted bounding boxes and class probabilities based on multiple-level feature maps."""
        dbox = self._get_decode_boxes(x)
        return torch.cat((dbox, x["scores"].sigmoid()), 1)

    def _get_decode_boxes(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        """Get decoded boxes based on anchors and strides."""
        shape = x["feats"][0].shape
        if self.dynamic or self.shape != shape:
            (self.anchors, self.strides) = (a.transpose(0, 1) for a in make_anchors(x["feats"], self.stride, 0.5))
            self.shape = shape
        dbox = self.decode_bboxes(self.dfl(x["boxes"]), self.anchors.unsqueeze(0)) * self.strides
        return dbox

    def bias_init(self):
        """Initialize Detect() biases, WARNING: requires stride availability."""
        for i, (a, b) in enumerate(zip(self.one2many["box_head"], self.one2many["cls_head"])):
            a[-1].bias.data[:] = 2.0
            b[-1].bias.data[: self.nc] = math.log(5 / self.nc / (640 / self.stride[i]) ** 2)
        if getattr(self, "one2one_cv2", None) is not None:
            for i, (a, b) in enumerate(zip(self.one2one["box_head"], self.one2one["cls_head"])):
                a[-1].bias.data[:] = 2.0
                b[-1].bias.data[: self.nc] = math.log(5 / self.nc / (640 / self.stride[i]) ** 2)

    def decode_bboxes(self, bboxes: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
        """Decode native pose-head bounding boxes."""
        return dist2bbox(bboxes, anchors, xywh=not self.end2end and (not self.xyxy), dim=1)

    def postprocess(self, preds: torch.Tensor) -> torch.Tensor:
        """Post-processes YOLO model predictions."""
        (boxes, scores, *extra) = preds.split([s for s in (4, self.nc, preds.shape[-1] - 4 - self.nc) if s], dim=-1)
        (scores, conf, idx) = self.get_topk_index(scores, self.max_det)
        return torch.cat([self._gather(boxes, idx), scores, conf, *(self._gather(e, idx) for e in extra)], dim=-1)

    def get_topk_index(self, scores, max_det):
        (anchors, nc) = scores.shape[1:]
        k = min(max_det, anchors)
        if self.agnostic_nms:
            (scores, labels) = scores.max(dim=-1)
            (scores, index) = scores.topk(k, dim=1)
            return (scores[..., None], self._gather(labels[..., None].float(), index), index)
        ori_index = scores.max(dim=-1)[0].topk(k, dim=1)[1]
        scores = self._gather(scores, ori_index)
        (scores, index) = scores.flatten(1).topk(k, dim=1)
        return (scores[..., None], (index % nc)[..., None].float(), self._gather(ori_index, index // nc))

    def fuse(self) -> None:
        """Remove the unused detection branch for inference."""
        end2end = self.end2end
        for name in tuple(self._modules):
            if name.startswith("one2one_"):
                setattr(self, name[8:] if end2end else name, None)


class Pose(Detect):
    """YOLO Pose head for keypoints models."""

    def __init__(
        self,
        nc: int = 80,
        kpt_shape: tuple = (17, 3),
        reg_max: int = 1,
        end2end: bool = False,
        ch: list[int] | tuple[int, ...] = (),
    ):
        """Initialize YOLO network with default parameters and Convolutional Layers."""
        super().__init__(nc, reg_max, end2end, ch)
        self.kpt_shape = kpt_shape
        self.nk = kpt_shape[0] * kpt_shape[1]
        c4 = max(ch[0] // 4, self.nk)
        self.cv4 = nn.ModuleList(
            (nn.Sequential(Conv(x, c4, 3), Conv(c4, c4, 3), nn.Conv2d(c4, self.nk, 1)) for x in ch)
        )
        if end2end:
            self.one2one_cv4 = copy.deepcopy(self.cv4)

    def _inference(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        """Decode predicted bounding boxes and class probabilities, concatenated with keypoints."""
        preds = super()._inference(x)
        return torch.cat([preds, self.kpts_decode(x["kpts"])], dim=1)


class Pose26(Pose):
    """YOLO26 Pose head for keypoints models."""

    pose_input_kernel = 3

    def __init__(
        self,
        nc: int = 80,
        kpt_shape: tuple = (17, 3),
        reg_max: int = 1,
        end2end: bool = False,
        ch: list[int] | tuple[int, ...] = (),
    ):
        """Initialize YOLO network with default parameters and Convolutional Layers."""
        super().__init__(nc, kpt_shape, reg_max, end2end, ch)
        self.flow_model = RealNVP()
        c4 = self._pose_channels(ch)
        self.cv4 = nn.ModuleList(
            nn.Sequential(Conv(x, c4, self.pose_input_kernel), Conv(c4, c4, 3)) for x in ch
        )
        self.cv4_kpts = nn.ModuleList((nn.Conv2d(c4, self.nk, 1) for _ in ch))
        self.nk_sigma = kpt_shape[0] * 2
        self.cv4_sigma = nn.ModuleList((nn.Conv2d(c4, self.nk_sigma, 1) for _ in ch))
        if end2end:
            self.one2one_cv4 = copy.deepcopy(self.cv4)
            self.one2one_cv4_kpts = copy.deepcopy(self.cv4_kpts)
            self.one2one_cv4_sigma = copy.deepcopy(self.cv4_sigma)

    def _pose_channels(self, ch):
        return max(ch[0] // 4, self.kpt_shape[0] * (self.kpt_shape[1] + 2))

    @property
    def one2many(self):
        """Return the one-to-many head components, here for backward compatibility."""
        return {
            "box_head": self.cv2,
            "cls_head": self.cv3,
            "pose_head": self.cv4,
            "kpts_head": self.cv4_kpts,
            "kpts_sigma_head": self.cv4_sigma,
        }

    @property
    def one2one(self):
        """Return the one-to-one head components."""
        return {
            "box_head": self.one2one_cv2,
            "cls_head": self.one2one_cv3,
            "pose_head": self.one2one_cv4,
            "kpts_head": self.one2one_cv4_kpts,
            "kpts_sigma_head": self.one2one_cv4_sigma,
        }

    def forward_head(
        self,
        x: list[torch.Tensor],
        box_head: torch.nn.Module,
        cls_head: torch.nn.Module,
        pose_head: torch.nn.Module,
        kpts_head: torch.nn.Module,
        kpts_sigma_head: torch.nn.Module,
    ) -> dict[str, torch.Tensor]:
        """Concatenate and return predicted bounding boxes, class probabilities, and keypoints."""
        preds = Detect.forward_head(self, x, box_head, cls_head)
        return self._add_keypoint_predictions(preds, x, pose_head, kpts_head, kpts_sigma_head)

    def _add_keypoint_predictions(self, preds, x, pose_head, kpts_head, kpts_sigma_head):
        if pose_head is not None:
            bs = x[0].shape[0]
            features = [pose_head[i](x[i]) for i in range(self.nl)]
            preds["kpts"] = torch.cat([kpts_head[i](features[i]).view(bs, self.nk, -1) for i in range(self.nl)], 2)
            if self.training:
                preds["kpts_sigma"] = torch.cat(
                    [kpts_sigma_head[i](features[i]).view(bs, self.nk_sigma, -1) for i in range(self.nl)], 2
                )
        return preds

    def fuse(self) -> None:
        """Remove the unused detection branch and training-only layers for inference."""
        super().fuse()
        self.flow_model = None
        setattr(self, "one2one_cv4_sigma" if self.end2end else "cv4_sigma", None)

    def kpts_decode(self, kpts):
        ndim = self.kpt_shape[1]
        y = kpts.clone()
        if ndim == 3:
            y[:, 2::ndim] = y[:, 2::ndim].sigmoid()
        y[:, 0::ndim] = (y[:, 0::ndim] + self.anchors[0]) * self.strides
        y[:, 1::ndim] = (y[:, 1::ndim] + self.anchors[1]) * self.strides
        return y


class Scale(nn.Module):
    """Learnable bounding-box multiplier for one feature level."""

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))

    def forward(self, x):
        return x * self.scale


class ConvGN(nn.Module):
    """The LSCD convolution with 16-group normalization and SiLU."""

    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size // 2, bias=False)
        self.gn = nn.GroupNorm(16, out_channels)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.gn(self.conv(x)))


class Pose_LSCD(Pose26):
    """Share the box and class convolutions across levels within each assignment branch."""

    pose_input_kernel = 1

    def __init__(self, nc=80, kpt_shape=(17, 3), hidc=256, reg_max=1, end2end=False, ch=()):
        self.hidc = hidc
        super().__init__(nc, kpt_shape, reg_max, end2end, ch)
        self.conv = nn.ModuleList(ConvGN(channels, hidc, 1) for channels in ch)
        self.share_conv = nn.Sequential(ConvGN(hidc, hidc, 3), ConvGN(hidc, hidc, 3))
        self.scale = nn.ModuleList(Scale() for _ in ch)
        if end2end:
            self.one2one_conv = copy.deepcopy(self.conv)
            self.one2one_share_conv = copy.deepcopy(self.share_conv)
            self.one2one_scale = copy.deepcopy(self.scale)

    def _build_box_class_heads(self, ch):
        return nn.Conv2d(self.hidc, 4 * self.reg_max, 1), nn.Conv2d(self.hidc, self.nc, 1)

    def _pose_channels(self, ch):
        return max(ch[0] // 4, self.nk)

    @property
    def one2many(self):
        return {**super().one2many, "projections": self.conv, "shared_conv": self.share_conv, "scales": self.scale}

    @property
    def one2one(self):
        return {
            **super().one2one,
            "projections": self.one2one_conv,
            "shared_conv": self.one2one_share_conv,
            "scales": self.one2one_scale,
        }

    def forward_head(self, x, box_head, cls_head, pose_head, kpts_head, kpts_sigma_head, projections, shared_conv, scales):
        if box_head is None:
            return {}
        features = [shared_conv(project(feature)) for project, feature in zip(projections, x)]
        preds = {
            "boxes": torch.cat([scale(box_head(feature)).flatten(2) for scale, feature in zip(scales, features)], dim=2),
            "scores": torch.cat([cls_head(feature).flatten(2) for feature in features], dim=2),
            "feats": x,
        }
        return self._add_keypoint_predictions(preds, x, pose_head, kpts_head, kpts_sigma_head)

    def bias_init(self):
        # One class projection serves all levels, so use the reference LSCD stride-16 prior.
        branches = [self.one2many]
        if getattr(self, "one2one_cv2", None) is not None:
            branches.append(self.one2one)
        with torch.no_grad():
            for branch in branches:
                branch["box_head"].bias.fill_(1.0)
                branch["cls_head"].bias.fill_(math.log(5 / self.nc / (640 / 16) ** 2))
