# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
from __future__ import annotations
import math
import torch
import torch.nn.functional as F
from torch import nn
from .conv import Conv, GhostConv, DWConv


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast (SPPF) layer for YOLOv5 by Glenn Jocher."""

    def __init__(self, c1: int, c2: int, k: int = 5, n: int = 3, shortcut: bool = False):
        """Initialize the SPPF layer with given input/output channels and kernel size."""
        super().__init__()
        c_ = c1 // 2
        self.cv1 = Conv(c1, c_, 1, 1, act=False)
        self.cv2 = Conv(c_ * (n + 1), c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.n = n
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply sequential pooling operations to input and return concatenated feature maps."""
        y = [self.cv1(x)]
        y.extend((self.m(y[-1]) for _ in range(getattr(self, "n", 3))))
        y = self.cv2(torch.cat(y, 1))
        return y + x if getattr(self, "add", False) else y


class C2f(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, g: int = 1, e: float = 0.5):
        """Initialize a CSP bottleneck with 2 convolutions."""
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList((Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend((m(y[-1]) for m in self.m))
        return self.cv2(torch.cat(y, 1))


class C3(nn.Module):
    """CSP Bottleneck with 3 convolutions."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5):
        """Initialize the CSP Bottleneck with 3 convolutions."""
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, k=((1, 1), (3, 3)), e=1.0) for _ in range(n)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the CSP bottleneck with 3 convolutions."""
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class Bottleneck(nn.Module):
    """Standard bottleneck."""

    def __init__(
        self, c1: int, c2: int, shortcut: bool = True, g: int = 1, k: tuple = (3, 3),
        e: float = 0.5, dilation: int = 1,
    ):
        """Initialize a standard bottleneck module."""
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g, d=dilation)
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply bottleneck with optional shortcut connection."""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class C3k2(C2f):
    """C2f variant whose inner blocks are Bottleneck, C3k, or Bottleneck + PSABlock attention modules."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
        dilation: int = 1,
    ):
        """Initialize C3k2 with optional dilation in the last spatial convolution of each block."""
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            (
                nn.Sequential(
                    Bottleneck(self.c, self.c, shortcut, g, dilation=dilation),
                    PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1)),
                )
                if attn
                else C3k(self.c, self.c, 2, shortcut, g, dilation=dilation)
                if c3k
                else Bottleneck(self.c, self.c, shortcut, g, dilation=dilation)
                for _ in range(n)
            )
        )


class N_GCRGroupNorm(C3k2):
    """Use GroupNorm at the end of the transformed bottleneck branch."""

    def __init__(self, c1: int, c2: int, n: int = 1, e: float = 0.5, g: int = 1, shortcut: bool = True):
        super().__init__(c1, c2, n, e=e, g=g, shortcut=shortcut)
        conv = self.m[-1].cv2
        self.m[-1].cv2 = nn.Sequential(conv.conv, nn.GroupNorm(8, self.c, eps=1e-3), conv.act)


class TokenAwareRefinement(nn.Module):
    """Pool reliable spatial context and use it to refine a dense feature map."""

    def __init__(self, channels: int):
        super().__init__()
        width = max(8, channels // 4)
        self.query = nn.Linear(channels, width, bias=False)
        self.key = nn.Linear(channels, width, bias=False)
        self.norm = nn.LayerNorm(channels, elementwise_affine=False)
        self.output = nn.Linear(channels, channels, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # Use at most an 8x8 grid for the auxiliary context, with no token-to-token attention.
        height, width = features.shape[-2:]
        window = ((height + 7) // 16, (width + 7) // 16)
        pooled = F.avg_pool2d(features.float(), window, ceil_mode=True, count_include_pad=False)
        tokens = pooled.flatten(2).transpose(1, 2)
        norms = tokens.norm(dim=-1)
        z = (norms - norms.mean(dim=1, keepdim=True)) / (norms.std(dim=1, unbiased=False, keepdim=True) + 1e-6)
        log_reliability = F.logsigmoid(-2.0 * z)

        descriptors = tokens.to(self.key.weight.dtype)
        query = F.normalize(self.query(descriptors.mean(dim=1, keepdim=True)).float(), dim=-1, eps=1e-6)
        keys = F.normalize(self.key(descriptors).float(), dim=-1, eps=1e-6)
        similarities = (query * keys).sum(dim=-1)
        attention = (similarities / 0.8 + log_reliability).softmax(dim=1)
        weights = attention * log_reliability.exp()
        context = (tokens * weights.unsqueeze(-1)).sum(dim=1)
        gain = 0.5 * self.output(self.norm(context).to(self.output.weight.dtype)).tanh()
        return features + features * gain.to(features.dtype)[..., None, None]


class N_GCR(N_GCRGroupNorm):
    """Refine only the normalized residual transform of the C3k2 bottleneck."""

    def __init__(self, c1: int, c2: int, n: int = 1, e: float = 0.5, g: int = 1, shortcut: bool = True):
        super().__init__(c1, c2, n, e, g, shortcut)
        with torch.random.fork_rng(devices=[]):
            self.m[-1].cv2.add_module("tar", TokenAwareRefinement(self.c))


class C3k2Coord(C3k2):
    """C3k2 with identity-initialized coordinate attention on the fused features."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
    ):
        super().__init__(c1, c2, n, c3k, e, attn, g, shortcut)
        hidden = max(8, c2 // 16)
        # Keep later layers on the baseline's random initialization sequence.
        with torch.random.fork_rng(devices=[]):
            self.coord_reduce = Conv(c2, hidden, 1)
            self.coord_height = nn.Conv2d(hidden, c2, 1, bias=False)
            self.coord_width = nn.Conv2d(hidden, c2, 1, bias=False)
        nn.init.zeros_(self.coord_height.weight)
        nn.init.zeros_(self.coord_width.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = super().forward(x)
        height, width = features.shape[-2:]
        rows = features.mean(dim=3, keepdim=True)
        columns = features.mean(dim=2, keepdim=True).transpose(2, 3)
        context = self.coord_reduce(torch.cat((rows, columns), dim=2))
        rows, columns = context.split((height, width), dim=2)
        row_gate = 0.5 + self.coord_height(rows).sigmoid()
        column_gate = 0.5 + self.coord_width(columns.transpose(2, 3)).sigmoid()
        return features * row_gate * column_gate


class P_FDRR(C3k2):
    """Add a local depthwise residual to the fused C3k2 features."""

    def __init__(self, c1: int, c2: int, *args, **kwargs):
        super().__init__(c1, c2, *args, **kwargs)
        with torch.random.fork_rng(devices=[]):
            self.spatial = nn.Conv2d(c2, c2, 3, padding=1, groups=c2, bias=False)
        nn.init.zeros_(self.spatial.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = super().forward(x)
        return features + self.spatial(features)


class C3k2Dropout(C3k2):
    """Apply SpatialDropout to the final transformed branch before concatenation."""

    def __init__(self, c1: int, c2: int, *args, **kwargs):
        super().__init__(c1, c2, *args, **kwargs)
        self.m[-1] = nn.Sequential(self.m[-1], nn.Dropout2d(p=0.10))


class AsymmetricConv3x3(nn.Module):
    """Train the center row and column as additional parameters of a 3x3 kernel."""

    def __init__(self, layer: Conv):
        super().__init__()
        self.conv, self.bn, self.act = layer.conv, layer.bn, layer.act
        channels = self.conv.weight.shape[:2]
        self.row = nn.Parameter(self.conv.weight.new_zeros((*channels, 1, 3)))
        self.column = nn.Parameter(self.conv.weight.new_zeros((*channels, 3, 1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.conv.weight + F.pad(self.row, (0, 0, 1, 1)) + F.pad(self.column, (1, 1, 0, 0))
        x = F.conv2d(
            x, weight, self.conv.bias, self.conv.stride, self.conv.padding, self.conv.dilation, self.conv.groups
        )
        return self.act(self.bn(x))


class C3k2Asymmetric(C3k2):
    """Reparameterize the last 3x3 convolution of the transformed bottleneck."""

    def __init__(self, c1: int, c2: int, n: int = 1, e: float = 0.5, g: int = 1, shortcut: bool = True):
        super().__init__(c1, c2, n, e=e, g=g, shortcut=shortcut)
        self.m[-1].cv2 = AsymmetricConv3x3(self.m[-1].cv2)


class C3k(C3):
    """C3k is a CSP bottleneck module with customizable kernel sizes for feature extraction in neural networks."""

    def __init__(
        self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1,
        e: float = 0.5, k: int = 3, dilation: int = 1,
    ):
        """Initialize C3k module."""
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        self.m = nn.Sequential(
            *(Bottleneck(c_, c_, shortcut, g, k=(k, k), e=1.0, dilation=dilation if i == n - 1 else 1) for i in range(n))
        )


class Attention(nn.Module):
    """Attention module that performs self-attention on the input tensor."""

    format = None

    def __init__(self, dim: int, num_heads: int = 8, attn_ratio: float = 0.5):
        """Initialize multi-head attention module."""
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.key_dim = int(self.head_dim * attn_ratio)
        self.scale = self.key_dim ** (-0.5)
        nh_kd = self.key_dim * num_heads
        h = dim + nh_kd * 2
        self.qkv = Conv(dim, h, 1, act=False)
        self.proj = Conv(dim, dim, 1, act=False)
        self.pe = Conv(dim, dim, 3, 1, g=dim, act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the Attention module."""
        (B, C, H, W) = x.shape
        N = H * W
        qkv = self.qkv(x)
        (q, k, v) = qkv.view(B, self.num_heads, self.key_dim * 2 + self.head_dim, N).split(
            [self.key_dim, self.key_dim, self.head_dim], dim=2
        )
        if self.format == "coreml" and hasattr(F, "scaled_dot_product_attention"):
            x = F.scaled_dot_product_attention(q.transpose(-2, -1), k.transpose(-2, -1), v.transpose(-2, -1))
            x = x.transpose(-2, -1).reshape(B, C, H, W) + self.pe(v.reshape(B, C, H, W))
        else:
            attn = ((q * self.scale).transpose(-2, -1) @ k).softmax(dim=-1)
            x = (v @ attn.transpose(-2, -1)).view(B, C, H, W) + self.pe(v.reshape(B, C, H, W))
        x = self.proj(x)
        return x


class PSABlock(nn.Module):
    """PSABlock class implementing a Position-Sensitive Attention block for neural networks."""

    def __init__(self, c: int, attn_ratio: float = 0.5, num_heads: int = 4, shortcut: bool = True) -> None:
        """Initialize the PSABlock."""
        super().__init__()
        self.attn = Attention(c, attn_ratio=attn_ratio, num_heads=num_heads)
        self.ffn = nn.Sequential(Conv(c, c * 2, 1), Conv(c * 2, c, 1, act=False))
        self.add = shortcut

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Execute a forward pass through PSABlock."""
        x = x + self.attn(x) if self.add else self.attn(x)
        x = x + self.ffn(x) if self.add else self.ffn(x)
        return x


class C2PSA(nn.Module):
    """C2PSA module with attention mechanism for enhanced feature extraction and processing."""

    def __init__(self, c1: int, c2: int, n: int = 1, e: float = 0.5):
        """Initialize C2PSA module."""
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)
        self.m = nn.Sequential(*(PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1)) for _ in range(n)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process the input tensor through a series of PSA blocks."""
        (a, b) = self.cv1(x).split((self.c, self.c), dim=1)
        b = self.m(b)
        return self.cv2(torch.cat((a, b), 1))


class RealNVP(nn.Module):
    """RealNVP: a flow-based generative model."""

    @staticmethod
    def nets():
        """Get the scale model in a single invertible mapping."""
        return nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2), nn.Tanh())

    @staticmethod
    def nett():
        """Get the translation model in a single invertible mapping."""
        return nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2))

    def __init__(self):
        """Initialize RealNVP with 6 alternating-mask coupling layers."""
        super().__init__()
        self.register_buffer("loc", torch.zeros(2))
        self.register_buffer("cov", torch.eye(2))
        self.register_buffer("mask", torch.tensor([[0, 1], [1, 0]] * 3, dtype=torch.float32))
        self.s = torch.nn.ModuleList([self.nets() for _ in range(len(self.mask))])
        self.t = torch.nn.ModuleList([self.nett() for _ in range(len(self.mask))])
        self.init_weights()

    def init_weights(self):
        """Initialize model weights."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.01)

    def backward_p(self, x):
        """Map data-space samples to the latent space and compute the log-determinant of the Jacobian."""
        (log_det_jacob, z) = (x.new_zeros(x.shape[0]), x)
        for i in reversed(range(len(self.t))):
            z_ = self.mask[i] * z
            s = self.s[i](z_) * (1 - self.mask[i])
            t = self.t[i](z_) * (1 - self.mask[i])
            z = (1 - self.mask[i]) * (z - t) * torch.exp(-s) + z_
            log_det_jacob -= s.sum(dim=1)
        return (z, log_det_jacob)

    def log_prob(self, x):
        """Calculate the log probability of given samples in data space."""
        if x.dtype == torch.float32 and self.s[0][0].weight.dtype != torch.float32:
            self.float()
        (z, log_det) = self.backward_p(x)
        return -0.5 * (z.float() ** 2).sum(-1) - math.log(2 * math.pi) + log_det


class C3Ghost(C3):
    """C3 module with GhostBottleneck()."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)  # hidden channels
        self.m = nn.Sequential(*(GhostBottleneck(c_, c_) for _ in range(n)))


class GhostBottleneck(nn.Module):
    def __init__(self, c1, c2, k=3, s=1):
        """Initializes GhostBottleneck module with arguments ch_in, ch_out, kernel, stride."""
        super().__init__()
        c_ = c2 // 2
        self.conv = nn.Sequential(
            GhostConv(c1, c_, 1, 1),  # pw
            DWConv(c_, c_, k, s, act=False) if s == 2 else nn.Identity(),  # dw
            GhostConv(c_, c2, 1, 1, act=False),  # pw-linear
        )
        self.shortcut = (
            nn.Sequential(DWConv(c1, c1, k, s, act=False), Conv(c1, c2, 1, 1, act=False)) if s == 2 else nn.Identity()
        )

    def forward(self, x):
        """Applies skip connection and concatenation to input tensor."""
        return self.conv(x) + self.shortcut(x)