# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
"""Native YOLO26 pose network components."""
from .block import Attention, C2PSA, C3k2, C3k2Asymmetric, C3k2Coord, P_FDRR, C3k2Dropout, N_GCRGroupNorm, N_GCR, SPPF
from .conv import Concat, Conv, DWConv
from .head import Detect, Pose26, Pose_LSCD
