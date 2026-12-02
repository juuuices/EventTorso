# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
import cv2
import numpy as np
import torch


def imread(filename, flags=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(filename, dtype=np.uint8), flags)


def torch_load(file, *args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return torch.load(file, *args, **kwargs)
