# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
from __future__ import annotations
import os
from pathlib import Path


def increment_path(path: str | Path, exist_ok: bool = False, sep: str = "-", mkdir: bool = False) -> Path:
    path = Path(path)
    if path.exists() and (not exist_ok):
        (path, suffix) = (path.with_suffix(""), path.suffix) if path.is_file() else (path, "")
        for n in range(2, 9999):
            p = f"{path}{sep}{n}{suffix}"
            if not os.path.exists(p):
                break
        path = Path(p)
    if mkdir:
        path.mkdir(parents=True, exist_ok=True)
    return path
