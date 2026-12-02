# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
from __future__ import annotations
import os
import random
import time
from pathlib import Path
from uuid import uuid4
import numpy as np
from PIL import Image, ImageOps
from ultralytics.nn.autobackend import check_class_names
from ultralytics.utils import LOGGER, YAML, is_dir_writeable
from ultralytics.utils.patches import imread

HELP_URL = "See https://docs.ultralytics.com/datasets for dataset formatting guidance."
IMG_FORMATS = {"avif", "bmp", "dng", "heic", "heif", "jp2", "jpeg", "jpg", "mpo", "png", "tif", "tiff", "webp"}
VID_FORMATS = {"asf", "avi", "gif", "m4v", "mkv", "mov", "mp4", "mpeg", "mpg", "ts", "wmv", "webm"}
FORMATS_HELP_MSG = f"Supported formats are:\nimages: {IMG_FORMATS}\nvideos: {VID_FORMATS}"


def img2label_paths(img_paths: list[str | Path], label_dir: str = "labels", suffix: str = ".txt") -> list[str]:
    (sa, sb) = (f"{os.sep}images{os.sep}", f"{os.sep}{label_dir}{os.sep}")
    return [sb.join(os.fspath(x).rsplit(sa, 1)).rsplit(".", 1)[0] + f"{suffix}" for x in img_paths]


def check_file_speeds(
    files: list[str | Path], threshold_ms: float = 10, threshold_mb: float = 50, max_files: int = 5, prefix: str = ""
):
    if not files:
        LOGGER.warning(f"{prefix}Image speed checks: No files to check")
        return
    files = random.sample(files, min(max_files, len(files)))
    ping_times = []
    file_sizes = []
    read_speeds = []
    for f in files:
        try:
            start = time.perf_counter()
            file_size = os.stat(f).st_size
            ping_times.append((time.perf_counter() - start) * 1000)
            file_sizes.append(file_size)
            start = time.perf_counter()
            with open(f, "rb") as file_obj:
                _ = file_obj.read()
            read_time = time.perf_counter() - start
            if read_time > 0:
                read_speeds.append(file_size / (1 << 20) / read_time)
        except Exception:
            pass
    if not ping_times:
        LOGGER.warning(f"{prefix}Image speed checks: failed to access files")
        return
    avg_ping = np.mean(ping_times)
    std_ping = np.std(ping_times, ddof=1) if len(ping_times) > 1 else 0
    size_msg = f", size: {np.mean(file_sizes) / (1 << 10):.1f} KB"
    ping_msg = f"ping: {avg_ping:.1f}±{std_ping:.1f} ms"
    if read_speeds:
        avg_speed = np.mean(read_speeds)
        std_speed = np.std(read_speeds, ddof=1) if len(read_speeds) > 1 else 0
        speed_msg = f", read: {avg_speed:.1f}±{std_speed:.1f} MB/s"
    else:
        avg_speed = float("inf")
        speed_msg = ""
    if avg_ping < threshold_ms and (avg_speed > threshold_mb or np.mean(file_sizes) < 1 << 14):
        LOGGER.info(f"{prefix}Fast image access ✅ ({ping_msg}{speed_msg}{size_msg})")
    else:
        LOGGER.warning(
            f"{prefix}Slow image access detected ({ping_msg}{speed_msg}{size_msg}). Use local storage instead of remote/mounted storage for better performance. See https://docs.ultralytics.com/guides/model-training-tips"
        )


def get_hash(paths: list[str]) -> str:
    h = __import__("hashlib").sha256()
    for p in paths:
        h.update(os.fsencode(p))
        h.update(b"\x00")
        try:
            stat = os.stat(p)
        except OSError:
            h.update(b"\x00")
            continue
        h.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode())
        h.update(b"\x00")
    return h.hexdigest()


def exif_size(img: Image.Image) -> tuple[int, int]:
    s = img.size
    try:
        exif = img.tag_v2 if img.format == "TIFF" else img.getexif()
        if exif.get(274) in {5, 6, 7, 8}:
            s = s[::-1] if img.format in {"JPEG", "MPO", "PNG", "AVIF"} else imread(img.filename).shape[1::-1]
    except Exception:
        pass
    return s


def check_image(im_file: str) -> tuple[str, tuple[int, int]]:
    msg = ""
    im = Image.open(im_file)
    im.verify()
    shape = exif_size(im)
    shape = (shape[1], shape[0])
    assert (shape[0] > 9) & (shape[1] > 9), f"image size {shape} <10 pixels"
    assert im.format.lower() in IMG_FORMATS | {"jpeg2000"}, f"Invalid image format {im.format}. {FORMATS_HELP_MSG}"
    if im.format.lower() in {"jpg", "jpeg"}:
        with open(im_file, "rb") as f:
            f.seek(-2, 2)
            corrupt = f.read() != b"\xff\xd9"
        if corrupt:
            _replace_image(im_file, lambda tmp: _exif_jpeg(im_file).save(tmp, "JPEG", subsampling=0, quality=100))
            msg = f"{im_file}: corrupt JPEG restored and saved"
    return (msg, shape)


def _exif_jpeg(im_file: str | Path) -> Image.Image:
    with Image.open(im_file) as im:
        return ImageOps.exif_transpose(im)


def _replace_image(im_file: str | Path, write) -> None:
    im_file = Path(im_file)
    tmp = im_file.with_name(f".{im_file.stem}.{uuid4().hex}{im_file.suffix}")
    try:
        write(str(tmp))
        os.replace(tmp, im_file)
    finally:
        tmp.unlink(missing_ok=True)


def verify_image_label(args: tuple) -> tuple | list:
    (im_file, lb_file, prefix, num_cls, nkpt, ndim, single_cls) = args
    (nm, nf, ne, nc, msg, keypoints) = (0, 0, 0, 0, "", None)
    try:
        (msg, shape) = check_image(im_file)
        msg = f"{prefix}{msg}" if msg else ""
        if os.path.isfile(lb_file):
            nf = 1
            with open(lb_file, encoding="utf-8") as f:
                lb = [x.split() for x in f.read().strip().splitlines() if x.strip()]
                lb = np.array(lb, dtype=np.float32)
            if nl := len(lb):
                assert lb.shape[1] == 5 + nkpt * ndim, f"labels require {5 + nkpt * ndim} columns each"
                points = lb[:, 5:].reshape(-1, ndim)[:, :2]
                assert points.max() <= 1.01, f"non-normalized or out of bounds coordinates {points[points > 1.01]}"
                lb_min = lb.min()
                assert lb_min >= 0 or (lb_min >= -0.01 and lb[:, 3:5].min() >= 0), f"negative label values {lb[lb < 0]}"
                assert (lb[:, 0] % 1 == 0).all(), f"non-integer class labels {lb[:, 0][lb[:, 0] % 1 != 0]}"
                max_cls = 0 if single_cls else lb[:, 0].max()
                assert (
                    max_cls < num_cls
                ), f"Label class {int(max_cls)} exceeds dataset class count {num_cls}. Possible class labels are 0-{num_cls - 1}"
                (_, i) = np.unique(lb, axis=0, return_index=True)
                if len(i) < nl:
                    lb = lb[i]
                    msg = f"{prefix}{im_file}: {nl - len(i)} duplicate labels removed"
            else:
                ne = 1
                lb = np.zeros((0, 5 + nkpt * ndim), dtype=np.float32)
        else:
            nm = 1
            lb = np.zeros((0, 5 + nkpt * ndim), dtype=np.float32)
        keypoints = lb[:, 5:].reshape(-1, nkpt, ndim)
        if ndim == 2:
            kpt_mask = np.where((keypoints[..., 0] < 0) | (keypoints[..., 1] < 0), 0.0, 1.0).astype(np.float32)
            keypoints = np.concatenate([keypoints, kpt_mask[..., None]], axis=-1)
        lb = lb[:, :5]
        return (im_file, lb, shape, keypoints, nm, nf, ne, nc, msg)
    except Exception as e:
        nc = 1
        msg = f"{prefix}{im_file}: ignoring corrupt image/label: {e}"
        return [None, None, None, None, nm, nf, ne, nc, msg]


def get_split_fraction(fraction: float | list[float | int], split: str) -> float | int:
    if isinstance(fraction, bool) or (isinstance(fraction, list) and any((isinstance(x, bool) for x in fraction))):
        raise TypeError(f"'fraction' must not contain boolean values: {fraction!r}")
    if isinstance(fraction, list) and split in (splits := ("train", "val", "test")):
        index = splits.index(split)
        fraction = fraction[index] if index < len(fraction) else 1.0
    elif split != "train":
        fraction = 1.0
    fraction = float(fraction) if fraction in {0, 1} else fraction
    if split in {"train", "val"} and fraction == 0:
        raise ValueError(f"{split} fraction must select at least one image")
    return fraction


def check_det_dataset(dataset, autodownload=False, split=""):
    file = Path(dataset).resolve()
    data = YAML.load(file, append_filename=True)
    for key in ("train", "val", "names", "kpt_shape"):
        if key not in data:
            raise ValueError(f"{key} is required in {file}")
    data["names"] = check_class_names(data["names"])
    data["nc"] = len(data["names"])
    data["channels"] = data.get("channels", 3)
    if data["kpt_shape"] != [17, 3]:
        raise ValueError("This project requires kpt_shape: [17, 3]")
    root = Path(data.get("path", file.parent))
    if not root.is_absolute():
        root = file.parent / root
    data["path"] = root.resolve()
    for key in ("train", "val", "test"):
        if data.get(key):
            value = data[key]
            data[key] = (
                str((root / value).resolve()) if isinstance(value, str) else [str((root / x).resolve()) for x in value]
            )
    for value in (
        data.get(split or "val", []) if isinstance(data.get(split or "val"), list) else [data.get(split or "val")]
    ):
        if not value or not Path(value).exists():
            raise FileNotFoundError(f"{split or 'val'} images not found: {value}")
    return data


def load_dataset_cache_file(path: Path) -> dict:
    import gc
    import pickle

    safe = {("numpy", "ndarray"), ("numpy", "dtype")}
    safe |= {(f"numpy.{m}.multiarray", "_reconstruct") for m in ("core", "_core")}
    safe |= {(m, c) for m in ("pathlib", "pathlib._local") for c in ("PosixPath", "WindowsPath")}

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) in safe:
                return super().find_class(module, name)
            raise pickle.UnpicklingError(f"'{module}.{name}' is not allowed in a dataset cache file")

    gc.disable()
    try:
        with open(path, "rb") as f:
            fmt = np.lib.format
            (fmt.read_array_header_1_0 if fmt.read_magic(f) == (1, 0) else fmt.read_array_header_2_0)(f)
            return Unpickler(f).load().item()
    finally:
        gc.enable()


def save_dataset_cache_file(prefix: str, path: Path, x: dict, version: str):
    x["version"] = version
    if is_dir_writeable(path.parent):
        if path.exists():
            path.unlink()
        try:
            with open(str(path), "wb") as file:
                np.save(file, x)
            LOGGER.info(f"{prefix}New cache created: {path}")
        except Exception as e:
            Path(path).unlink(missing_ok=True)
            LOGGER.warning(f"{prefix}Failed to save cache to {path}: {e}")
    else:
        LOGGER.warning(f"{prefix}Cache directory {path.parent} is not writable, cache not saved.")
