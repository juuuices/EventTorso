from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
import hashlib
import json
import logging
import math
from pathlib import Path
import re
from typing import Optional

import numpy as np

from ultralytics.data.utils import IMG_FORMATS, check_det_dataset
from ultralytics.models.yolo.pose.val import PoseValidator
from ultralytics.utils import LOGGER
from ultralytics.utils.files import increment_path


PROJECT = Path(__file__).resolve().parent
POSE_WEIGHT = Path(r"")
SMOOTHING_SECONDS = 0.12
TIME_EPSILON = 1e-9
DETECTOR_VERSION = 1
# Nominal frame clock for the default E-GMDCSA24 export. Use --fps for other cadences.
DEFAULT_FRAME_FPS = 30.0
_EPOCH_STEM = re.compile(r"[1-9][0-9]{12,}")
_FRAME_STEM = re.compile(r"(?:^|[_.-])frame[_.-]?([0-9]+)$", re.IGNORECASE)


_LAGS = ((0.20, "200ms"), (0.50, "500ms"), (1.0, "1000ms"), (1.5, "1500ms"))
_POSE_FEATURES = (
    "torso_horizontal",
    "torso_upright",
    "box_log_aspect",
    "hip_y_in_box",
    "thigh_horizontal",
    "thigh_down",
    "detection_confidence",
    "torso_confidence",
    "torso_joint_fraction",
    "pose_age_seconds",
)
FEATURE_NAMES = _POSE_FEATURES + tuple(
    f"{name}_{lag_name}"
    for _, lag_name in _LAGS
    for name in ("hip_down", "shoulder_down", "torso_sideways", "torso_turn", "box_flattening")
)


@dataclass(frozen=True)
class FallObservation:
    features: np.ndarray
    observed: bool
    usable: bool
    segment: int


@dataclass(frozen=True)
class _TorsoPose:
    time: float
    box: np.ndarray
    shoulder: np.ndarray
    hip: np.ndarray
    torso_length: float
    thigh: np.ndarray
    detection_confidence: float
    torso_confidence: float
    support: float

    @property
    def horizontal(self) -> float:
        return float(abs(self.hip[0] - self.shoulder[0]) / self.torso_length)

    @property
    def log_aspect(self) -> float:
        width, height = self.box[2:] - self.box[:2]
        return math.log(width / height)

    @property
    def quality(self) -> float:
        return self.detection_confidence * (0.55 + 0.35 * self.torso_confidence + 0.10 * self.support)


class CausalFallFeatures:
    """Track the dataset's single annotated subject using pose predictions alone."""

    def __init__(self) -> None:
        self._sequence: Optional[str] = None
        self._last_time: Optional[float] = None
        self._history = deque()
        self._segment = 0

    def _reset(self) -> None:
        self._history.clear()
        self._segment += 1

    @staticmethod
    def _candidate(
        time: float, box: np.ndarray, confidence: float, joints: np.ndarray, width: int, height: int
    ) -> Optional[_TorsoPose]:
        if not math.isfinite(confidence) or confidence < 0.10 or not np.isfinite(box).all():
            return None
        box = np.asarray(box, dtype=float).clip(0, [width, height, width, height])
        if min(box[2:] - box[:2]) < 2.0:
            return None
        xy = joints[:, :2]
        usable = (
            np.isfinite(joints).all(axis=1)
            & (joints[:, 2] >= 0.20)
            & (xy >= 0).all(axis=1)
            & (xy <= [width, height]).all(axis=1)
        )
        torso = [5, 6, 11, 12]
        if usable[torso].all():
            shoulder_ids, hip_ids = [5, 6], [11, 12]
        else:
            paired = [(s, h) for s, h in ((5, 11), (6, 12)) if usable[s] and usable[h]]
            if not paired:
                return None
            shoulder_id, hip_id = max(paired, key=lambda pair: min(joints[pair[0], 2], joints[pair[1], 2]))
            shoulder_ids, hip_ids = [shoulder_id], [hip_id]
        shoulder = xy[shoulder_ids].mean(axis=0)
        hip = xy[hip_ids].mean(axis=0)
        torso_length = float(np.linalg.norm(hip - shoulder))
        if torso_length < max(2.0, 0.01 * min(width, height)):
            return None

        thighs = [xy[hip_id + 2] - xy[hip_id] for hip_id in hip_ids if usable[hip_id + 2]]
        thigh = np.mean(thighs, axis=0) / torso_length if thighs else np.full(2, np.nan)
        return _TorsoPose(
            time, box, shoulder, hip, torso_length, thigh, float(confidence),
            float(joints[shoulder_ids + hip_ids, 2].mean()), len(shoulder_ids + hip_ids) / 4,
        )

    @staticmethod
    def _continuity(previous: _TorsoPose, current: _TorsoPose) -> Optional[float]:
        before, after = previous.box, current.box
        overlap = np.maximum(np.minimum(before[2:], after[2:]) - np.maximum(before[:2], after[:2]), 0)
        intersection = float(overlap.prod())
        before_size, after_size = before[2:] - before[:2], after[2:] - after[:2]
        iou = intersection / (before_size.prod() + after_size.prod() - intersection)
        baseline = max(float(np.linalg.norm(before_size)), float(np.linalg.norm(after_size)))
        distance = np.linalg.norm((after[:2] + after[2:] - before[:2] - before[2:]) / 2) / baseline
        area_ratio = min(before_size.prod(), after_size.prod()) / max(before_size.prod(), after_size.prod())
        max_distance = 0.45 + 0.75 * (current.time - previous.time)
        if iou < 0.10 and (distance > max_distance or area_ratio < 0.20):
            return None
        return current.quality + 0.75 * iou - 0.35 * distance

    def _features(self, pose: _TorsoPose, time: float) -> np.ndarray:
        box_height = pose.box[3] - pose.box[1]
        features = [
            pose.horizontal,
            float((pose.hip[1] - pose.shoulder[1]) / pose.torso_length),
            pose.log_aspect,
            float((pose.hip[1] - pose.box[1]) / box_height),
            float(abs(pose.thigh[0])),
            float(pose.thigh[1]),
            pose.detection_confidence,
            pose.torso_confidence,
            pose.support,
            time - pose.time,
        ]
        for lag, _ in _LAGS:
            cutoff = pose.time - lag
            previous = next((item for item in reversed(self._history) if item.time <= cutoff + TIME_EPSILON), None)
            if previous is None or cutoff - previous.time > 0.20 + TIME_EPSILON:
                features.extend([np.nan] * 5)
                continue
            scale = (pose.torso_length + previous.torso_length) / 2
            hip_shift = (pose.hip - previous.hip) / scale
            shoulder_shift = (pose.shoulder - previous.shoulder) / scale
            features.extend((
                float(hip_shift[1]),
                float(shoulder_shift[1]),
                float(abs(hip_shift[0] + shoulder_shift[0]) / 2),
                pose.horizontal - previous.horizontal,
                pose.log_aspect - previous.log_aspect,
            ))
        return np.asarray(features, dtype=np.float64)

    def update(
        self, sequence: str, time: float, boxes: np.ndarray, confidences: np.ndarray,
        keypoints: np.ndarray, image_shape: tuple[int, int],
    ) -> FallObservation:
        """Consume one frame, producing features from current and earlier poses only."""
        if not math.isfinite(time):
            raise ValueError(f"Invalid sequence time in {sequence}: {time}")
        if self._sequence != sequence:
            self._sequence = sequence
            self._last_time = None
            self._reset()
        elif self._last_time is not None:
            if time <= self._last_time:
                raise ValueError(f"Sequence times must increase in {sequence}: {self._last_time} then {time}")
            if time - self._last_time > 0.60 + TIME_EPSILON:
                self._reset()
        self._last_time = time

        if self._history and time - self._history[-1].time > 0.35 + TIME_EPSILON:
            self._reset()
        height, width = image_shape
        if len(boxes) != len(confidences) or len(boxes) != len(keypoints):
            raise ValueError("Each pose detection must have one box, confidence, and set of keypoints")
        candidates = []
        for box, confidence, joints in zip(boxes, confidences, keypoints):
            candidate = self._candidate(time, box, float(confidence), joints, width, height)
            if candidate is not None:
                candidates.append(candidate)

        observed = False
        if candidates:
            selected = max(candidates, key=lambda pose: pose.quality)
            if self._history:
                previous = self._history[-1]
                matches = [(self._continuity(previous, pose), pose) for pose in candidates]
                continuations = [(score, pose) for score, pose in matches if score is not None]
                if continuations:
                    selected = max(continuations, key=lambda match: match[0])[1]
                elif selected.quality >= 0.20:
                    self._reset()
                else:
                    selected = None
            if selected is not None:
                observed = True
                self._history.append(selected)
                while self._history[0].time < time - 1.75 - TIME_EPSILON:
                    self._history.popleft()

        usable = bool(self._history)
        features = (
            self._features(self._history[-1], time) if usable else np.full(len(FEATURE_NAMES), np.nan, dtype=np.float64)
        )
        features.setflags(write=False)
        return FallObservation(features=features, observed=observed, usable=usable, segment=self._segment)


class FallAlarm:
    """Confirm a fall, then require sustained recovery before rearming."""

    confirm_seconds = 0.12
    recovery_seconds = 0.35
    missing_seconds = 0.30

    def __init__(self, threshold: float):
        self.threshold = threshold
        self.release_threshold = threshold - min(0.10, threshold * 0.25)
        self._reset(None)

    def _reset(self, segment):
        self.segment = segment
        self.active = False
        self.last_usable_time = None
        self.pending_since = None

    def update(self, segment: int, time: float, score: float, usable: bool) -> tuple[bool, bool]:
        last_time = self.last_usable_time
        if segment != self.segment or (
            last_time is not None and not 0 <= time - last_time <= self.missing_seconds + TIME_EPSILON
        ):
            self._reset(segment)

        if not usable or not math.isfinite(score):
            self.pending_since = None
            return self.active, False

        self.last_usable_time = time
        transition = score < self.release_threshold if self.active else score >= self.threshold
        if not transition:
            self.pending_since = None
            return self.active, False

        if self.pending_since is None:
            self.pending_since = time
        duration = self.recovery_seconds if self.active else self.confirm_seconds
        if time - self.pending_since + TIME_EPSILON >= duration:
            self.active = not self.active
            self.pending_since = None
            return self.active, self.active
        return self.active, False


def fall_precision_at_recall(labels: np.ndarray, scores: np.ndarray) -> dict:
    """Return frame-level precision at the ten requested recall targets.

    Each operating point admits a whole tied-score group. At each target recall,
    use the best precision among thresholds that reach at least that recall.
    """
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.ndim != 1 or labels.shape != scores.shape:
        raise ValueError("Fall labels and scores must be one-dimensional and equally long.")
    if not np.isin(labels, (0, 1)).all() or not np.isfinite(scores).all():
        raise ValueError("Fall labels must be binary and scores must be finite.")

    targets = np.arange(50, 100, 5)
    positives = int(np.count_nonzero(labels))
    negatives = int(labels.size) - positives
    if positives == 0:
        return {
            "map@fall50-95": None,
            "precision_at_recall": {f"P{target}": None for target in targets},
            "positives": positives,
            "negatives": negatives,
        }

    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    group_ends = np.r_[sorted_scores[:-1] != sorted_scores[1:], True]
    admitted = np.flatnonzero(group_ends) + 1
    true_positives = np.cumsum(labels[order] == 1)[group_ends]
    precision = true_positives / admitted
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    required = (targets * positives + 99) // 100
    indices = np.searchsorted(true_positives, required, side="left")
    sampled = [float(envelope[index]) if index < envelope.size else 0.0 for index in indices]
    return {
        "map@fall50-95": sum(sampled) / len(sampled),
        "precision_at_recall": {f"P{target}": value for target, value in zip(targets, sampled)},
        "positives": positives,
        "negatives": negatives,
    }


def binary_stats(labels: np.ndarray, predicted: np.ndarray) -> dict:
    """Summarize a fixed binary operating point, using zero on zero denominators."""
    labels, predicted = np.asarray(labels), np.asarray(predicted)
    if labels.ndim != 1 or labels.shape != predicted.shape:
        raise ValueError("Fall labels and decisions must be one-dimensional and equally long.")
    if not np.isin(labels, (0, 1)).all() or not np.isin(predicted, (0, 1)).all():
        raise ValueError("Fall labels and decisions must be binary.")
    positive, detected = labels == 1, predicted == 1
    tp = int(np.count_nonzero(positive & detected))
    fp = int(np.count_nonzero(~positive & detected))
    fn = int(np.count_nonzero(positive & ~detected))
    tn = int(np.count_nonzero(~positive & ~detected))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }


@dataclass(frozen=True)
class Frame:
    path: Path
    sequence: str
    timestamp: Optional[int]
    frame_index: int
    time: float
    observation: FallObservation


def filename_frame_index(stem):
    match = _FRAME_STEM.search(stem)
    if match:
        return int(match[1])
    if re.fullmatch(r"[0-9]+", stem) and not _EPOCH_STEM.fullmatch(stem):
        return int(stem)
    return None


def natural_path_key(path):
    parts = re.split(r"([0-9]+)", path.name.casefold())
    return tuple(int(part) if i % 2 else part for i, part in enumerate(parts)), path.as_posix()


def ordered_ticks(paths, time_source):
    """Use source frame IDs when present, or count naturally sorted images."""
    if time_source == "timestamp":
        indexed = []
        for path in paths:
            try:
                indexed.append((int(path.stem), path))
            except ValueError as error:
                raise ValueError(f"Expected a numeric timestamp in {path}. Use --time-source frame for ordered images.") from error
    else:
        indexed = [(filename_frame_index(path.stem), path) for path in paths]
        if any(tick is None for tick, _ in indexed):
            return list(enumerate(sorted(paths, key=natural_path_key)))

    if len({tick for tick, _ in indexed}) != len(indexed):
        raise ValueError(f"Duplicate {time_source} indices in sequence {paths[0].parent}")
    return sorted(indexed, key=lambda item: item[0])


class FallPoseValidator(PoseValidator):
    """Accumulate native box/pose metrics and collect fall cues from the same predictions."""

    def __init__(self, *, time_source: str, seconds_per_tick: float, **kwargs):
        super().__init__(**kwargs)
        self.time_source = time_source
        self.seconds_per_tick = seconds_per_tick
        self._poses = {}

    def init_metrics(self, model):
        super().init_metrics(model)
        self.image_root = Path(self.data[self.args.split]).resolve()

    def update_metrics(self, preds, batch):
        super().update_metrics(preds, batch)
        for index, (pred, filename) in enumerate(zip(preds, batch["im_file"])):
            path = Path(filename).resolve().relative_to(self.image_root)
            if path in self._poses:
                raise ValueError(f"Image was evaluated more than once: {path}")
            (gain_h, gain_w), (left, top) = batch["ratio_pad"][index]
            boxes = pred["bboxes"].float().cpu().numpy().copy()
            points = pred["keypoints"].float().cpu().numpy().copy()
            boxes = (boxes - [left, top, left, top]) / [gain_w, gain_h, gain_w, gain_h]
            points[..., :2] = (points[..., :2] - [left, top]) / [gain_w, gain_h]
            self._poses[path] = (
                boxes, pred["conf"].float().cpu().numpy().copy(), points,
                tuple(batch["ori_shape"][index]),
            )

    def finish_frames(self):
        """Apply the causal detector in recording order, independent of pose batching."""
        if len(self._poses) != self.num_images or len(self._poses) != self.seen:
            raise RuntimeError(f"Incomplete frame evaluation on {self.args.split}")
        by_sequence = defaultdict(list)
        for path in self._poses:
            by_sequence[path.parent.as_posix()].append(path)
        features = CausalFallFeatures()
        frames = []
        for sequence, paths in sorted(by_sequence.items()):
            ticks = ordered_ticks(paths, self.time_source)
            origin = ticks[0][0]
            for offset, (tick, path) in enumerate(ticks):
                time = (tick - origin) * self.seconds_per_tick
                timestamp = tick if self.time_source == "timestamp" else None
                frame_index = tick if self.time_source == "frame" else offset
                obs = features.update(sequence, time, *self._poses.pop(path))
                frames.append(Frame(path, sequence, timestamp, frame_index, time, obs))
        return frames


class _TimeoutCheck(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.count = 0

    def emit(self, record):
        self.count += int("NMS time limit" in record.getMessage())


def split_label_root(data, split, labels_fall):
    image_root = Path(data[split]).resolve()
    relative = image_root.relative_to(Path(data["path"]) / "images")
    return labels_fall / relative


def read_fall_labels(frames, label_dir):
    """Read ground truth only after the pose/feature pass has finished."""
    expected = {frame.path.with_suffix(".txt") for frame in frames}
    actual = {path.relative_to(label_dir) for path in label_dir.rglob("*.txt")}
    if len(expected) != len(frames) or expected != actual:
        raise ValueError(
            f"Fall label pairing disagrees with evaluated images in {label_dir}: "
            f"{len(expected - actual)} missing labels, {len(actual - expected)} unused labels, "
            f"{len(frames) - len(expected)} repeated images."
        )
    labels = []
    for frame in frames:
        file = label_dir / frame.path.with_suffix(".txt")
        value = file.read_text(encoding="utf-8-sig").strip()
        if value not in {"0", "1"}:
            raise ValueError(f"Expected a single 0/1 fall label in {file}")
        labels.append(int(value))
    return np.asarray(labels, dtype=np.int8)


def collect_split(args, data, split, output):
    checker = _TimeoutCheck()
    validator = FallPoseValidator(
        save_dir=output,
        time_source=args.time_source,
        seconds_per_tick=args.seconds_per_tick,
        args={
            "model": str(args.weights), "data": str(args.data), "mode": "val", "split": split,
            "imgsz": 640, "batch": args.batch, "workers": args.workers, "device": args.device,
        },
    )
    LOGGER.addHandler(checker)
    try:
        pose_metrics = validator()
        if checker.count:
            raise RuntimeError(
                f"{split}: {checker.count} batches exceeded the native NMS time limit. "
                "Rerun with a smaller --batch so frames have complete predictions."
            )
        frames = validator.finish_frames()
        labels = read_fall_labels(frames, split_label_root(data, split, args.labels_fall))
        return frames, labels, {key: float(value) for key, value in pose_metrics.items()}
    finally:
        LOGGER.removeHandler(checker)
        if validator.dataloader is not None:
            validator.dataloader.close()


def groups(frames):
    return sorted({frame.sequence for frame in frames})


def sequence_weights(frames):
    counts = Counter(frame.sequence for frame in frames)
    scale = len(frames) / len(counts)
    return np.asarray([scale / counts[frame.sequence] for frame in frames], dtype=np.float64)


def normalize_features(array, center, scale):
    finite = np.isfinite(array)
    normalized = np.clip((np.where(finite, array, center) - center) / scale, -8.0, 8.0)
    return np.concatenate((normalized, (~finite).astype(np.float64)), axis=1)


@dataclass(frozen=True)
class FallScorer:
    center: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    intercept: float

    @classmethod
    def fit(cls, frames, labels):
        from sklearn.linear_model import LogisticRegression

        active = np.asarray([frame.observation.usable for frame in frames])
        array = np.stack([frame.observation.features for frame in frames])[active]
        if np.unique(labels[active]).size != 2:
            raise ValueError("Fitting the fall postprocessor requires usable poses for both classes.")
        center = np.zeros(array.shape[1], dtype=np.float64)
        scale = np.ones(array.shape[1], dtype=np.float64)
        for i, values in enumerate(array.T):
            finite = values[np.isfinite(values)]
            if finite.size:
                center[i] = np.median(finite)
                scale[i] = max(float(finite.std()), 0.05)
        regressor = LogisticRegression(C=0.25, max_iter=1000, solver="lbfgs")
        weights = sequence_weights([frame for frame, keep in zip(frames, active) if keep])
        regressor.fit(normalize_features(array, center, scale), labels[active], sample_weight=weights)
        return cls(center, scale, regressor.coef_[0], float(regressor.intercept_[0]))

    def score(self, frames):
        """Apply fixed coefficients and a forward-only exponential filter."""
        array = np.stack([frame.observation.features for frame in frames])
        logits = normalize_features(array, self.center, self.scale) @ self.coefficients + self.intercept
        raw = 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))
        scores = np.zeros(len(frames), dtype=np.float64)
        for i, frame in enumerate(frames):
            if not frame.observation.usable:
                continue
            scores[i] = raw[i]
            if (
                i and frames[i - 1].observation.usable
                and frame.observation.segment == frames[i - 1].observation.segment
            ):
                retention = math.exp(-(frame.time - frames[i - 1].time) / SMOOTHING_SECONDS)
                scores[i] = retention * scores[i - 1] + (1.0 - retention) * raw[i]
        return scores

    def to_dict(self):
        return {
            "center": self.center.tolist(), "scale": self.scale.tolist(),
            "coefficients": self.coefficients.tolist(), "intercept": self.intercept,
        }

    @classmethod
    def from_dict(cls, data):
        scorer = cls(
            np.asarray(data["center"], dtype=float), np.asarray(data["scale"], dtype=float),
            np.asarray(data["coefficients"], dtype=float), float(data["intercept"]),
        )
        n = len(FEATURE_NAMES)
        if (
            scorer.center.shape != (n,) or scorer.scale.shape != (n,)
            or scorer.coefficients.shape != (2 * n,) or (scorer.scale <= 0).any()
            or not np.isfinite(np.r_[scorer.center, scorer.scale, scorer.coefficients, scorer.intercept]).all()
        ):
            raise ValueError("Detector has invalid calibration parameters.")
        return scorer


def alarms_at(frames, scores, threshold):
    alarm = FallAlarm(threshold)
    return np.asarray([
        alarm.update(frame.observation.segment, frame.time, float(score), frame.observation.observed)
        for frame, score in zip(frames, scores)
    ], dtype=bool)


def choose_threshold(frames, labels, scores):
    """Choose the highest threshold attaining maximum sequence-balanced validation F1."""
    if np.unique(labels).size != 2:
        raise ValueError("Threshold selection requires both classes on val.")
    weights = sequence_weights(frames)
    best = (-1.0, 0.5)
    for percent in range(5, 96):
        threshold = percent / 100
        active = alarms_at(frames, scores, threshold)[:, 0]
        tp = weights[(labels == 1) & active].sum()
        denom = weights[labels == 1].sum() + weights[active].sum()
        best = max(best, (float(2 * tp / denom), threshold))
    return best[1], best[0]


def episodes(frames, active, *, predicted):
    """Return inclusive frame intervals. Break them at recording boundaries and gaps."""
    result = []
    current = None
    for i, (frame, is_active) in enumerate(zip(frames, active)):
        boundary = (
            i == 0 or frame.sequence != frames[i - 1].sequence
            or frame.time - frames[i - 1].time > 0.60 + TIME_EPSILON
        )
        if predicted and i and frame.observation.segment != frames[i - 1].observation.segment:
            boundary = True
        if boundary or not is_active:
            current = None
        if not is_active:
            continue
        if current is None:
            current = {
                "sequence": frame.sequence, "start_index": i, "start_timestamp": frame.timestamp,
                "start_frame_index": frame.frame_index, "start_s": frame.time,
                "left_censored": bool(boundary and not predicted),
            }
            result.append(current)
        current.update(end_index=i, end_timestamp=frame.timestamp, end_frame_index=frame.frame_index, end_s=frame.time)
    return result


def event_diagnostics(reference, predicted):
    """One-to-one interval matching at frame tIoU >= 0.50, for diagnostics."""
    edges = []
    for i, a in enumerate(reference):
        for j, b in enumerate(predicted):
            if a["sequence"] != b["sequence"]:
                continue
            overlap = min(a["end_index"], b["end_index"]) - max(a["start_index"], b["start_index"]) + 1
            if overlap <= 0:
                continue
            union = max(a["end_index"], b["end_index"]) - min(a["start_index"], b["start_index"]) + 1
            if overlap * 2 >= union:
                edges.append((overlap / union, i, j))
    used_ref, used_pred, matches = set(), set(), []
    for iou, i, j in sorted(edges, reverse=True):
        if i in used_ref or j in used_pred:
            continue
        used_ref.add(i)
        used_pred.add(j)
        a, b = reference[i], predicted[j]
        matches.append({
            "reference": i, "prediction": j, "frame_iou": iou,
            "onset_delay_s": None if a["left_censored"] else b["start_s"] - a["start_s"],
            "onset_delay_frames": None if a["left_censored"] else b["start_frame_index"] - a["start_frame_index"],
        })
    return {
        "reference_episodes": len(reference), "predicted_episodes": len(predicted), "matched": len(matches),
        "precision": len(matches) / len(predicted) if predicted else 0.0,
        "recall": len(matches) / len(reference) if reference else None,
        "frame_iou_threshold": 0.50, "matches": matches,
    }


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_results(output, split, frames, labels, pose, scorer, threshold, clock):
    output.mkdir(exist_ok=True)
    scores = scorer.score(frames)
    alarm = alarms_at(frames, scores, threshold)
    result = fall_precision_at_recall(labels, scores)
    result.update(
        images=len(frames),
        observed_torso_frames=sum(frame.observation.observed for frame in frames),
        usable_pose_frames=sum(frame.observation.usable for frame in frames),
        threshold=threshold,
        operating_point=binary_stats(labels, alarm[:, 0]),
    )
    reference = episodes(frames, labels, predicted=False)
    events = episodes(frames, alarm[:, 0], predicted=True)
    result["event_diagnostics"] = event_diagnostics(reference, events)
    write_json(output / "metrics.json", {"split": split, "clock": clock, "pose_and_box": pose, "fall": result})
    write_json(output / "events.json", {"reference": reference, "predicted": events})
    with (output / "frames.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("path", "sequence", "timestamp", "time_s", "fall_label", "fall_score",
                         "alarm_active", "alarm_onset", "torso_observed", "pose_usable", "segment", "frame_index"))
        for frame, label, score, (active, onset) in zip(frames, labels, scores, alarm):
            obs = frame.observation
            writer.writerow((
                frame.path.as_posix(), frame.sequence, frame.timestamp, f"{frame.time:.6f}", int(label),
                repr(float(score)), int(active), int(onset), int(obs.observed), int(obs.usable), obs.segment,
                frame.frame_index,
            ))
    value = result["map@fall50-95"]
    metric_text = f"{value:.8f}" if value is not None else "undefined (no positive labels)"
    print(f"{split} map@fall50-95 = {metric_text} ({result['positives']} positive frames)", flush=True)
    return result


def partition_groups(data, split, label_root):
    directory = split_label_root(data, split, label_root)
    result = {file.relative_to(directory).parent.as_posix() for file in directory.rglob("*.txt")}
    if not result:
        raise FileNotFoundError(f"No fall labels in {directory}")
    return result


def ensure_disjoint(train, val, test):
    overlap = (train & val) | (train & test) | (val & test)
    if overlap:
        raise ValueError(f"Sequence overlap in fit, calibration or test splits: {sorted(overlap)}")


def resolve_clock(args, data):
    source = args.time_source
    if source == "auto":
        if args.fps is not None:
            source = "frame"
        elif args.seconds_per_tick is not None:
            source = "timestamp"
        else:
            files = (
                path for split in {"train", "val", args.split} for path in Path(data[split]).rglob("*")
                if path.suffix[1:].lower() in IMG_FORMATS and path.is_file()
            )
            first = next(files, None)
            epoch_names = first is not None and _EPOCH_STEM.fullmatch(first.stem) and all(
                _EPOCH_STEM.fullmatch(path.stem) for path in files
            )
            source = "timestamp" if epoch_names else "frame"
    fps = (args.fps or DEFAULT_FRAME_FPS) if source == "frame" else None
    seconds_per_tick = 1 / fps if fps is not None else (args.seconds_per_tick or 1e-6)
    return {"time_source": source, "seconds_per_tick": seconds_per_tick, "fps": fps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PROJECT / "data.yaml")
    parser.add_argument("--weights", type=Path, default=POSE_WEIGHT, help="Frozen pose checkpoint.")
    parser.add_argument("--labels-fall", type=Path, help="Defaults to labels-fall under the dataset root.")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--detector", type=Path, help="Reuse a detector.json fitted on train and tuned on val.")
    parser.add_argument("--output", type=Path, help="New output directory. The default increments runs/pose/fall-inference.")
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--time-source", choices=("auto", "frame", "timestamp"), default="auto",
                        help="Auto uses timestamp mode for epoch-style numeric filenames, frame mode otherwise.")
    units = parser.add_mutually_exclusive_group()
    units.add_argument("--fps", type=float,
                       help=f"Nominal input frame rate for frame mode (default: {DEFAULT_FRAME_FPS:g}).")
    units.add_argument("--seconds-per-tick", type=float, help="Filename timestamp tick in seconds (default: 1e-6).")
    args = parser.parse_args()
    if args.batch < 1 or args.workers < 0:
        parser.error("Require a positive batch size and non-negative workers.")
    for value in (args.fps, args.seconds_per_tick):
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error("Require a finite positive FPS or tick duration.")
    if (args.time_source == "timestamp" and args.fps is not None) or (
        args.time_source == "frame" and args.seconds_per_tick is not None
    ):
        parser.error("Use --fps with frame mode and --seconds-per-tick with timestamp mode.")
    args.data = args.data.resolve(strict=True)
    data = check_det_dataset(str(args.data), split=args.split)
    clock = resolve_clock(args, data)
    args.time_source = clock["time_source"]
    args.seconds_per_tick = clock["seconds_per_tick"]
    print(f"Temporal sampling: {json.dumps(clock)}", flush=True)
    args.labels_fall = (args.labels_fall or Path(data["path"]) / "labels-fall").resolve(strict=True)
    args.weights = args.weights.resolve(strict=True)
    pose_digest = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    output = (args.output or increment_path(PROJECT / "runs" / "pose" / "fall-inference")).resolve()
    output.mkdir(parents=True)

    if args.detector is None:
        splits = {s: partition_groups(data, s, args.labels_fall) for s in ("train", "val", args.split)}
        if args.split == "test":
            ensure_disjoint(splits["train"], splits["val"], splits["test"])
        else:
            ensure_disjoint(splits["train"], splits["val"], set())
        train_frames, train_labels, _ = collect_split(args, data, "train", output / "train")
        scorer = FallScorer.fit(train_frames, train_labels)
        val_frames, val_labels, val_pose = collect_split(args, data, "val", output / "val")
        threshold, balanced_f1 = choose_threshold(val_frames, val_labels, scorer.score(val_frames))
        detector = {
            "version": DETECTOR_VERSION, "pose_weight": str(args.weights), "pose_sha256": pose_digest,
            "feature_names": list(FEATURE_NAMES), **clock,
            "threshold": threshold, "validation_sequence_balanced_f1": balanced_f1,
            "training_sequences": groups(train_frames), "calibration_sequences": groups(val_frames),
            "scorer": scorer.to_dict(),
        }
        write_json(output / "detector.json", detector)
        write_results(output / "val", "val", val_frames, val_labels, val_pose, scorer, threshold, clock)
        if args.split == "val":
            return
    else:
        detector = json.loads(args.detector.read_text(encoding="utf-8"))
        if (
            detector["version"] != DETECTOR_VERSION or detector["pose_sha256"] != pose_digest
            or detector["feature_names"] != list(FEATURE_NAMES)
            or detector["seconds_per_tick"] != args.seconds_per_tick
            or detector.get("time_source", "timestamp") != args.time_source
            or detector.get("fps") != clock["fps"]
        ):
            raise ValueError("Detector metadata does not match the pose checkpoint, feature schema or clock configuration.")
        scorer = FallScorer.from_dict(detector["scorer"])
        threshold = float(detector["threshold"])
        if not 0 < threshold <= 1:
            raise ValueError("Detector alarm threshold must be in (0, 1].")
        write_json(output / "detector.json", detector)

    if args.split == "test":
        ensure_disjoint(
            set(detector["training_sequences"]), set(detector["calibration_sequences"]),
            partition_groups(data, "test", args.labels_fall),
        )
    frames, labels, pose = collect_split(args, data, args.split, output / args.split)
    write_results(output / args.split, args.split, frames, labels, pose, scorer, threshold, clock)


if __name__ == "__main__":
    main()
