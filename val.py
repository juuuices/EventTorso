import argparse
import json
from pathlib import Path

from ultralytics.models.yolo.pose.val import PoseValidator


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=root / "")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--pose-json", type=Path)
    args = parser.parse_args()
    validator = PoseValidator(
        args={
            "model": str(args.weights.resolve()),
            "data": str(root / "data_EHFD.yaml"),
            "mode": "val",
            "split": args.split,
            "imgsz": 640,
            "batch": 64,
            "workers": 8,
            "device": "0",
            "project": str(root / "runs" / "pose"),
            "name": "val",
        }
    )
    stats = validator()
    if args.pose_json is not None:
        pose = {key: float(value) for key, value in stats.items() if key.endswith("(P)")}
        args.pose_json.write_text(json.dumps(pose, indent=2) + "\n", encoding="utf-8")
