import argparse
from pathlib import Path

from ultralytics.models.yolo.pose.train import PoseTrainer


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Train script.")
    parser.add_argument("--model", type=Path, default=root / "model_EventTorso.yaml")
    parser.add_argument("--name", default="train")
    args = parser.parse_args()
    trainer = PoseTrainer(
        overrides={
            "model": str(args.model.resolve()),
            "data": str(root / "data_EHFD.yaml"),
            "epochs": 36,
            "batch": 64,
            "imgsz": 640,
            "workers": 8,
            "device": "0",
            "project": str(root / "runs" / "pose"),
            "name": args.name,
        }
    )
    trainer.train()
