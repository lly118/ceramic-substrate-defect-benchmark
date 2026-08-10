from __future__ import annotations

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


MODEL_CONFIGS = {
    "yolov8s": "yolov8s.yaml",
    "yolo11s": "yolo11s.yaml",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the two manuscript benchmark models.")
    parser.add_argument("--model", choices=(*MODEL_CONFIGS, "both"), default="both")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parent / "dataset.yaml",
    )
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run one epoch on 5%% of the training data, then evaluate the test split.",
    )
    return parser.parse_args()


def train_one(model_name: str, args: argparse.Namespace) -> None:
    epochs = 1 if args.smoke else args.epochs
    fraction = 0.05 if args.smoke else 1.0
    project = Path(__file__).resolve().parent / "runs"

    # Loading YAML, rather than a .pt checkpoint, gives random initialization.
    model = YOLO(MODEL_CONFIGS[model_name])
    model.train(
        data=str(args.data.resolve()),
        epochs=epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        optimizer="AdamW",
        lr0=0.001,
        lrf=1.0,
        cos_lr=False,
        warmup_epochs=0.0,
        pretrained=False,
        fraction=fraction,
        device=args.device,
        workers=args.workers,
        project=str(project),
        name=f"{model_name}_{'smoke' if args.smoke else '300e'}",
        exist_ok=True,
        seed=0,
        deterministic=True,
    )
    model.val(
        data=str(args.data.resolve()),
        split="test",
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        project=str(project),
        name=f"{model_name}_{'smoke' if args.smoke else '300e'}_test",
        exist_ok=True,
    )


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available() and args.device != "cpu":
        raise RuntimeError("CUDA is unavailable; use --device cpu or install a CUDA-enabled PyTorch build")
    selected = MODEL_CONFIGS if args.model == "both" else (args.model,)
    for model_name in selected:
        train_one(model_name, args)


if __name__ == "__main__":
    main()
