#!/usr/bin/env python3
"""Fine-tunes YOLO26n-seg to separate the handle and the head of a utensil.

python train.py
python train.py --epochs 1 --name quick_test
python train.py --resume    # continue an interrupted training
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

DATA = Path(__file__).resolve().parent / ".data"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--device", default="0")
    parser.add_argument("--name", default="utensil_parts")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.resume:
        YOLO(DATA / "runs" / args.name / "weights/last.pt").train(resume=True)
        return

    YOLO(DATA / "yolo26n-seg.pt").train(
        data=DATA / "dataset/data.yaml",
        project=DATA / "runs",
        name=args.name,
        exist_ok=True,
        epochs=args.epochs,
        patience=25,
        imgsz=320,  # the robot sends one small crop
        batch=args.batch,
        device=args.device,
        workers=4,
        cache=False,  # cache="ram" fills 15 GB of RAM
        cos_lr=True,
        seed=0,
        # Mild colours: the dataset already has coloured copies
        hsv_h=0.015,
        hsv_s=0.4,
        hsv_v=0.3,
        # A utensil can point anywhere on the table
        degrees=180,
        fliplr=0.5,
        flipud=0.5,
        scale=0.25,
        translate=0.1,
        mosaic=0.3,
        close_mosaic=15,
    )


if __name__ == "__main__":
    main()
