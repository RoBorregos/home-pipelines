#!/usr/bin/env python3
"""Measures what the robot needs on the test photos: handle end, angle and grasp point.

python evaluate.py [--weights path/to/best.pt] [--device 0]
"""

import argparse
import collections
import csv
from itertools import product
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

DATA = Path(__file__).resolve().parent / ".data"
CONF, IMGSZ = 0.25, 320  # same values as MODEL_CONFIGS in home2

# A good grasp: correct handle end, within 15 degrees and 15% of the utensil length
MAX_ANGLE, MAX_GRASP = 15, 0.15


def find_axis(result) -> np.ndarray | None:
    """[grasp, handle end, head end], computed like utensil_parts.py in home2."""
    parts = {"handle": [], "head": []}
    for i, box in enumerate(result.boxes):
        mask = result.masks.data[i].cpu().numpy() > 0.5
        if mask.any():
            parts[result.names[int(box.cls)]].append(np.argwhere(mask)[:, ::-1])
    if not parts["handle"] or not parts["head"]:
        return None

    center = np.array(result.orig_shape[::-1]) / 2
    handle, head = min(
        product(parts["handle"], parts["head"]),
        key=lambda pair: np.linalg.norm(middle(np.vstack(pair)) - center),
    )
    points = np.vstack((handle, head))
    grasp = handle.mean(0)
    direction = np.linalg.eigh(np.cov(points.T))[1][:, -1]
    if direction @ (grasp - head.mean(0)) < 0:
        direction = -direction
    along = (points - grasp) @ direction
    return np.array(
        [grasp, grasp + along.max() * direction, grasp + along.min() * direction]
    )


def middle(points) -> np.ndarray:
    return (points.min(0) + points.max(0)) / 2


def is_good(guess, real) -> bool:
    a, b = guess[1] - guess[2], real[1] - real[2]
    cosine = a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
    angle = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    distance = np.linalg.norm(guess[0] - real[0]) / np.linalg.norm(b)
    return bool(angle <= MAX_ANGLE and distance <= MAX_GRASP)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--weights", default=DATA / "runs/utensil_parts/weights/best.pt"
    )
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    model = YOLO(args.weights)
    results = collections.defaultdict(list)
    for row in csv.DictReader(open(DATA / "dataset/manifest.csv")):
        if row["split"] != "test" or not row["points"]:
            continue
        real = np.array(row["points"].split(), float).reshape(3, 2)
        image = cv2.imread(str(DATA / f"dataset/images/test/{row['name']}.jpg"))
        guess = find_axis(
            model.predict(
                image,
                imgsz=IMGSZ,
                conf=CONF,
                device=args.device,
                retina_masks=True,
                verbose=False,
            )[0]
        )
        outcome = "none" if guess is None else "good" if is_good(guess, real) else "bad"
        for group in ("all", f"{row['type']} ({row['source']})"):
            results[group].append(outcome)

    print(f"{'':16s}{'photos':>8s}{'good':>8s}{'wrong':>8s}{'no answer':>11s}")
    for group, outcomes in sorted(results.items()):
        good, bad, none = (
            outcomes.count(k) / len(outcomes) for k in ("good", "bad", "none")
        )
        print(f"{group:16s}{len(outcomes):8d}{good:8.1%}{bad:8.1%}{none:11.1%}")


if __name__ == "__main__":
    main()
