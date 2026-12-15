#!/usr/bin/env python3
"""Builds the YOLO dataset in .data/dataset: one crop per utensil, with its handle and head.

Split rules: HANDAL by location (no background in two sets) with 3 utensils only in test;
PACO by photo. Only the training set gets augmented copies. The downloads are not modified.
"""

import collections
import csv
import json
import os
import pickle
import random
import shutil
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as coco_mask
from ultralytics.data.converter import merge_multi_segment

DATA = Path(__file__).resolve().parent / ".data"
HANDAL, PHOTOS = DATA / "handal_dataset_utensils", DATA / "paco_images"
DATASET = DATA / "dataset"

SEED = 7
PER_TYPE = {"train": 1200, "val": 257, "test": 257}  # per utensil type: 70 / 15 / 15
COPIES = 2  # training only: 1 plain crop + 1 augmented crop
LENGTH = (90, 260)  # utensil length in pixels for training (about 115 on the robot)
LENGTH_EVAL = (100, 160)
MARGIN, MARGIN_EVAL = (1.25, 1.9), 1.5  # crop side / utensil length

FORKS = {"005", "006", "007", "008", "025", "026"}
TEST_OBJECTS = {"003", "008", "026"}
GROUP = {
    **dict.fromkeys(("001", "002", "003", "004", "005", "006", "007", "008"), "A"),
    "022": "B",
    "026": "B",
    "021": "C",
    "025": "C",
}
# Same number in the same group = same place. A09/C10 (tiles) and A06/C05 (brown table) are also the same place.
TEST_PLACES = {"A07", "A09", "C10", "B02", "B11"}
VAL_PLACES = {"A04", "A06", "C05", "C07", "B14"}

MIN_VISIBLE, MIN_ELEVATION, MIN_ELONGATION = 0.8, 20, 2.5


# ---------------------------------------------------------------- geometry
def principal_axis(points):
    values, vectors = np.linalg.eigh(np.cov((points - points.mean(0)).T))
    return vectors[:, 1], np.sqrt(values[1] / max(values[0], 1e-6))


def pixels(mask):
    y, x = np.nonzero(mask)
    return np.column_stack((x, y)).astype(float)


def end_point(points, axis):
    t = points @ axis
    return points[t >= np.percentile(t, 98)].mean(0)


def keypoints(handle, head):
    """Grasp (middle of the handle), handle end and head end, from the two masks."""
    a, b = pixels(handle), pixels(head)
    to_handle = a.mean(0) - b.mean(0)
    axis_handle, _ = principal_axis(a)
    axis_handle = axis_handle * (np.sign(axis_handle @ to_handle) or 1)
    axis_all, elongation = principal_axis(np.vstack((a, b)))
    axis_all = axis_all * (np.sign(axis_all @ to_handle) or 1)
    if abs(axis_handle @ axis_all) < 0.8:  # stubby handle: its own axis is not reliable
        axis_handle = axis_all
    t = a @ axis_handle
    low, high = np.percentile(t, [2, 98])
    middle = np.abs(t - (low + high) / 2) <= max(1.0, 0.06 * (high - low))
    t_all = np.vstack((a, b)) @ axis_all
    handle_share = (high - low) / max(1e-6, np.ptp(t_all))
    grasp = a[middle].mean(0) if middle.any() else a.mean(0)
    return (
        np.array([grasp, end_point(a, axis_handle), end_point(b, -axis_all)]),
        elongation,
        handle_share,
    )


def handle_at_one_end(handle, head):
    """False when the head reaches past the middle of the handle: a labelling mistake."""
    a, b = pixels(handle), pixels(head)
    axis, _ = principal_axis(np.vstack((a, b)))
    axis = axis * (np.sign(axis @ (a.mean(0) - b.mean(0))) or 1)
    return (b @ axis > np.median(a @ axis)).mean() < 0.10


def touches_border(mask, gap=2):
    return bool(
        mask[:gap].any()
        or mask[-gap:].any()
        or mask[:, :gap].any()
        or mask[:, -gap:].any()
    )


# ---------------------------------------------------------------- loading
def decode(seg, h, w):
    if isinstance(seg, dict):
        rle = (
            coco_mask.frPyObjects(seg, h, w) if isinstance(seg["counts"], list) else seg
        )
    else:
        rle = coco_mask.merge(
            coco_mask.frPyObjects([s for s in seg if len(s) >= 6], h, w)
        )
    return coco_mask.decode(rle).astype(bool)


def load_handal(item):
    scene, frame = Path(item["scene"]), item["frame"]
    full = cv2.imread(str(scene / f"mask/{frame}_000000.png"), 0) > 127
    visible = cv2.imread(str(scene / f"mask_visib/{frame}_000000.png"), 0) > 127
    part = cv2.imread(str(scene / f"mask_parts/{frame}_000000_handle.png"), 0) > 127
    image = cv2.imread(str(scene / f"rgb/{frame}.jpg"))
    # Keypoints use the full shape, so a partly hidden utensil still gets correct points.
    utensil = {"handle": part & full, "head": full & ~part, "seen": visible}
    return image, [utensil], [], 0


def has_parts(entry, key):
    return bool(entry["handles"].get(key)) and any(
        n in ("blade", "bowl") for n, _ in entry["heads"].get(key, ())
    )


def split_parts(body, handle, head):
    """PACO outlines differ by a few pixels: every leftover pixel goes to the nearest part."""
    head = head & ~handle
    to_handle = cv2.distanceTransform((~handle).astype(np.uint8), cv2.DIST_L2, 5)
    to_head = cv2.distanceTransform((~head).astype(np.uint8), cv2.DIST_L2, 5)
    body = body | handle | head
    handle = body & (handle | (~head & (to_handle <= to_head)))
    return handle, body & ~handle


def load_paco(item, index):
    entry = index[item["photo"]]
    image = cv2.imread(str(PHOTOS / entry["file"]))
    h, w = image.shape[:2]
    utensils, unlabelled, target = [], [], None
    for key, (_, seg) in entry["objects"].items():
        body = decode(seg, h, w)
        if has_parts(entry, key):
            handle = np.any([decode(s, h, w) for s in entry["handles"][key]], axis=0)
            # PACO's spoon "tip" is usually the end of the handle: leave it out and let split_parts place it.
            head = np.any(
                [decode(s, h, w) for n, s in entry["heads"][key] if n != "tip"], axis=0
            )
            if handle.sum() >= 15 and (head & ~handle).sum() >= 15:
                handle, head = split_parts(body, handle, head)
                body = handle | head
                if key == item["object"]:
                    target = len(utensils)
                utensils.append({"handle": handle, "head": head, "seen": body})
                continue
        unlabelled.append(body)
    known = [u["seen"] for u in utensils] + list(unlabelled)
    for _, seg in entry["coco"]:
        body = decode(seg, h, w)
        if body.any() and all(
            (body & k).sum() < 0.5 * min(body.sum(), k.sum()) for k in known
        ):
            unlabelled.append(body)
    return image, utensils, unlabelled, target


# ---------------------------------------------------------------- augmentation
def augment_colours(image, rng):
    """Light, colour and camera effects only: nothing here moves a pixel, so labels stay exact."""
    original = image.astype(np.float32)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-8, 8)) % 180
    hsv[..., 1] *= rng.uniform(0.5, 1.4)
    image = cv2.cvtColor(
        np.clip(hsv, 0, [179, 255, 255]).astype(np.uint8), cv2.COLOR_HSV2BGR
    ).astype(np.float32)
    warmth = rng.uniform(-0.12, 0.12)
    image *= np.array([1 - warmth, 1, 1 + warmth], np.float32)
    image = 255 * np.clip(image / 255, 0, 1) ** rng.uniform(0.7, 1.4)
    image = (image - 127) * rng.uniform(0.75, 1.25) + 127 + rng.uniform(-25, 25)
    h, w = image.shape[:2]
    if rng.random() < 0.35:  # soft shadow across part of the crop
        angle, shift = rng.uniform(0, 2 * np.pi), rng.uniform(-0.3, 0.3)
        y, x = np.mgrid[0:h, 0:w]
        side = (
            (x / w - 0.5) * np.cos(angle) + (y / h - 0.5) * np.sin(angle) - shift
        ) * 12
        image *= (1 - rng.uniform(0.2, 0.5) / (1 + np.exp(-side)))[..., None].astype(
            np.float32
        )
    image = np.clip(image, 0, 255)
    before, after = original.std(), image.std()
    if (
        image.mean() < 55 or image.mean() > 215 or after < 0.5 * before
    ):  # too dark, too bright or washed out
        image = 0.3 * image + 0.7 * original
    image = image.astype(np.uint8)
    if rng.random() < 0.3:
        if rng.random() < 0.5:
            image = cv2.GaussianBlur(image, (3, 3), rng.uniform(0.4, 1.0))
        else:  # slight camera shake
            kernel = np.zeros((5, 5), np.float32)
            cv2.line(kernel, (0, rng.randint(0, 4)), (4, rng.randint(0, 4)), 1)
            image = cv2.filter2D(image, -1, kernel / kernel.sum())
    if rng.random() < 0.5:
        noise = np.random.default_rng(rng.randrange(1 << 30)).normal(
            0, rng.uniform(2, 9), image.shape
        )
        image = np.clip(image + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.4:
        quality = [cv2.IMWRITE_JPEG_QUALITY, rng.randint(45, 90)]
        image = cv2.imdecode(cv2.imencode(".jpg", image, quality)[1], 1)
    return image


def cover(image, mask, protect, rng):
    """Hides an unlabelled utensil under a plain rectangle, without touching labelled ones.

    A rectangle and not its outline: a flat fork shape would teach that plain plastic forks are background.
    """
    (x, y), (a, b), angle = cv2.minAreaRect(pixels(mask).astype(np.float32))
    size = 0.06 * max(image.shape[:2])
    corners = cv2.boxPoints(((x, y), (a + size, b + size), angle))
    area = (
        cv2.fillPoly(
            np.zeros(mask.shape, np.uint8), [corners.round().astype(np.int32)], 1
        )
        > 0
    )
    area &= ~(cv2.dilate(protect.astype(np.uint8), np.ones((3, 3))) > 0)
    if area.any():
        base = np.median(image[area], axis=0) + [rng.uniform(-15, 15) for _ in range(3)]
        image[area] = np.clip(base, 0, 255)
    return image


# ---------------------------------------------------------------- crops
def polygon(mask):
    """One YOLO polygon per part; separate pieces are joined with a thin line."""
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    biggest = max((cv2.contourArea(c) for c in contours), default=0)
    keep = [
        cv2.approxPolyDP(c, 0.4, True).reshape(-1, 2)
        for c in contours
        if cv2.contourArea(c) >= max(3, 0.1 * biggest)
    ]
    keep = [c for c in keep if len(c) >= 3]
    if not keep:
        return None
    if len(keep) == 1:
        return keep[0].astype(float)
    return np.concatenate(
        merge_multi_segment([c.reshape(-1).tolist() for c in keep])
    ).astype(float)


def make_crop(item, copy):
    """Returns (reason,) when the crop is rejected, otherwise its manifest row."""
    split, train = item["split"], item["split"] == "train"
    rng = random.Random(f"{SEED}-{item['name']}-{copy}")
    image, utensils, unlabelled, target = (
        load_handal(item) if item["source"] == "handal" else load_paco(item, INDEX)
    )
    if target is None:
        return ("part too small",)

    for u in utensils:
        u["points"], u["elongation"], u["share"] = (
            keypoints(u["handle"], u["head"])
            if u["handle"].any() and u["head"].any()
            else (None, 0, 0)
        )
        u["cut"] = (touches_border(u["handle"]), touches_border(u["head"]))
    me = utensils[target]
    if me["points"] is None or me["elongation"] < MIN_ELONGATION:
        return ("seen end-on",)
    if not 0.15 <= me["share"] <= 0.85:
        return ("handle or head mostly hidden",)
    if not handle_at_one_end(me["handle"], me["head"]):
        return ("handle label in the wrong place",)
    if all(me["cut"]) or (not train and any(me["cut"])):
        return ("cut by the photo border",)

    # Shrink to the size the robot sees, never enlarge.
    body = pixels(me["handle"] | me["head"])
    axis, _ = principal_axis(body)
    length = np.ptp(body @ axis)
    low, high = LENGTH if train else LENGTH_EVAL
    scale = min(1.0, np.exp(rng.uniform(np.log(low), np.log(high))) / length)
    augmented = train and copy > 0
    angle = rng.uniform(-180, 180) if augmented else 0.0
    flip = augmented and rng.random() < 0.5
    margin = rng.uniform(*MARGIN) if train else MARGIN_EVAL

    small = (
        cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if scale < 1
        else image
    )
    rotation = cv2.getRotationMatrix2D((0, 0), angle, 1.0)[:, :2]
    if flip:
        rotation = np.array([[-1, 0], [0, 1]]) @ rotation
    moved = (body * scale) @ rotation.T
    box_low, box_high = moved.min(0), moved.max(0)
    side = max(box_high - box_low) * margin
    centre = (box_low + box_high) / 2
    if train:
        centre = centre + [rng.uniform(-0.08, 0.08) * side for _ in range(2)]
    start, stop = centre - side / 2, centre + side / 2
    if angle == 0 and not flip:  # stay inside the photo, as the robot will
        start, stop = (
            np.maximum(start, 0),
            np.minimum(stop, [small.shape[1], small.shape[0]]),
        )
    w, h = (int(round(v)) for v in stop - start)
    matrix = np.column_stack((rotation, -start))

    crop = cv2.warpAffine(
        small, matrix, (w, h), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114)
    )

    def warp(mask):
        mask = mask.astype(np.float32)
        if scale < 1:
            mask = cv2.resize(
                mask, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_AREA
            )
        return cv2.warpAffine(mask, matrix, (w, h), flags=cv2.INTER_LINEAR) >= 0.45

    labels, truth = [], ""
    labelled = np.zeros((h, w), bool)
    for i, u in enumerate(utensils):
        seen = warp(u["seen"])
        if i != target and seen.sum() < 0.4 * u["seen"].sum() * scale**2:
            continue
        if seen.sum() < 12 or u["points"] is None:
            if i == target:
                return ("too small",)
            continue
        labelled |= seen
        if i == target and not train:
            points = (u["points"] * scale) @ matrix[:, :2].T + matrix[:, 2]
            if ((points >= 0) & (points < [w, h])).all():
                truth = " ".join(f"{v:.2f}" for v in points.reshape(-1))
        handle = warp(u["handle"]) & seen
        for cls, mask in ((0, handle), (1, seen & ~handle)):
            outline = polygon(mask)
            if outline is not None:
                labels.append([cls, *(np.clip(outline / [w, h], 0, 1).reshape(-1))])

    for mask in unlabelled:
        seen = warp(mask)
        if (
            seen.sum() < 0.3 * mask.sum() * scale**2
            or max(np.ptp(pixels(mask), 0)) * scale < 0.25 * length * scale
        ):
            continue
        if not train:
            return ("unlabelled utensil beside it",)
        if (cv2.dilate(seen.astype(np.uint8), np.ones((3, 3))) > 0)[
            labelled
        ].mean() > 0.15:
            return ("unlabelled utensil on top",)
        crop = cover(crop, seen, labelled, rng)
    if augmented:
        crop = augment_colours(crop, rng)

    name = f"{item['name']}_{copy}"
    cv2.imwrite(
        str(DATASET / f"images/{split}/{name}.jpg"),
        crop,
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )
    text = "\n".join(
        " ".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in r)
        for r in labels
    )
    (DATASET / f"labels/{split}/{name}.txt").write_text(text + "\n")
    return {
        "name": name,
        "split": split,
        "type": item["type"],
        "source": item["source"],
        "place": item["place"],
        "object": item["object"],
        "augmented": int(augmented),
        "points": truth,
    }


# ---------------------------------------------------------------- choosing the photos
def handal_items():
    items = []
    for scene in sorted(HANDAL.glob("t*/*")):
        obj, number = scene.name[:3], scene.name[4:]
        place = f"{GROUP[obj]}{number}"
        if obj in TEST_OBJECTS:
            split = "test" if place in TEST_PLACES else None
        else:
            split = (
                "val"
                if place in VAL_PLACES
                else None
                if place in TEST_PLACES
                else "train"
            )
        if split is None:
            continue
        info, pose = (
            json.loads((scene / f).read_text())
            for f in ("scene_gt_info.json", "scene_gt.json")
        )
        for frame in sorted(pose, key=int):
            r = np.array(pose[frame][0]["cam_R_m2c"]).reshape(3, 3)
            t = np.array(pose[frame][0]["cam_t_m2c"])
            elevation = np.degrees(
                np.arcsin(min(1, abs(r[:, 1] @ t / np.linalg.norm(t))))
            )
            if info[frame][0]["visib_fract"] < MIN_VISIBLE or elevation < MIN_ELEVATION:
                continue
            items.append(
                {
                    "source": "handal",
                    "type": "fork" if obj in FORKS else "spoon",
                    "split": split,
                    "place": place,
                    "object": obj,
                    "scene": str(scene),
                    "frame": f"{int(frame):06d}",
                    "name": f"handal_{scene.name}_{int(frame):06d}",
                }
            )
    return items


def paco_items():
    items, rng = [], random.Random(SEED)
    photos = sorted(INDEX)
    rng.shuffle(photos)
    for i, photo in enumerate(photos):
        # Validation and test reject more crops, so they start with a larger share of the photos.
        part = i / len(photos)
        split = "train" if part < 0.54 else "val" if part < 0.77 else "test"
        entry = INDEX[photo]
        for key, (kind, seg) in entry["objects"].items():
            if has_parts(entry, key):
                box = pixels(decode(seg, entry["h"], entry["w"]))
                if len(box) and max(np.ptp(box, 0)) >= 60:
                    items.append(
                        {
                            "source": "paco",
                            "type": kind,
                            "split": split,
                            "place": photo,
                            "object": key,
                            "photo": photo,
                            "name": f"paco_{kind}_{photo}_{key}",
                        }
                    )
    return items


def spread(items, rng):
    """Orders HANDAL frames so that any first N are spread evenly over utensils, places and time."""
    scenes = collections.defaultdict(list)
    for item in items:
        scenes[item["scene"]].append(item)
    ranked = []
    for frames in scenes.values():
        # Van der Corput order: first, middle, quarters...
        order = sorted(range(len(frames)), key=lambda i: int(f"{i:012b}"[::-1], 2))
        ranked += [(rank, rng.random(), frames[i]) for rank, i in enumerate(order)]
    by_object = collections.defaultdict(list)
    for _, _, item in sorted(ranked, key=lambda r: r[:2]):
        by_object[item["object"]].append(item)
    result = []
    while any(by_object.values()):
        result += [queue.pop(0) for queue in by_object.values() if queue]
    return result


def run(job):
    return job[0], make_crop(*job)


INDEX = pickle.loads((DATA / "paco_index.pkl").read_bytes())


def main():
    shutil.rmtree(DATASET, ignore_errors=True)
    for split in PER_TYPE:
        for folder in ("images", "labels"):
            (DATASET / folder / split).mkdir(parents=True)

    rng = random.Random(SEED)
    pools = collections.defaultdict(list)
    for item in handal_items() + paco_items():
        pools[item["split"], item["type"], item["source"]].append(item)
    rejected, rows = collections.Counter(), []
    with Pool(os.cpu_count()) as pool:
        for split, quota in PER_TYPE.items():
            for kind in ("knife", "spoon", "fork"):
                done = 0
                # Spoons: up to half from PACO, the rest from HANDAL.
                for source, limit in (
                    ("paco", quota if kind == "knife" else quota // 2),
                    ("handal", quota),
                ):
                    queue = pools[split, kind, source]
                    queue = spread(queue, rng) if source == "handal" else queue
                    while queue and done < limit:
                        batch, queue = queue[: limit - done], queue[limit - done :]
                        for item, row in pool.imap(
                            run, [(i, 0) for i in batch], chunksize=4
                        ):
                            if isinstance(row, tuple):
                                rejected[source, row[0]] += 1
                                continue
                            done += 1
                            rows.append(row)
                print(f"{split:5s} {kind:5s} {done}/{quota}", flush=True)
        accepted = {r["name"] for r in rows if r["split"] == "train"}
        chosen = [i for q in pools.values() for i in q if f"{i['name']}_0" in accepted]
        extra = [(i, c) for i in chosen for c in range(1, COPIES)]
        rows += [
            row
            for _, row in pool.imap(run, extra, chunksize=4)
            if isinstance(row, dict)
        ]

    rows.sort(key=lambda r: (r["split"], r["name"]))
    with open(DATASET / "manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (DATASET / "data.yaml").write_text(
        f"path: {DATASET}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: handle\n  1: head\n"
    )

    print("\nRejected crops:")
    for (source, reason), n in rejected.most_common():
        print(f"  {source:6s} {reason}: {n}")
    print("\nImages (plain + augmented):")
    table = collections.Counter(
        (r["split"], r["type"], r["source"], r["augmented"]) for r in rows
    )
    for key, n in sorted(table.items()):
        print("  ", *key, n)


if __name__ == "__main__":
    main()
