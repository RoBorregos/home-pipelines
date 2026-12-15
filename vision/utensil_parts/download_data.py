#!/usr/bin/env python3
"""Downloads the PACO part labels, the COCO labels and the photos they need into .data/.

HANDAL is on Google Drive and has to be downloaded by hand (see README.md). Files that
already exist are skipped, so it is safe to re-run.
"""

import collections
import hashlib
import json
import pickle
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATA = Path(__file__).resolve().parent / ".data"
PACO_ZIP, COCO_ZIP = DATA / "paco_lvis_v1.zip", DATA / "annotations_trainval2017.zip"
PHOTOS, INDEX = DATA / "paco_images", DATA / "paco_index.pkl"
HANDAL = DATA / "handal_dataset_utensils"

COCO_URL = "http://images.cocodataset.org"
ARCHIVES = {
    PACO_ZIP: (
        "https://dl.fbaipublicfiles.com/paco/annotations/paco_lvis_v1.zip",
        "02ac4edb22c251e07853e6231d69aec3fad0a180f03de2f8c880650322debc80",
    ),
    COCO_ZIP: (
        f"{COCO_URL}/annotations/annotations_trainval2017.zip",
        "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268",
    ),
}
MIN_LENGTH = 60  # longest side of the utensil in pixels


def fetch(url: str, path: Path, sha256: str | None = None) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            data = urllib.request.urlopen(url, timeout=60).read()
            if sha256 and hashlib.sha256(data).hexdigest() != sha256:
                raise OSError("wrong checksum")
            if path.suffix == ".jpg" and data[-2:] != b"\xff\xd9":
                raise OSError("incomplete photo")
            break
        except OSError:
            if attempt == 3:
                raise
            time.sleep(1 + attempt)
    partial = path.with_suffix(path.suffix + ".part")
    partial.write_bytes(data)
    partial.rename(path)


def build_index() -> dict:
    """Knife and spoon labels of the PACO photos with at least one usable utensil.

    Also keeps COCO's fork, knife and spoon masks: they reveal utensils PACO did not label.
    """
    index = {}
    with zipfile.ZipFile(PACO_ZIP) as z:
        for split in ("val", "test", "train"):
            data = json.loads(z.read(f"paco_lvis_v1_{split}.json"))
            names = {c["id"]: c["name"] for c in data["categories"]}
            images = {i["id"]: i for i in data["images"]}
            for a in data["annotations"]:
                name = names[a["category_id"]]
                if name.split(":")[0] not in ("knife", "spoon"):
                    continue
                image = images[a["image_id"]]
                entry = index.setdefault(
                    Path(image["file_name"]).stem,
                    {
                        "file": image["file_name"],
                        "w": image["width"],
                        "h": image["height"],
                        "objects": {},
                        "sizes": {},
                        "handles": collections.defaultdict(list),
                        "heads": collections.defaultdict(list),
                        "coco": [],
                    },
                )
                if ":" not in name:
                    entry["objects"][a["id"]] = (name, a["segmentation"])
                    entry["sizes"][a["id"]] = max(a["bbox"][2:])
                elif name.endswith(":handle"):
                    entry["handles"][a["obj_ann_id"]].append(a["segmentation"])
                else:  # blade, bowl, neck or tip
                    entry["heads"][a["obj_ann_id"]].append(
                        (name.split(":")[1], a["segmentation"])
                    )
            del data

    def usable(entry, key):
        parts = {part for part, _ in entry["heads"].get(key, ())}
        return (
            entry["sizes"][key] >= MIN_LENGTH
            and key in entry["handles"]
            and bool(parts & {"blade", "bowl"})
        )

    index = {
        photo: entry
        for photo, entry in index.items()
        if any(usable(entry, key) for key in entry["objects"])
    }

    with zipfile.ZipFile(COCO_ZIP) as z:
        for split in ("train", "val"):
            data = json.loads(z.read(f"annotations/instances_{split}2017.json"))
            names = {c["id"]: c["name"] for c in data["categories"]}
            for a in data["annotations"]:
                photo, name = f"{a['image_id']:012d}", names[a["category_id"]]
                if photo in index and name in ("fork", "knife", "spoon"):
                    index[photo]["coco"].append((name, a["segmentation"]))
            del data
    return index


def main() -> int:
    for path, (url, sha256) in ARCHIVES.items():
        print(f"[data] {path.name}", flush=True)
        fetch(url, path, sha256)

    if not INDEX.exists():
        print("[data] reading the PACO and COCO labels", flush=True)
        INDEX.write_bytes(pickle.dumps(build_index()))
    index = pickle.loads(INDEX.read_bytes())

    print(f"[data] {len(index)} PACO photos", flush=True)
    files = [entry["file"] for entry in index.values()]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda f: fetch(f"{COCO_URL}/{f}", PHOTOS / f), files))

    if not HANDAL.is_dir():
        print(f"ERROR: HANDAL is missing at {HANDAL}, see README.md", file=sys.stderr)
        return 1
    print("[data] all datasets ready")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
