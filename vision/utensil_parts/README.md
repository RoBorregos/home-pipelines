# Utensil Parts Training

Self-contained training pipeline for `utensil_parts`, the model that separates the
`handle` and the `head` of a utensil. Produces the `utensil_parts.pt` file that the
`/vision/object_axis` service (in the `home2` repo, at
`vision/packages/object_detector_2d/scripts/detectors/utensil_parts.py`) loads at runtime
from `<home2>/docker/vision/trt_cache/`.

The robot's detector finds the utensil, this model runs on a crop around it, and the service
returns where to grasp it and which way it points.

| | |
| --- | --- |
| Base model | YOLO26n-seg (Ultralytics 8.4.19) |
| Classes | `handle`, `head` |
| Input | 320x320 |
| Size | 2.7 M parameters, 6.5 MB |

## One-command quickstart

Download HANDAL by hand first (see below). Then, from the repo root:

```bash
export UTENSIL_WEIGHTS_DIR=<home2>/docker/vision/trt_cache
./vision/utensil_parts/run.sh
```

That runs:

1. `setup.sh`: creates `.venv/`, installs the pinned dependencies and downloads PACO and COCO
   into `.data/`.
2. `prepare_dataset.py`: builds the YOLO dataset in `.data/dataset/`.
3. `train.py`: trains the model into `.data/runs/utensil_parts/`.
4. `evaluate.py`: measures the grasps on the test photos.
5. `integrate.sh`: copies the weights to `$UTENSIL_WEIGHTS_DIR`, keeping the previous ones as
   `utensil_parts.pt.bak`.

`setup.sh` skips what it already downloaded. `prepare_dataset.py` and `train.py` start again and
replace their previous output.

## Requirements

- `python3.10`, `python3.11` or `python3.12` on `PATH`.
- An NVIDIA GPU with 8 GB. Training took 1.8 hours on a laptop RTX 4060.
- About 15 GB of free disk, including the HANDAL zip.

## Datasets

| Dataset | Used for | Size | Download |
| --- | --- | --- | --- |
| HANDAL, `utensils` | Spoons and forks | 4.2 GB | By hand |
| PACO-LVIS labels | Handles and heads of knives and spoons | 0.13 GB | `download_data.py` |
| COCO 2017 labels | Finding utensils PACO did not label | 0.25 GB | `download_data.py` |
| COCO 2017 photos | The 2,376 photos PACO uses | 0.4 GB | `download_data.py` |

For HANDAL, download `handal_dataset_utensils_no_depth.zip` from the Google Drive folder linked
in the [HANDAL repo](https://github.com/NVlabs/HANDAL) and extract it so that this folder exists:

```
vision/utensil_parts/.data/handal_dataset_utensils/
```

HANDAL is licensed [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
(non-commercial). Check the dataset licenses before sharing the weights outside the team.

### How the dataset is built

| | Forks | Spoons | Knives | Total |
| --- | --- | --- | --- | --- |
| Train | 1,200 | 1,200 | 1,022 | 3,422 (6,836 with augmented copies) |
| Validation | 257 | 257 | 181 | 695 |
| Test | 257 | 257 | 197 | 711 |

- Each image is a crop around one utensil, at the size the robot sees it.
- HANDAL is split by location, so no background is in two sets. Three utensils are only in test.
- Only the training set is augmented: rotation, mirror, colour, light, shadow, blur and noise.
- Utensils without labels are covered in training, and those crops are dropped from validation
  and test.

The result is always the same for the same downloads (`SEED` in `prepare_dataset.py`).

## Iterating on the model

```bash
cd vision/utensil_parts
source .venv/bin/activate
python train.py --epochs 1 --name quick_test    # check that everything works
python train.py                                 # full training
python train.py --resume                        # continue after an interruption
python evaluate.py --weights .data/runs/utensil_parts/weights/best.pt
```

The curves are in `.data/runs/<name>/results.png`. Lower `--batch` if the GPU runs out of memory.

If you change `CONF`, `IMGSZ` or how the points are computed in `evaluate.py`, change them in
`home2` too (`registry.py` and `utensil_parts.py`).

## Results

`evaluate.py` on the test photos. A good grasp has the correct handle end, within 15° and within
15% of the utensil length:

| | Photos | Good | Wrong | No answer |
| --- | --- | --- | --- | --- |
| Forks (HANDAL) | 257 | 98.1% | 0.0% | 1.9% |
| Spoons (HANDAL) | 129 | 98.4% | 0.8% | 0.8% |
| Spoons (PACO, cluttered photos) | 128 | 64.1% | 7.0% | 28.9% |
| Knives (PACO, cluttered photos) | 197 | 50.8% | 18.8% | 30.5% |

On the robot, with one spoon on a clear table, the points were correct in 10/10 positions. The
tests are in [home2 PR #1564](https://github.com/RoBorregos/home2/pull/1564).

### Known limits

- Not reliable for knives. They only come from PACO, where they are small or partly hidden.
- The HANDAL test set has only 2 forks and 1 spoon.
- Strong reflections on the head can hide it in some images.

## Verifying the trained model

After `integrate.sh`, start vision in `home2`. The first start builds the TensorRT engine, which
takes about 10 minutes on the Orin. Then, with a spoon in view:

```bash
ros2 service call /vision/object_axis frida_interfaces/srv/ObjectAxis "{label: 'spoon'}"
```

If you train on a different machine than the robot, copy `best.pt` to the robot's
`docker/vision/trt_cache/utensil_parts.pt` and delete `utensil_parts.engine` there. Never copy
`.engine` files between machines.

## Rolling back

```bash
cd <home2>/docker/vision/trt_cache
mv utensil_parts.pt.bak utensil_parts.pt
rm -f utensil_parts.engine
```

## Directory layout

```
vision/utensil_parts/
├── README.md            # this file
├── requirements.txt     # pinned dependencies
├── run.sh               # setup + dataset + training + evaluation + integrate
├── setup.sh             # venv, dependencies and downloads
├── download_data.py     # PACO and COCO downloader (invoked by setup.sh)
├── prepare_dataset.py   # crops, labels, split and augmentation
├── train.py             # YOLO26n-seg training
├── evaluate.py          # grasp accuracy on the test photos
├── integrate.sh         # copies the weights into home2 (with .bak)
├── .venv/               # created by setup.sh (gitignored)
└── .data/               # datasets and training output (gitignored)
    ├── handal_dataset_utensils/    # downloaded by hand
    ├── paco_images/
    ├── dataset/
    └── runs/utensil_parts/weights/best.pt
```
