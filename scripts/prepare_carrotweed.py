"""Convert the Carrot-Weed dataset (Lameski et al. 2017) for use as foreign soil and D-real.  [NEW 2026-10-18]

Carrot-Weed is a second carrot field (Negotino, North Macedonia), recorded with a different
camera, soil and light from CWFID. It has pixel masks (Weed_Plant_Masks: 0 soil, 1 weed,
2 carrot) but no per-plant outlines, so boxes are built from connected regions of each class
(after a small dilation to join leaves of one plant). These boxes are approximate; this is
stated in the report.

Images are scaled from 3264x2448 to 1296x972, close to CWFID's 1296x966.
The 39 images are split once (seed 0) into three disjoint groups:
    donor (9)  : only their soil is used, to build test domain D1 (never used for training)
    pool  (15) : labelled images a "new field" offers for fine-tuning (label-efficiency curve)
    test  (15) : D-real, never trained on, never used for compositing

Usage:
    python prepare_carrotweed.py --src rgbweeddetection --out carrotweed
"""

import argparse
import random
from pathlib import Path

import cv2
import numpy as np

from common import draw_boxes, to_yolo, write_dataset, write_labels

SIZE = (1296, 972)
CLASS_OF_VALUE = {2: 0, 1: 1}  # mask value -> YOLO class (crop, weed)


def instances(cls_mask, join_px=9, min_area=200):
    """Connected regions of one class -> list of boxes (x0, y0, x1, y1) in pixels."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (join_px, join_px))
    joined = cv2.dilate(cls_mask.astype(np.uint8), k)
    n, lab = cv2.connectedComponents(joined)
    boxes = []
    for i in range(1, n):
        part = (lab == i) & cls_mask
        if part.sum() < min_area:
            continue
        ys, xs = np.nonzero(part)
        boxes.append((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    return boxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="cloned github.com/lameski/rgbweeddetection")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = args.out
    for d in ("images", "labels", "masks", "preview"):
        (out / d).mkdir(parents=True, exist_ok=True)

    names = sorted(p.stem for p in (args.src / "Images").glob("*.JPG"))
    counts = {0: 0, 1: 0}
    for i, name in enumerate(names):
        img = cv2.imread(str(args.src / "Images" / f"{name}.JPG"))
        sem = cv2.imread(str(args.src / "Weed_Plant_Masks" / f"{name}_mask.png"), cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA)
        sem = cv2.resize(sem, SIZE, interpolation=cv2.INTER_NEAREST)
        w, h = SIZE
        labels = []
        for value, cls in CLASS_OF_VALUE.items():
            for box in instances(sem == value):
                labels.append(to_yolo(cls, *box, w, h))
                counts[cls] += 1
        cv2.imwrite(str(out / "images" / f"{name}.png"), img)
        # same convention as CWFID masks: 0 = plant, 255 = soil
        cv2.imwrite(str(out / "masks" / f"{name}.png"), np.where(sem > 0, 0, 255).astype(np.uint8))
        write_labels(out / "labels" / f"{name}.txt", labels)
        if i < 4:
            cv2.imwrite(str(out / "preview" / f"{name}.jpg"), draw_boxes(img, labels))

    rng = random.Random(args.seed)
    order = names[:]
    rng.shuffle(order)
    groups = {"donor": sorted(order[:9]), "pool": sorted(order[9:24]), "test": sorted(order[24:])}
    for g, ids in groups.items():
        (out / f"{g}_ids.txt").write_text("\n".join(ids) + "\n")
    write_dataset(out, {"test": [out / "images" / f"{n}.png" for n in groups["test"]]})
    print(f"{len(names)} images, {counts[0]} crop boxes, {counts[1]} weed boxes")
    print({g: len(v) for g, v in groups.items()}, "->", out / "data.yaml")


if __name__ == "__main__":
    main()
