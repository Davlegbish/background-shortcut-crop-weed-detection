"""Build the four training sets (C1-C4) with the same image budget.  [NEW 2026-10-18]

Every condition gets V variants of each of the 33 training images (default V=5, so 165
images), and every model is then trained with the same schedule and the standard
Ultralytics augmentation on top. Variant 0 is always the untouched original.

    C1 baseline       all V variants are the original image
    C2 photometric    variants 1..V-1: colour jitter, CLAHE, synthetic shadow
    C3 background     variants 1..V-1: plants composited onto randomised soil
    C4 combined       variants 1..V-1: C3 then C2

Background randomisation (C3) only uses CWFID *training* images as the soil source, so no
test image and no Carrot-Weed soil is ever seen in training. Soil is synthesised from real
soil blocks of a random training image, then strongly recoloured (lightness, colour cast,
saturation, contrast, blur) so soil appearance predicts nothing. Compositing artefacts are
reduced as in proposal section 5.6: feathered edges, a soft contact shadow, plant brightness
partly matched to the new soil, and half of the plants moved to a random place (and possibly
flipped) to break the row-position cue.

Usage:
    python build_train_sets.py --cwfid cwfid --out trainsets
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from common import (composite, cwfid_class_map, cwfid_instances, cwfid_plant_mask, feather, mask_to_box, quilt_soil,
                    read_split, to_yolo, write_dataset, write_labels, read_labels)

CONDITIONS = ("C1", "C2", "C3", "C4")


# ----------------------------------------------------------------------------- C2

def photometric(img, rng):
    """Appearance change only: scene layout and texture stay the same."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-10, 10)) % 180
    hsv[..., 1] *= rng.uniform(0.6, 1.4)
    hsv[..., 2] *= rng.uniform(0.6, 1.4)
    out = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    if rng.random() < 0.5:  # CLAHE on lightness
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(clipLimit=rng.uniform(1.5, 4.0), tileGridSize=(8, 8))
        lab[..., 0] = clahe.apply(lab[..., 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    if rng.random() < 0.5:  # synthetic cast shadow: a soft dark polygon
        h, w = out.shape[:2]
        pts = np.stack([rng.uniform(-0.2, 1.2, 5) * w, rng.uniform(-0.2, 1.2, 5) * h], 1).astype(np.int32)
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [cv2.convexHull(pts)], 255)
        m = cv2.GaussianBlur(m, (0, 0), rng.uniform(5, 40)).astype(np.float32)[..., None] / 255
        out = np.clip(out * (1 - m * rng.uniform(0.3, 0.6)), 0, 255).astype(np.uint8)
    return out


# ----------------------------------------------------------------------------- C3

def random_soil(soil_sources, shape, rng):
    """A new soil: real texture from a random training image, then randomly recoloured."""
    img, mask = soil_sources[int(rng.integers(len(soil_sources)))]
    soil = quilt_soil(img, mask, shape, rng, block=int(rng.integers(64, 160)))
    lab = cv2.cvtColor(soil, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0]
    lab[..., 0] = np.clip((L - L.mean()) * rng.uniform(0.6, 1.8) + rng.uniform(50, 200), 0, 255)  # dark..light, contrast
    lab[..., 1] += rng.uniform(-6, 18)   # green .. red cast (soils are rarely green)
    lab[..., 2] += rng.uniform(-10, 30)  # blue .. yellow/brown cast
    sat = rng.uniform(0.6, 2.0)          # grey .. rich colour
    lab[..., 1:] = (lab[..., 1:] - 128) * sat + 128
    soil = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    if rng.random() < 0.3:  # wet/smooth vs dry/sharp
        soil = cv2.GaussianBlur(soil, (0, 0), rng.uniform(0.5, 2.0))
    return soil


def match_brightness(plant_img, soil, strength):
    """Move the plant's overall lightness part of the way toward the new soil's lighting."""
    a = cv2.cvtColor(plant_img, cv2.COLOR_BGR2LAB).astype(np.float32)
    ratio = (cv2.cvtColor(soil, cv2.COLOR_BGR2LAB)[..., 0].mean() + 1) / (a[..., 0].mean() + 1)
    a[..., 0] *= 1 + (np.clip(ratio, 0.5, 2.0) - 1) * strength
    return cv2.cvtColor(np.clip(a, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def background_randomise(img, plant_mask, class_map, instances, soil_sources, rng, move_p=0.5):
    """Composite the image's plants onto a new soil. Returns (image, YOLO labels)."""
    h, w = img.shape[:2]
    soil = random_soil(soil_sources, img.shape, rng)
    lit = match_brightness(img, soil, rng.uniform(0.2, 0.6))
    canvas_img = np.zeros_like(img)
    canvas_mask = np.zeros((h, w), bool)
    labels = []
    claimed = np.zeros((h, w), bool)
    for cls, poly in instances:
        pix = poly & (class_map == cls)  # only this plant's class, not overlapping neighbours
        claimed |= poly
        if pix.sum() < 20:
            continue
        x0, y0, x1, y1 = mask_to_box(poly)
        dx = dy = 0
        flip = False
        if rng.random() < move_p:
            dx = int(rng.integers(-x0, w - x1 + 1))
            dy = int(rng.integers(-y0, h - y1 + 1))
            flip = rng.random() < 0.5
        crop_m = pix[y0:y1, x0:x1]
        crop_i = lit[y0:y1, x0:x1]
        if flip:
            crop_m, crop_i = crop_m[:, ::-1], crop_i[:, ::-1]
        ys, xs = slice(y0 + dy, y1 + dy), slice(x0 + dx, x1 + dx)
        canvas_img[ys, xs][crop_m] = crop_i[crop_m]
        canvas_mask[ys, xs] |= crop_m
        labels.append(to_yolo(cls, x0 + dx, y0 + dy, x1 + dx, y1 + dy, w, h))
    # vegetation outside every polygon (unlabelled specks) stays where it was
    rest = plant_mask & ~claimed
    canvas_img[rest] = lit[rest]
    canvas_mask |= rest
    # soft contact shadow under the plants, then the plants with feathered edges
    shadow = cv2.GaussianBlur(canvas_mask.astype(np.float32), (0, 0), 6)[..., None]
    soil = np.clip(soil * (1 - shadow * rng.uniform(0.1, 0.35)), 0, 255).astype(np.uint8)
    return composite(canvas_img, soil, feather(canvas_mask, rng.uniform(0.8, 2.0))), labels


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cwfid", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--variants", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    args = ap.parse_args()

    train_ids = read_split(args.cwfid, "train")
    val_imgs = [args.cwfid / "images" / f"{i:03d}.png" for i in read_split(args.cwfid, "val")]
    data = {}
    for idx in train_ids:
        img = cv2.imread(str(args.cwfid / "images" / f"{idx:03d}.png"))
        mask = cwfid_plant_mask(args.cwfid, idx)
        data[idx] = (img, mask, cwfid_class_map(args.cwfid, idx), cwfid_instances(args.cwfid, idx, img.shape),
                     read_labels(args.cwfid / "labels" / f"{idx:03d}.txt"))
    soil_sources = [(d[0], d[1]) for d in data.values()]

    for cond in args.conditions:
        rng = np.random.default_rng(args.seed + CONDITIONS.index(cond) * 1000)
        root = args.out / cond
        (root / "images").mkdir(parents=True, exist_ok=True)
        paths = []
        for idx, (img, mask, cmap, inst, labels) in data.items():
            for v in range(args.variants):
                out_img, out_lab = img, labels
                if v > 0 and cond in ("C3", "C4"):
                    out_img, out_lab = background_randomise(img, mask, cmap, inst, soil_sources, rng)
                if v > 0 and cond in ("C2", "C4"):
                    out_img = photometric(out_img, rng)
                p = root / "images" / f"{idx:03d}_v{v}.jpg"
                cv2.imwrite(str(p), out_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                write_labels(root / "labels" / f"{idx:03d}_v{v}.txt", out_lab)
                paths.append(p)
        write_dataset(root, {"train": paths, "val": val_imgs})
        print(f"{cond}: {len(paths)} training images -> {root / 'data.yaml'}")

        prev = args.out / "preview"
        prev.mkdir(exist_ok=True)
        idx = train_ids[0]
        tiles = [cv2.resize(cv2.imread(str(root / "images" / f"{idx:03d}_v{v}.jpg")), (432, 322))
                 for v in range(min(args.variants, 4))]
        cv2.imwrite(str(prev / f"{cond}.jpg"), np.hstack(tiles))


if __name__ == "__main__":
    main()
