"""Shared helpers for the soil shortcut experiments.  [NEW 2026-10-18]

Conventions used by every script:
    images are BGR uint8 (OpenCV), plant masks are bool arrays (True = plant pixel),
    YOLO labels are lists of (cls, xc, yc, w, h) normalised to 0..1.
"""

from pathlib import Path

import cv2
import numpy as np
import yaml

CLASSES = {"crop": 0, "weed": 1}
NAMES = {v: k for k, v in CLASSES.items()}


# ----------------------------------------------------------------------------- files

def read_labels(path):
    """YOLO label file -> list of (cls, xc, yc, w, h). Missing file = no objects."""
    path = Path(path)
    if not path.exists():
        return []
    out = []
    for line in path.read_text().split("\n"):
        if line.strip():
            c, *box = line.split()
            out.append((int(c), *map(float, box)))
    return out


def write_labels(path, labels):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{c} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n" for c, xc, yc, w, h in labels))


def write_dataset(root, splits):
    """Write <root>/<split>.txt image lists and <root>/data.yaml. splits = {name: [image paths]}."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for name, paths in splits.items():
        (root / f"{name}.txt").write_text("".join(f"{Path(p).resolve().as_posix()}\n" for p in paths))
    cfg = {"path": root.resolve().as_posix(), "names": NAMES}
    for name in splits:
        cfg[name] = f"{name}.txt"
    # Ultralytics needs train and val keys even when a dataset is only used for testing
    cfg.setdefault("train", cfg.get("test", cfg.get("val")))
    cfg.setdefault("val", cfg.get("test", cfg["train"]))
    (root / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    return root / "data.yaml"


def label_path(img_path):
    """images/x.png -> labels/x.txt (the Ultralytics rule)."""
    p = Path(img_path)
    return p.parent.parent / "labels" / f"{p.stem}.txt"


# ----------------------------------------------------------------------------- CWFID

def cwfid_plant_mask(cwfid, idx):
    """CWFID vegetation mask: 0 = plant, 255 = soil in the file."""
    m = cv2.imread(str(Path(cwfid) / "masks" / f"{idx:03d}.png"), cv2.IMREAD_GRAYSCALE)
    return m == 0


def cwfid_instances(cwfid, idx, shape):
    """One entry per annotated plant: (cls, polygon mask). Single-point plants are skipped."""
    ann = yaml.safe_load((Path(cwfid) / "annotations" / f"{idx:03d}_annotation.yaml").read_text())
    out = []
    for plant in ann.get("annotation") or []:
        xs, ys = plant["points"]["x"], plant["points"]["y"]
        if not isinstance(xs, list) or len(xs) < 3:
            continue
        poly = np.round(np.stack([xs, ys], 1)).astype(np.int32)
        m = np.zeros(shape[:2], np.uint8)
        cv2.fillPoly(m, [poly], 1)
        out.append((CLASSES[plant["type"]], m.astype(bool)))
    return out


def cwfid_class_map(cwfid, idx):
    """Per-pixel class from the annotation image: -1 soil, 0 crop (green), 1 weed (red)."""
    a = cv2.imread(str(Path(cwfid) / "annotations" / f"{idx:03d}_annotation.png"))
    cmap = np.full(a.shape[:2], -1, np.int8)
    cmap[a[..., 1] > 127] = CLASSES["crop"]
    cmap[a[..., 2] > 127] = CLASSES["weed"]
    return cmap


def read_split(cwfid, name):
    """Image ids listed in cwfid/<name>.txt (written by convert_cwfid.py)."""
    lines = [l for l in (Path(cwfid) / f"{name}.txt").read_text().splitlines() if l.strip()]
    return [int(Path(l).stem) for l in lines]


# ----------------------------------------------------------------------------- image ops

def quilt_soil(img, plant_mask, shape, rng, block=96, overlap=32, margin=11):
    """Synthesise a plant-free soil image of `shape` from real soil blocks of `img`.

    Blocks that contain no plant pixels (after a safety margin) are sampled at random,
    randomly flipped, and blended with soft overlaps. Unlike inpainting, every output
    pixel is real soil texture, so the fill does not create a smooth, blurry signature.
    """
    k = np.ones((margin, margin), np.uint8)
    bad = cv2.dilate(plant_mask.astype(np.uint8), k)
    ii = cv2.integral(bad)
    H, W = bad.shape
    b = block
    for _ in range(4):  # shrink the block if the soil is too crowded with plants
        sums = ii[b:, b:] - ii[:-b, b:] - ii[b:, :-b] + ii[:-b, :-b]
        ys, xs = np.nonzero(sums[: H - b + 1, : W - b + 1] == 0)
        if len(ys) >= 20:
            break
        b = int(b * 0.7)
    if len(ys) == 0:
        raise ValueError("no plant-free soil block found")
    step = b - overlap
    h, w = shape[:2]
    acc = np.zeros((h + b, w + b, 3), np.float32)
    wsum = np.zeros((h + b, w + b, 1), np.float32)
    ramp = np.minimum(np.arange(b) + 1, np.arange(b)[::-1] + 1).astype(np.float32)
    weight = np.minimum(np.minimum.outer(ramp, ramp), overlap)[..., None] + 1e-3
    for y in range(0, h, step):
        for x in range(0, w, step):
            i = int(rng.integers(len(ys)))
            patch = img[ys[i]:ys[i] + b, xs[i]:xs[i] + b].astype(np.float32)
            if rng.random() < 0.5:
                patch = patch[:, ::-1]
            if rng.random() < 0.5:
                patch = patch[::-1]
            acc[y:y + b, x:x + b] += patch * weight
            wsum[y:y + b, x:x + b] += weight
    return np.clip(acc[:h, :w] / wsum[:h, :w], 0, 255).astype(np.uint8)


def fill_plants(img, plant_mask, rng, margin=11):
    """Remove plants: replace (dilated) plant pixels with synthesised soil from the same image."""
    k = np.ones((margin, margin), np.uint8)
    hole = cv2.dilate(plant_mask.astype(np.uint8), k).astype(bool)
    soil = quilt_soil(img, plant_mask, img.shape, rng, margin=margin)
    return composite(soil, img, feather(hole, 2.0))


def feather(mask, sigma=1.5):
    """Bool mask -> soft alpha in 0..1, so pasted plants have no hard edge."""
    a = mask.astype(np.float32)
    if sigma > 0:
        a = cv2.GaussianBlur(a, (0, 0), sigma)
    return np.clip(a, 0, 1)[..., None]


def composite(fg, bg, alpha):
    return np.clip(fg.astype(np.float32) * alpha + bg.astype(np.float32) * (1 - alpha), 0, 255).astype(np.uint8)


def fit_plate(plate, shape, rng=None):
    """Random crop of a soil plate to `shape`, resizing first if the plate is too small."""
    h, w = shape[:2]
    ph, pw = plate.shape[:2]
    s = max(h / ph, w / pw)
    if s > 1:
        plate = cv2.resize(plate, (int(np.ceil(pw * s)), int(np.ceil(ph * s))))
        ph, pw = plate.shape[:2]
    rng = rng or np.random.default_rng(0)
    y = int(rng.integers(0, ph - h + 1))
    x = int(rng.integers(0, pw - w + 1))
    return plate[y:y + h, x:x + w].copy()


def exg_mask(img):
    """Automatic vegetation mask from the Excess Green index (2g - r - b), Otsu threshold.

    Used to estimate leakage where no hand-made mask exists.
    """
    f = img.astype(np.float32)
    s = f.sum(2) + 1e-6
    b, g, r = f[..., 0] / s, f[..., 1] / s, f[..., 2] / s
    exg = 2 * g - r - b
    e8 = cv2.normalize(exg, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, m = cv2.threshold(e8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return m > 0


def soil_histogram(img, soil_mask=None, bins=(16, 16, 16)):
    """Normalised Lab colour histogram of the soil pixels, for ranking how far a soil is from CWFID."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    m = None if soil_mask is None else soil_mask.astype(np.uint8)
    h = cv2.calcHist([lab], [0, 1, 2], m, list(bins), [0, 256, 0, 256, 0, 256])
    return cv2.normalize(h, None, 1, 0, cv2.NORM_L1).flatten()


def hist_distance(h1, h2):
    return float(cv2.compareHist(h1.astype(np.float32), h2.astype(np.float32), cv2.HISTCMP_BHATTACHARYYA))


def boxes_from_labels(labels, w, h):
    """YOLO labels -> (cls array, xyxy pixel array)."""
    if not labels:
        return np.zeros(0, int), np.zeros((0, 4))
    a = np.array(labels, dtype=float)
    xc, yc, bw, bh = a[:, 1] * w, a[:, 2] * h, a[:, 3] * w, a[:, 4] * h
    return a[:, 0].astype(int), np.stack([xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2], 1)


def mask_to_box(mask):
    ys, xs = np.nonzero(mask)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def to_yolo(cls, x0, y0, x1, y1, w, h):
    x0, x1 = max(0, x0), min(w, x1)
    y0, y1 = max(0, y0), min(h, y1)
    return (cls, (x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h)


def draw_boxes(img, labels, colours={0: (0, 200, 0), 1: (0, 0, 255)}):
    img = img.copy()
    h, w = img.shape[:2]
    cls, xyxy = boxes_from_labels(labels, w, h)
    for c, (x0, y0, x1, y1) in zip(cls, xyxy):
        cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), colours[c], 3)
    return img
