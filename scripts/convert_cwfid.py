"""Prepare CWFID for YOLO in place: rename files and add YOLO box labels. No copies are made.

CWFID stores each plant as a polygon (outline points) with a type, crop or weed.
YOLO needs one .txt file per image with one line per plant:
    class x_center y_center width height     (all divided by the image size, so 0..1)
and finds each image's label by name (images/001.png -> labels/001.txt).

Changes made inside the CWFID folder:
    images/001_image.png  -> images/001.png      (renamed)
    masks/001_mask.png    -> masks/001.png       (renamed)
    labels/001.txt                               (new, built from annotations/001_annotation.yaml)
    train.txt, val.txt, test.txt                 (new, lists of image paths for each split)
    cwfid.yaml                                   (new, dataset file that YOLO trains from)
    preview/                                     (new, a few test images with boxes drawn, for checking by eye)
The annotation files are only read, never changed. Safe to run more than once.

Usage:
    python scripts/convert_cwfid.py --data soil_shortcut_data/cwfid
"""

import argparse
import random
from pathlib import Path

import cv2
import yaml

CLASSES = {"crop": 0, "weed": 1}
COLOURS = {0: (0, 200, 0), 1: (0, 0, 255)}  # BGR: crop green, weed red


def polygon_to_yolo_box(xs, ys, img_w, img_h):
    """Smallest rectangle around the polygon, as normalised (xc, yc, w, h)."""
    x_min = max(0.0, min(xs))
    x_max = min(float(img_w), max(xs))
    y_min = max(0.0, min(ys))
    y_max = min(float(img_h), max(ys))
    w = x_max - x_min
    h = y_max - y_min
    xc = x_min + w / 2
    yc = y_min + h / 2
    return xc / img_w, yc / img_h, w / img_w, h / img_h


def make_splits(data, val_count, seed):
    """Official CWFID split, with a validation set carved out of train.

    Image 28 appears in both the official train and test lists; it is kept in
    test only, so the model is never tested on an image it trained on.
    """
    split = yaml.safe_load((data / "train_test_split.yaml").read_text())
    test = sorted(set(split["test"]))
    train = sorted(set(split["train"]) - set(test))
    rng = random.Random(seed)
    val = sorted(rng.sample(train, val_count))
    train = [i for i in train if i not in val]
    return {"train": train, "val": val, "test": test}


def rename_once(old, new):
    """Rename old -> new, unless that was already done on an earlier run."""
    if old.exists():
        old.rename(new)
    elif not new.exists():
        raise FileNotFoundError(f"Neither {old} nor {new} exists")


def convert_image(data, idx):
    """Rename one image and its mask, and write its YOLO label file. Returns (image, box lines)."""
    name = f"{idx:03d}"
    img_path = data / "images" / f"{name}.png"
    rename_once(data / "images" / f"{name}_image.png", img_path)
    rename_once(data / "masks" / f"{name}_mask.png", data / "masks" / f"{name}.png")

    img = cv2.imread(str(img_path))
    img_h, img_w = img.shape[:2]

    ann = yaml.safe_load((data / "annotations" / f"{name}_annotation.yaml").read_text())
    lines = []
    for plant in ann.get("annotation") or []:
        cls = CLASSES[plant["type"]]
        xs, ys = plant["points"]["x"], plant["points"]["y"]
        # A few CWFID plants are stored as a single point (a number, not a list)
        if not isinstance(xs, list):
            xs, ys = [xs], [ys]
        xc, yc, w, h = polygon_to_yolo_box(xs, ys, img_w, img_h)
        if w <= 0 or h <= 0:
            print(f"  skipped a zero-size {plant['type']} in image {name} ({len(xs)} point(s))")
            continue
        lines.append(f"{cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

    (data / "labels" / f"{name}.txt").write_text("\n".join(lines) + "\n")
    return img, lines


def draw_boxes(img, lines):
    """Draw YOLO boxes back onto the image, to check the conversion by eye."""
    img = img.copy()
    img_h, img_w = img.shape[:2]
    for line in lines:
        cls, xc, yc, w, h = line.split()
        cls = int(cls)
        xc, yc, w, h = float(xc) * img_w, float(yc) * img_h, float(w) * img_w, float(h) * img_h
        p1 = (int(xc - w / 2), int(yc - h / 2))
        p2 = (int(xc + w / 2), int(yc + h / 2))
        cv2.rectangle(img, p1, p2, COLOURS[cls], 3)
        label = "crop" if cls == 0 else "weed"
        cv2.putText(img, label, (p1[0], max(p1[1] - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLOURS[cls], 2)
    return img


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="cloned CWFID folder (changed in place)")
    parser.add_argument("--val-count", type=int, default=6, help="train images held out for validation")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--previews", type=int, default=4, help="test images to save with boxes drawn")
    args = parser.parse_args()

    data = args.data.resolve()
    splits = make_splits(data, args.val_count, args.seed)
    (data / "labels").mkdir(exist_ok=True)
    (data / "preview").mkdir(exist_ok=True)

    for split_name, ids in splits.items():
        counts = {"crop": 0, "weed": 0}
        for n, idx in enumerate(ids):
            img, lines = convert_image(data, idx)
            for line in lines:
                counts["crop" if line[0] == "0" else "weed"] += 1
            if split_name == "test" and n < args.previews:
                cv2.imwrite(str(data / "preview" / f"{idx:03d}.jpg"), draw_boxes(img, lines))
        image_list = [f"./images/{idx:03d}.png" for idx in ids]
        (data / f"{split_name}.txt").write_text("\n".join(image_list) + "\n")
        print(f"{split_name:5s}: {len(ids):2d} images, {counts['crop']:3d} crop boxes, {counts['weed']:3d} weed boxes")

    data_yaml = {
        "path": str(data).replace("\\", "/"),
        "train": "train.txt",
        "val": "val.txt",
        "test": "test.txt",
        "names": {v: k for k, v in CLASSES.items()},
    }
    (data / "cwfid.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False))
    print(f"Wrote {data / 'cwfid.yaml'}")
    print(f"Check the boxes by eye in {data / 'preview'}")


if __name__ == "__main__":
    main()
