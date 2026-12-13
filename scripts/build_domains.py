"""Build the controlled test domains from the CWFID test split.  [NEW 2026-10-18]

    D0       original test images (the in-domain ceiling)
    D1_near  plants pasted onto soil from *other CWFID images* (same field; controls for
             the inpainting/compositing itself)
    D1_mid   plants pasted onto Carrot-Weed soil that is closer in colour to CWFID soil
    D1_far   plants pasted onto Carrot-Weed soil that is furthest in colour from CWFID soil
    D2       plants removed (filled with real soil texture from the same image); every
             detection is a false positive
    D3       plants on a neutral grey canvas (background removed)

Soil distance = Bhattacharyya distance between Lab soil histograms and the mean CWFID
training-soil histogram. Labels for D1 and D3 are the D0 labels (plants do not move).
Every domain folder gets images/, labels/ and a data.yaml whose `test` split is the domain.

Usage:
    python build_domains.py --cwfid cwfid --carrotweed carrotweed --out domains
"""

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from common import (composite, cwfid_plant_mask, exg_mask, feather, fit_plate, hist_distance,
                    fill_plants, quilt_soil, read_split, soil_histogram, write_dataset)

GREY = 128


def soil_plates(cwfid, carrotweed, out, rng):
    """Plant-free soil images: one per CWFID training image and one per Carrot-Weed donor image."""
    out.mkdir(parents=True, exist_ok=True)
    plates = {}
    for idx in read_split(cwfid, "train"):
        p = out / f"cwfid_{idx:03d}.png"
        img = cv2.imread(str(cwfid / "images" / f"{idx:03d}.png"))
        mask = cwfid_plant_mask(cwfid, idx)
        if not p.exists():
            cv2.imwrite(str(p), quilt_soil(img, mask, img.shape, rng))
        plates[p.stem] = {"path": p, "hist": soil_histogram(img, ~mask), "source": "cwfid"}
    for name in (carrotweed / "donor_ids.txt").read_text().split():
        p = out / f"cw_{name}.png"
        img = cv2.imread(str(carrotweed / "images" / f"{name}.png"))
        # hand mask plus Excess Green, so unlabelled green specks are removed too
        mask = (cv2.imread(str(carrotweed / "masks" / f"{name}.png"), cv2.IMREAD_GRAYSCALE) == 0) | exg_mask(img)
        if not p.exists():
            cv2.imwrite(str(p), quilt_soil(img, mask, img.shape, rng, margin=15))
        plates[p.stem] = {"path": p, "hist": soil_histogram(img, ~mask), "source": "carrotweed"}
    return plates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cwfid", type=Path, required=True)
    ap.add_argument("--carrotweed", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    out = args.out

    plates = soil_plates(args.cwfid, args.carrotweed, out / "soil_plates", rng)
    ref = np.mean([p["hist"] for p in plates.values() if p["source"] == "cwfid"], 0)
    for p in plates.values():
        p["dist"] = hist_distance(p["hist"], ref)
    cw = sorted((k for k, p in plates.items() if p["source"] == "carrotweed"), key=lambda k: plates[k]["dist"])
    groups = {
        "D1_near": [k for k, p in plates.items() if p["source"] == "cwfid"],
        "D1_mid": cw[: len(cw) // 2],
        "D1_far": cw[len(cw) // 2:],
    }
    (out / "soil_distances.json").write_text(json.dumps(
        {"plates": {k: round(p["dist"], 4) for k, p in plates.items()},
         "groups": {g: {"plates": v, "mean_dist": round(float(np.mean([plates[k]["dist"] for k in v])), 4)}
                    for g, v in groups.items()}}, indent=1))

    test_ids = read_split(args.cwfid, "test")
    domains = ["D1_near", "D1_mid", "D1_far", "D2", "D3"]
    for d in domains:
        (out / d / "images").mkdir(parents=True, exist_ok=True)
        (out / d / "labels").mkdir(parents=True, exist_ok=True)
    assignment = {}
    for idx in test_ids:
        name = f"{idx:03d}"
        img = cv2.imread(str(args.cwfid / "images" / f"{name}.png"))
        mask = cwfid_plant_mask(args.cwfid, idx)
        alpha = feather(mask)
        label = args.cwfid / "labels" / f"{name}.txt"

        for g in ("D1_near", "D1_mid", "D1_far"):
            key = str(rng.choice(groups[g]))
            plate = cv2.imread(str(plates[key]["path"]))
            if rng.random() < 0.5:
                plate = plate[:, ::-1]
            soil = fit_plate(plate, img.shape, rng)
            cv2.imwrite(str(out / g / "images" / f"{name}.png"), composite(img, soil, alpha))
            shutil.copy(label, out / g / "labels" / f"{name}.txt")
            assignment.setdefault(name, {})[g] = key

        cv2.imwrite(str(out / "D2" / "images" / f"{name}.png"), fill_plants(img, mask, rng))
        (out / "D2" / "labels" / f"{name}.txt").write_text("")  # no plants left

        canvas = np.full_like(img, GREY)
        cv2.imwrite(str(out / "D3" / "images" / f"{name}.png"), composite(img, canvas, alpha))
        shutil.copy(label, out / "D3" / "labels" / f"{name}.txt")
        print(f"  built domains for test image {name}")

    (out / "plate_assignment.json").write_text(json.dumps(assignment, indent=1))
    write_dataset(out / "D0", {"test": [args.cwfid / "images" / f"{i:03d}.png" for i in test_ids]})
    for d in domains:
        write_dataset(out / d, {"test": [out / d / "images" / f"{i:03d}.png" for i in test_ids]})
    print(json.dumps(json.loads((out / "soil_distances.json").read_text())["groups"], indent=1))

    # one strip per domain for checking by eye
    prev = out / "preview"
    prev.mkdir(exist_ok=True)
    for idx in test_ids[:3]:
        tiles = [cv2.imread(str(args.cwfid / "images" / f"{idx:03d}.png"))]
        tiles += [cv2.imread(str(out / d / "images" / f"{idx:03d}.png")) for d in domains]
        tiles = [cv2.resize(t, (432, 322)) for t in tiles]
        for t, d in zip(tiles, ["D0"] + domains):
            cv2.putText(t, d, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.imwrite(str(prev / f"{idx:03d}.jpg"), np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]))


if __name__ == "__main__":
    main()
