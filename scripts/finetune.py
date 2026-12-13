"""Label efficiency: fine-tune a CWFID model on k labelled images of the new field.  [NEW 2026-10-18]

The k images come from the Carrot-Weed `pool` group (nested: the first k of a seeded
shuffle, so the 10-image set contains the 5-image set). The model is tested on the
untouched Carrot-Weed `test` group (D-real). Every fine-tune sees the same number of
image presentations (the k images are repeated up to 40 per epoch, 30 epochs) and the
last epoch is used, so the test images never influence any choice.
k = 0 is the model with no fine-tuning.

Usage:
    python finetune.py --weights runs/C1_s0/weights/best.pt --carrotweed carrotweed --out results/C1_s0 \
        --ks 0 2 5 10 15 --seed 0
"""

import argparse
import json
import random
from pathlib import Path

import yaml
from ultralytics import YOLO

from common import NAMES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--carrotweed", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ks", type=int, nargs="+", default=[0, 2, 5, 10, 15])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--per-epoch", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    cw = args.carrotweed.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    result_file = out / "label_efficiency.json"
    results = json.loads(result_file.read_text()) if result_file.exists() else {}

    pool = (cw / "pool_ids.txt").read_text().split()
    random.Random(args.seed).shuffle(pool)
    test_yaml = cw / "data.yaml"

    for k in args.ks:
        if str(k) in results:
            continue
        if k == 0:
            weights = args.weights
        else:
            ft = out / f"ft_k{k}"
            ft.mkdir(exist_ok=True)
            imgs = [f"{(cw / 'images' / n).as_posix()}.png" for n in pool[:k]]
            reps = (imgs * (args.per_epoch // k + 1))[: args.per_epoch]
            (ft / "train.txt").write_text("\n".join(reps) + "\n")
            cfg = {"path": ft.as_posix(), "train": "train.txt", "val": "train.txt", "names": NAMES}
            (ft / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
            YOLO(args.weights).train(
                data=str(ft / "data.yaml"), epochs=args.epochs, imgsz=args.imgsz, batch=8, device=args.device,
                seed=args.seed, val=False, warmup_epochs=1, lr0=0.002, optimizer="AdamW",
                project=str(ft), name="train", exist_ok=True, plots=False, verbose=False,
            )
            weights = ft / "train" / "weights" / "last.pt"
        m = YOLO(str(weights)).val(data=str(test_yaml), split="test", imgsz=args.imgsz, batch=8,
                                   device=args.device, plots=False, verbose=False,
                                   project=str(out / "val"), name=f"ft_k{k}", exist_ok=True)
        results[str(k)] = {"map50": float(m.box.map50), "map50_95": float(m.box.map)}
        print(f"k={k}: D-real mAP50 = {m.box.map50:.3f}")
        result_file.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
