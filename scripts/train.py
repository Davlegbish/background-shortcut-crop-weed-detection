"""Train one condition/seed with the shared schedule.  [NEW 2026-10-18]

Every condition uses the same architecture (COCO-pretrained YOLOv8n), image budget (165
images), schedule (60 epochs, no early stopping) and standard Ultralytics augmentation.
best.pt is chosen on the 6 original CWFID validation images.

Usage:
    python train.py --data trainsets/C3/data.yaml --name C3_s1 --seed 1 --project runs
"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--project", default="runs")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--weights", default="yolov8n.pt")
    args = ap.parse_args()

    best = Path(args.project) / args.name / "weights" / "best.pt"
    if best.exists():
        print(f"{best} exists, skipping")
        return
    YOLO(args.weights).train(
        data=args.data, epochs=args.epochs, patience=args.epochs + 1, imgsz=args.imgsz, batch=args.batch,
        device=args.device, seed=args.seed, deterministic=True, project=str(Path(args.project).resolve()),
        name=args.name, exist_ok=True, plots=False, verbose=False,
    )


if __name__ == "__main__":
    main()
