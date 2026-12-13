"""Evaluate one trained detector on every test domain.  [NEW 2026-10-18]

Per domain it records:
    mAP50, mAP50-95       Ultralytics val (not for D2, which has no objects)
    fp_per_image          detections per image at conf >= 0.25 (the headline number for D2)
    d_ece                 detection expected calibration error (Kuppers et al. 2020): detections
                          at conf >= 0.25 are binned by confidence (10 bins) and each bin's
                          precision (IoU >= 0.5, same class) is compared with its mean confidence
    leakage               attribution leakage: for each detection, a detection Grad-CAM map
                          (element-wise gradient x activation on the three feature maps that feed
                          the YOLO head, i.e. the HiResCAM form of Grad-CAM) is computed for that
                          detection's class score; leakage is the share of the map's mass outside
                          the plant mask. leakage_chance is the share of soil pixels (what a map
                          spread evenly over the image would score).
    leakage_exg           the same, with the automatic Excess Green mask instead of the hand mask
                          (the label-free estimate from proposal section 5.4)
On D0 it also runs the model-randomisation sanity check (Adebayo et al. 2018): the Spearman
correlation between maps from the trained and from a randomly re-initialised network.

Usage:
    python evaluate.py --weights runs/C1_s0/weights/best.pt --domains domains --carrotweed carrotweed --out results/C1_s0
"""

import argparse
import copy
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from scipy.stats import spearmanr
from ultralytics import YOLO

from common import boxes_from_labels, exg_mask, label_path, read_labels

IMGSZ = 1024
CONF = 0.25
DOMAINS = ["D0", "D1_near", "D1_mid", "D1_far", "D2", "D3", "Dreal"]


def domain_table(domains, carrotweed):
    """name -> (data.yaml, [image paths], mask dir or None)."""
    table = {}
    for d in DOMAINS:
        if d == "Dreal":
            root, masks = Path(carrotweed), Path(carrotweed) / "masks"
        else:
            root = Path(domains) / d
            masks = None if d == "D2" else Path(domains) / "D0"  # resolved per image below
        imgs = [Path(p) for p in (root / "test.txt").read_text().splitlines() if p.strip()]
        table[d] = (root / "data.yaml", imgs, masks)
    return table


def plant_mask_for(domain, img_path, masks):
    if masks is None:
        return None
    if domain == "Dreal":
        m = cv2.imread(str(masks / img_path.name), cv2.IMREAD_GRAYSCALE)
    else:  # CWFID domains: plants stay where they were, so the D0 mask applies
        cwfid = Path((Path(masks) / "test.txt").read_text().splitlines()[0]).parent.parent
        m = cv2.imread(str(cwfid / "masks" / img_path.name), cv2.IMREAD_GRAYSCALE)
    return m == 0


# ----------------------------------------------------------------------------- Grad-CAM

class DetCAM:
    """Per-detection CAM for an Ultralytics YOLOv8 detection model."""

    def __init__(self, det_model, device):
        self.m = det_model.float().eval().to(device)
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.device = device
        self.feats = []
        head = self.m.model[-1]
        for i in head.f:
            self.m.model[i].register_forward_hook(lambda mod, inp, out: self.feats.append(out))
        self.nc = head.nc

    def forward(self, img):
        """Resize to the training size and run the network with gradients enabled."""
        h, w = img.shape[:2]
        sw, sh = IMGSZ, int(round(IMGSZ * h / w / 32) * 32)
        x = cv2.resize(img, (sw, sh))[..., ::-1].copy()
        x = torch.from_numpy(x).permute(2, 0, 1)[None].float().div(255).to(self.device).requires_grad_(True)
        self.feats = []
        y, _ = self.m(x)
        return y[0], list(self.feats), (w / sw, h / sh)

    def detections(self, y, conf=CONF, iou=0.7, max_det=30):
        """NMS over the raw anchors; returns (anchor index, class, conf, xyxy in network pixels)."""
        boxes = y[:4].T.detach()
        scores, cls = y[4:].detach().max(0)
        keep = scores >= conf
        idx = torch.nonzero(keep).flatten()
        if len(idx) == 0:
            return []
        xywh = boxes[idx]
        xyxy = torch.cat([xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2], 1)
        k = torchvision.ops.batched_nms(xyxy, scores[idx], cls[idx], iou)[:max_det]
        return [(int(idx[j]), int(cls[idx[j]]), float(scores[idx[j]]), xyxy[j].cpu().numpy()) for j in k]

    def cam(self, y, feats, anchor, cls, out_hw):
        score = y[4 + cls, anchor]
        grads = torch.autograd.grad(score, feats, retain_graph=True)
        total = None
        for a, g in zip(feats, grads):
            c = F.relu((a * g).sum(1, keepdim=True))
            c = F.interpolate(c, size=out_hw, mode="bilinear", align_corners=False)
            total = c if total is None else total + c
        return total[0, 0].detach().cpu().numpy()


def randomised_copy(det_model):
    m = copy.deepcopy(det_model)
    for mod in m.modules():
        if isinstance(mod, (torch.nn.Conv2d, torch.nn.BatchNorm2d)):
            mod.reset_parameters()
    return m


def overlay(img, cam, dets_xyxy, scale):
    c = cam / (cam.max() + 1e-12)
    heat = cv2.applyColorMap((c * 255).astype(np.uint8), cv2.COLORMAP_JET)
    out = cv2.addWeighted(img, 0.55, heat, 0.45, 0)
    for b in dets_xyxy:
        x0, y0, x1, y1 = b * np.array([scale[0], scale[1], scale[0], scale[1]])
        cv2.rectangle(out, (int(x0), int(y0)), (int(x1), int(y1)), (255, 255, 255), 2)
    return out


# ----------------------------------------------------------------------------- calibration

def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    return torchvision.ops.box_iou(torch.tensor(a, dtype=torch.float32), torch.tensor(b, dtype=torch.float32)).numpy()


def match(pred_cls, pred_conf, pred_xyxy, gt_cls, gt_xyxy, thr=0.5):
    """Greedy matching by confidence; returns a TP flag per prediction."""
    tp = np.zeros(len(pred_cls), bool)
    used = np.zeros(len(gt_cls), bool)
    ious = iou_matrix(pred_xyxy, gt_xyxy)
    for i in np.argsort(-np.asarray(pred_conf)):
        if len(gt_cls) == 0:
            break
        cand = np.where((gt_cls == pred_cls[i]) & ~used, ious[i], 0)
        j = int(np.argmax(cand))
        if cand[j] >= thr:
            tp[i], used[j] = True, True
    return tp


def d_ece(conf, tp, bins=10):
    conf, tp = np.asarray(conf), np.asarray(tp, float)
    if len(conf) == 0:
        return float("nan")
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (conf > lo) & (conf <= hi)
        if sel.any():
            ece += sel.mean() * abs(tp[sel].mean() - conf[sel].mean())
    return float(ece)


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--domains", type=Path, required=True)
    ap.add_argument("--carrotweed", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", nargs="+", default=DOMAINS)
    ap.add_argument("--cam-examples", type=int, default=2, help="CAM overlays saved per domain")
    ap.add_argument("--sanity-images", type=int, default=5)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "cams").mkdir(exist_ok=True)
    yolo = YOLO(args.weights)
    cam = DetCAM(copy.deepcopy(yolo.model), device)
    table = domain_table(args.domains, args.carrotweed)
    results, detections = {}, {}

    for d in args.only:
        data_yaml, imgs, masks = table[d]
        r = {"images": len(imgs)}
        if d != "D2":
            m = yolo.val(data=str(data_yaml), split="test", imgsz=IMGSZ, batch=8, device=0 if device == "cuda" else "cpu",
                         plots=False, verbose=False, project=str(args.out / "val"), name=d, exist_ok=True)
            r.update(map50=float(m.box.map50), map50_95=float(m.box.map),
                     ap50_crop=float(m.box.ap50[0]), ap50_weed=float(m.box.ap50[1]))

        # detections at the operating point -> false positives and calibration
        confs, tps, det_rows = [], [], []
        for p in imgs:
            res = yolo.predict(str(p), imgsz=IMGSZ, conf=CONF, device=0 if device == "cuda" else "cpu", verbose=False)[0]
            pc = res.boxes.cls.cpu().numpy().astype(int)
            pf = res.boxes.conf.cpu().numpy()
            pb = res.boxes.xyxy.cpu().numpy()
            h, w = res.orig_shape
            gc, gb = boxes_from_labels(read_labels(label_path(p)), w, h)
            tp = match(pc, pf, pb, gc, gb)
            confs += pf.tolist()
            tps += tp.tolist()
            det_rows += [{"image": p.name, "cls": int(c), "conf": round(float(f), 4), "tp": bool(t),
                          "xyxy": [round(float(v), 1) for v in b]} for c, f, b, t in zip(pc, pf, pb, tp)]
        r.update(fp_per_image=float((~np.array(tps, bool)).sum() / len(imgs)) if tps else 0.0,
                 dets_per_image=len(confs) / len(imgs),
                 mean_conf=float(np.mean(confs)) if confs else float("nan"),
                 d_ece=d_ece(confs, tps))
        detections[d] = det_rows

        # attribution leakage
        leak, leak_exg, chance = [], [], []
        for n, p in enumerate(imgs):
            img = cv2.imread(str(p))
            y, feats, scale = cam.forward(img)
            dets = cam.detections(y)
            pm = plant_mask_for(d, p, masks)
            em = exg_mask(img)
            maps = []
            for a, c, f, b in dets:
                cm = cam.cam(y, feats, a, c, img.shape[:2])
                s = cm.sum()
                if s <= 0:
                    continue
                maps.append(cm)
                leak_exg.append(float(cm[~em].sum() / s))
                if pm is not None:
                    leak.append(float(cm[~pm].sum() / s))
            if pm is not None:
                chance.append(float((~pm).mean()))
            if n < args.cam_examples and maps:
                cv2.imwrite(str(args.out / "cams" / f"{d}_{p.stem}.jpg"),
                            overlay(img, np.sum(maps, 0), [b for *_, b in dets], scale))
        r.update(leakage=float(np.mean(leak)) if leak else float("nan"),
                 leakage_exg=float(np.mean(leak_exg)) if leak_exg else float("nan"),
                 leakage_chance=float(np.mean(chance)) if chance else float("nan"),
                 cam_detections=len(leak_exg))
        results[d] = r
        print(d, {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()})

    if "D0" in args.only:  # model-randomisation sanity check
        rnd = DetCAM(randomised_copy(yolo.model), device)
        rhos = []
        for p in table["D0"][1][: args.sanity_images]:
            img = cv2.imread(str(p))
            y, feats, _ = cam.forward(img)
            yr, fr, _ = rnd.forward(img)
            for a, c, f, b in cam.detections(y)[:5]:
                small = (img.shape[1] // 8, img.shape[0] // 8)
                m1 = cv2.resize(cam.cam(y, feats, a, c, img.shape[:2]), small)
                m2 = cv2.resize(rnd.cam(yr, fr, a, c, img.shape[:2]), small)
                if m1.std() > 0 and m2.std() > 0:
                    rhos.append(spearmanr(m1.ravel(), m2.ravel())[0])
        results["sanity"] = {"spearman_trained_vs_random": float(np.mean(rhos)) if rhos else float("nan"),
                             "n_maps": len(rhos)}
        print("sanity", results["sanity"])

    (args.out / "eval.json").write_text(json.dumps(results, indent=1))
    (args.out / "detections.json").write_text(json.dumps(detections))
    print("wrote", args.out / "eval.json")


if __name__ == "__main__":
    main()
