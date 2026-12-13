"""Live demo: does the detector look at the plant or at the soil?  [NEW 2026-12-05]

Pick a test domain and an image. The app runs two trained YOLOv8n models side by side:

    C1 baseline                 weights/C1_best.pt  (seed 0)
    C3 background randomisation weights/C3_best.pt  (seed 0)

The images are the exact test domains used in the report, rebuilt locally with the project's own
scripts and seed (soil plates and distances match the Colab run's data_checks/soil_distances.json):

    D0       original CWFID test images                         soil_shortcut_data/cwfid
    D1-near  plants on soil from other CWFID images             soil_shortcut_data/domains/D1_near
    D1-mid   plants on Carrot-Weed soil, closer colour (0.75)   soil_shortcut_data/domains/D1_mid
    D1-far   plants on Carrot-Weed soil, farthest colour (0.83) soil_shortcut_data/domains/D1_far
    D2       plants removed: every detection is a false alarm   soil_shortcut_data/domains/D2
    D3       plants on a neutral grey canvas                    soil_shortcut_data/domains/D3
    D-real   15 test images from a different carrot field       soil_shortcut_data/carrotweed

To rebuild the data (from the code/scripts folder):
    python prepare_carrotweed.py --src ../soil_shortcut_data/rgbweeddetection --out ../soil_shortcut_data/carrotweed
    python build_domains.py --cwfid ../soil_shortcut_data/cwfid --carrotweed ../soil_shortcut_data/carrotweed --out ../soil_shortcut_data/domains

Run from the code folder:
    python demo/app.py              opens the demo in the browser
    python demo/app.py --selftest   renders the suggested examples to demo/selftest/ (no browser)
"""

import argparse
import json
import sys
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "scripts"))
from common import boxes_from_labels, read_labels  # noqa: E402

DATA = CODE / "soil_shortcut_data"
CWFID, CARROT, DOMAIN_DIR = DATA / "cwfid", DATA / "carrotweed", DATA / "domains"
WEIGHTS = {"C1 baseline": CODE / "weights" / "C1_best.pt",
           "C3 background randomisation": CODE / "weights" / "C3_best.pt"}
IMGSZ = 1024          # training resolution
CLASS_NAMES = {0: "crop", 1: "weed"}
COLOURS = {0: (60, 200, 60), 1: (40, 40, 255)}   # BGR: crop green, weed red

# label shown in the UI -> (key, image folder, description)
DOMAINS = {
    "D0  original": ("D0", CWFID, "original test image"),
    "D1-near  soil from the same field": ("D1_near", DOMAIN_DIR / "D1_near",
                                          "same plants, soil quilted from another CWFID image (same field)"),
    "D1-mid  soil from another field (closer colour)": ("D1_mid", DOMAIN_DIR / "D1_mid",
                                                        "same plants, Carrot-Weed soil (colour distance group 0.75)"),
    "D1-far  soil from another field (farthest colour)": ("D1_far", DOMAIN_DIR / "D1_far",
                                                          "same plants, Carrot-Weed soil (colour distance group 0.83)"),
    "D2  plants removed (every box is a false alarm)": ("D2", DOMAIN_DIR / "D2", "plants removed, nothing to find"),
    "D3  soil removed (plants on grey)": ("D3", DOMAIN_DIR / "D3", "same plants, soil replaced by grey"),
    "D-real  a different carrot field": ("Dreal", CARROT, "Carrot-Weed test image: other field, camera and light"),
}
LABEL_OF = {v[0]: k for k, v in DOMAINS.items()}


def split_names(root, split):
    return [Path(l).stem for l in (root / f"{split}.txt").read_text().splitlines() if l.strip()]


CWFID_TEST = split_names(CWFID, "test")      # '001', '003', ...
DREAL_TEST = split_names(CARROT, "test")     # 'IMG_3440', ...
# Picked by scanning every test image with these exact domain images (see PROJECT_LOG 2026-12-05).
# 030: C1 5/5 correct on D0 -> 3/5 on D1-mid and D1-far; C3 5/5 on all. 004: C1 11 -> 9, C3 12 -> 12.
# 009 D3: C1 3, C3 6 of 6. 021 D2: C1 2 false alarms on bare soil. IMG_3442 D-real: both collapse (5 of 28).
EXAMPLES = [("030", "D0"), ("030", "D1_far"), ("004", "D1_far"), ("009", "D3"), ("021", "D2"), ("IMG_3442", "Dreal")]
DEFAULT = EXAMPLES[0]


def names_for(key):
    return DREAL_TEST if key == "Dreal" else CWFID_TEST


def plate_info(key, name):
    """Which soil plate was used for this image in D1 (from build_domains' plate_assignment.json)."""
    try:
        plate = json.loads((DOMAIN_DIR / "plate_assignment.json").read_text())[name][key]
        dist = json.loads((DOMAIN_DIR / "soil_distances.json").read_text())["plates"][plate]
        return f" · soil plate {plate} (colour distance {dist:.2f})"
    except (OSError, KeyError):
        return ""


# ----------------------------------------------------------------------------- models & data

@lru_cache(maxsize=None)
def model(name):
    from ultralytics import YOLO
    return YOLO(str(WEIGHTS[name]))


def load_domain(key, name):
    """Return (image, ground-truth labels, description) for one image of one domain."""
    label = LABEL_OF[key]
    _, root, desc = DOMAINS[label]
    path = root / "images" / f"{name}.png"
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"{path} not found: rebuild the data (see the top of demo/app.py)")
    labels = read_labels(root / "labels" / f"{name}.txt")
    if key.startswith("D1"):
        desc += plate_info(key, name)
    return img, labels, desc


# ----------------------------------------------------------------------------- scoring & drawing

def iou(a, b):
    x0, y0 = np.maximum(a[:2], b[:2])
    x1, y1 = np.minimum(a[2:], b[2:])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def score(pred_cls, pred_xyxy, pred_conf, gt_cls, gt_xyxy):
    """Greedy match by confidence: correct = same class and IoU >= 0.5 (the mAP@0.5 rule)."""
    used, correct = set(), np.zeros(len(pred_cls), bool)
    for i in np.argsort(-pred_conf):
        best, bj = 0.5, -1
        for j in range(len(gt_cls)):
            if j not in used and gt_cls[j] == pred_cls[i]:
                v = iou(pred_xyxy[i], gt_xyxy[j])
                if v >= best:
                    best, bj = v, j
        if bj >= 0:
            used.add(bj)
            correct[i] = True
    return correct, len(gt_cls) - len(used)


def draw(img, cls, xyxy, conf, correct):
    out = img.copy()
    placed = []  # label rectangles already drawn, so overlapping boxes don't print labels on top of each other
    for i in np.argsort(-conf):
        c, b, p, ok = cls[i], xyxy[i].astype(int), conf[i], correct[i]
        col = COLOURS[int(c)]
        cv2.rectangle(out, tuple(b[:2]), tuple(b[2:]), col, 4 if ok else 2, lineType=cv2.LINE_AA)
        tag = f"{CLASS_NAMES[int(c)]} {p:.2f}" + ("" if ok else " x")
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        y = max(th + 6, b[1])
        hits = lambda yy: any(not (b[0] + tw + 6 < x0 or x1 < b[0] or yy < y0 or yy - th - 6 > y1)
                              for x0, y0, x1, y1 in placed)
        if hits(y):  # move this label to the bottom edge of its box
            y = min(out.shape[0] - 1, b[3] + th + 6)
        placed.append((b[0], y - th - 6, b[0] + tw + 6, y))
        cv2.rectangle(out, (b[0], y - th - 6), (b[0] + tw + 6, y), col, -1)
        cv2.putText(out, tag, (b[0] + 3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def rgb(img, width=960):
    h, w = img.shape[:2]
    return cv2.cvtColor(cv2.resize(img, (width, int(h * width / w)), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def detect(img, gt_cls, gt_xyxy, conf_thr):
    """Run both models. Returns {model name: (cls, xyxy, conf, correct, missed, ms)}."""
    res = {}
    for name in WEIGHTS:
        t0 = time.perf_counter()
        r = model(name).predict(img, imgsz=IMGSZ, conf=conf_thr, verbose=False)[0]
        ms = (time.perf_counter() - t0) * 1000
        cls = r.boxes.cls.cpu().numpy().astype(int)
        xyxy = r.boxes.xyxy.cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()
        correct, missed = score(cls, xyxy, conf, gt_cls, gt_xyxy)
        res[name] = (cls, xyxy, conf, correct, missed, ms)
    return res


def run(domain_label, name, conf_thr):
    key = DOMAINS[domain_label][0]
    if name not in names_for(key):
        name = names_for(key)[0]
    img, labels, desc = load_domain(key, name)
    h, w = img.shape[:2]
    gt_cls, gt_xyxy = boxes_from_labels(labels, w, h)
    res = detect(img, gt_cls, gt_xyxy, conf_thr)

    outputs, rows = [], []
    for model_name, (cls, xyxy, conf, correct, missed, ms) in res.items():
        outputs.append(rgb(draw(img, cls, xyxy, conf, correct)))
        mean_conf = f"{conf.mean():.2f}" if len(conf) else "-"
        rows.append(f"| **{model_name}** | {len(cls)} | {int(correct.sum())} | {int((~correct).sum())} | "
                    f"{missed if key != 'D2' else '-'} | {mean_conf} | {ms:.0f} ms |")

    notes = ["Thick box = correct (right class, overlap ≥ 50% with a labelled plant). Thin box with **x** = false alarm."]
    if key == "Dreal":
        notes.append("D-real boxes were built from merged mask regions, while the models learned one box per plant, "
                     "so some correct single-plant detections count as false alarms here (report, Section 5).")
    notes.append("This is one image; the report's numbers are averages over all test images and 3 seeds.")
    md = [f"### {name} · {key.replace('_', '-')}: {desc}",
          f"Ground truth: **{len(gt_cls)} plants** "
          f"({int((gt_cls == 0).sum())} crop, {int((gt_cls == 1).sum())} weed) · confidence threshold {conf_thr:.2f}",
          "",
          "| Model | Boxes | Correct | False alarms | Missed plants | Mean confidence | Time |",
          "|---|---|---|---|---|---|---|",
          *rows, "", "\n\n".join(notes)]
    return rgb(img), outputs[0], outputs[1], "\n".join(md)


# ----------------------------------------------------------------------------- UI

def build_ui():
    import gradio as gr
    d_name, d_key = DEFAULT
    with gr.Blocks(title="Soil shortcut demo") as ui:
        gr.Markdown("# Does the detector look at the plant, or at the soil?\n"
                    "YOLOv8n crop/weed detection · **C1 baseline** vs **C3 background randomisation** · "
                    "Green = crop, red = weed.")
        with gr.Row():
            domain = gr.Radio(list(DOMAINS), value=LABEL_OF[d_key], label="Test domain")
        with gr.Row():
            image = gr.Dropdown(names_for(d_key), value=d_name, label="Test image")
            conf = gr.Slider(0.05, 0.9, value=0.25, step=0.05, label="Confidence threshold (report uses 0.25)")
            go = gr.Button("Run both models", variant="primary")
        with gr.Row():
            shown = gr.Image(label="Input image", type="numpy")
        with gr.Row():
            c1 = gr.Image(label="C1 baseline", type="numpy")
            c3 = gr.Image(label="C3 background randomisation", type="numpy")
        stats = gr.Markdown()
        inputs, outputs = [domain, image, conf], [shown, c1, c3, stats]
        gr.Examples([[LABEL_OF[k], n, 0.25] for n, k in EXAMPLES], inputs,
                    label="Suggested examples (click one, then Run)")

        def on_domain(label, current):
            names = names_for(DOMAINS[label][0])
            value = current if current in names else names[0]
            return gr.Dropdown(choices=names, value=value)

        domain.change(on_domain, [domain, image], image).then(run, inputs, outputs)
        image.change(run, inputs, outputs)
        go.click(run, inputs, outputs)
        ui.load(run, inputs, outputs)
    return ui


def selftest():
    out = Path(__file__).parent / "selftest"
    out.mkdir(exist_ok=True)
    for old in out.glob("*.jpg"):
        old.unlink()
    for name, key in EXAMPLES:
        shown, a, b, md = run(LABEL_OF[key], name, 0.25)
        cv2.imwrite(str(out / f"{name}_{key}.jpg"), cv2.cvtColor(np.hstack([shown, a, b]), cv2.COLOR_RGB2BGR))
        print(md, "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--share", action="store_true", help="also create a temporary public link")
    args = ap.parse_args()
    if args.selftest:
        selftest()
    else:
        build_ui().launch(inbrowser=True, share=args.share)
