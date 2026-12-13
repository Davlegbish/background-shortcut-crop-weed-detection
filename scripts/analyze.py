"""Collect every run's results into tables, figures and the failure gallery.  [NEW 2026-10-18]

Reads results/<C?_s?>/{eval.json, label_efficiency.json, detections.json, cams/} and writes
results/summary/: summary.json, tables.md and the figures used in the report.

Usage:
    python analyze.py --results results --domains domains
"""

import argparse
import json
import re
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CONDS = ["C1", "C2", "C3", "C4"]
COND_NAMES = {"C1": "C1 baseline", "C2": "C2 photometric", "C3": "C3 background rand.", "C4": "C4 combined"}
COLOURS = {"C1": "#2a78d6", "C2": "#eb6834", "C3": "#1baf7a", "C4": "#eda100"}  # fixed slot order
DOMAINS = ["D0", "D1_near", "D1_mid", "D1_far", "D2", "D3", "Dreal"]
SEVERITY = ["D0", "D1_near", "D1_mid", "D1_far", "Dreal"]
METRICS = ["map50", "map50_95", "leakage", "leakage_exg", "leakage_chance", "d_ece", "mean_conf",
           "fp_per_image", "dets_per_image"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def load_runs(results):
    runs = {}
    for d in sorted(Path(results).iterdir()):
        m = re.fullmatch(r"(C\d)_s(\d+)", d.name)
        if m and (d / "eval.json").exists():
            r = {"eval": json.loads((d / "eval.json").read_text()), "dir": d}
            if (d / "label_efficiency.json").exists():
                r["le"] = json.loads((d / "label_efficiency.json").read_text())
            runs.setdefault(m.group(1), {})[int(m.group(2))] = r
    return runs


def stat(runs, cond, domain, metric):
    vals = [r["eval"].get(domain, {}).get(metric, np.nan) for r in runs.get(cond, {}).values()]
    vals = np.array([v for v in vals if v is not None and not np.isnan(v)], float)
    return (float(vals.mean()), float(vals.std()), len(vals)) if len(vals) else (np.nan, np.nan, 0)


def fmt(m, s, n):
    if n == 0 or np.isnan(m):
        return "–"
    return f"{m:.3f} ± {s:.3f}" if n > 1 else f"{m:.3f}"


def grouped_bars(ax, runs, domains, metric, ylabel):
    conds = [c for c in CONDS if c in runs]
    width = 0.8 / len(conds)
    x = np.arange(len(domains))
    for i, c in enumerate(conds):
        ms = [stat(runs, c, d, metric) for d in domains]
        ax.bar(x + (i - (len(conds) - 1) / 2) * width, [m[0] for m in ms], width * 0.92,
               yerr=[m[1] for m in ms], color=COLOURS[c], label=COND_NAMES[c],
               error_kw={"elinewidth": 0.8, "ecolor": MUTED, "capsize": 2})
    ax.set_xticks(x, [d.replace("_", "-") for d in domains])
    ax.set_ylabel(ylabel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--domains", type=Path, required=True)
    args = ap.parse_args()
    out = args.results / "summary"
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(args.results)
    conds = [c for c in CONDS if c in runs]
    print({c: sorted(runs[c]) for c in conds})
    if not conds:  # [NEW 2026-11-08] clear message instead of ZeroDivisionError
        raise SystemExit(f"No evaluated runs found in {args.results} (expected C?_s?/eval.json). "
                         "Check the training (section 6) and evaluation (section 7) outputs for errors.")

    # ------------------------------------------------------------------ summary + tables
    summary = {c: {d: {m: stat(runs, c, d, m) for m in METRICS} for d in DOMAINS} for c in conds}
    lines = ["# Results summary", "", "Mean ± std over seeds. Seeds per condition: " +
             ", ".join(f"{c}: {len(runs[c])}" for c in conds), ""]
    for metric, title in [("map50", "mAP@0.5"), ("map50_95", "mAP@0.5:0.95"), ("leakage", "Attribution leakage (hand mask)"),
                          ("leakage_exg", "Attribution leakage (Excess Green mask)"), ("d_ece", "D-ECE"),
                          ("mean_conf", "Mean confidence of detections"), ("fp_per_image", "False positives per image")]:
        doms = [d for d in DOMAINS if not (metric.startswith("map") and d == "D2")
                and not (metric == "leakage" and d == "D2")]
        lines += [f"## {title}", "", "| Condition | " + " | ".join(doms) + " |", "|---" * (len(doms) + 1) + "|"]
        for c in conds:
            lines.append(f"| {COND_NAMES[c]} | " + " | ".join(fmt(*summary[c][d][metric]) for d in doms) + " |")
        if metric == "leakage" and conds:
            lines.append("| *chance (soil share)* | " + " | ".join(fmt(*summary[conds[0]][d]["leakage_chance"]) for d in doms) + " |")
        lines.append("")
    sanity = [r["eval"].get("sanity", {}).get("spearman_trained_vs_random", np.nan) for c in conds for r in runs[c].values()]
    sanity = [s for s in sanity if not np.isnan(s)]
    if sanity:
        lines += [f"Sanity check: mean Spearman correlation between maps of trained and randomised networks = "
                  f"{np.mean(sanity):.3f} (n = {len(sanity)} runs; low values mean the maps depend on the learned weights).", ""]

    # ------------------------------------------------------------------ label efficiency
    le = {}
    for c in conds:
        ks = sorted({int(k) for r in runs[c].values() for k in r.get("le", {})})
        if not ks:
            continue
        curve, k90s = [], []
        for k in ks:
            v = [r["le"][str(k)]["map50"] for r in runs[c].values() if str(k) in r.get("le", {})]
            curve.append((k, float(np.mean(v)), float(np.std(v))))
        for s, r in runs[c].items():
            target = 0.9 * r["eval"]["D0"]["map50"]
            hit = [int(k) for k in sorted(r.get("le", {}), key=int) if r["le"][k]["map50"] >= target]
            k90s.append(hit[0] if hit else None)
        le[c] = {"curve": curve, "k90_per_seed": k90s, "target_mean": 0.9 * summary[c]["D0"]["map50"][0]}
    if le:
        lines += ["## Label efficiency (D-real mAP@0.5 after fine-tuning on k Carrot-Weed images)", "",
                  "| Condition | " + " | ".join(f"k={k}" for k, _, _ in next(iter(le.values()))["curve"]) +
                  " | 90% of D0 target | smallest k reaching target, per seed |",
                  "|---" * (len(next(iter(le.values()))["curve"]) + 3) + "|"]
        for c, v in le.items():
            k90 = ", ".join(str(k) if k is not None else ">max" for k in v["k90_per_seed"])
            lines.append(f"| {COND_NAMES[c]} | " + " | ".join(fmt(m, s, len(runs[c])) for _, m, s in v["curve"]) +
                         f" | {v['target_mean']:.3f} | {k90} |")
        lines.append("")
    (out / "tables.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps({"summary": summary, "label_efficiency": le}, indent=1))

    # ------------------------------------------------------------------ fig 1: mAP per domain
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    grouped_bars(ax, runs, [d for d in DOMAINS if d != "D2"], "map50", "mAP@0.5")
    ax.set_ylim(0, 1)
    ax.set_title("Detection accuracy per test domain", loc="left", color=INK)
    ax.legend(ncol=4, loc="upper right", fontsize=8)
    fig.savefig(out / "fig1_map_per_domain.png")
    plt.close(fig)

    # ------------------------------------------------------------------ fig 2: shortcut diagnostics
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for ax, (metric, dom, title) in zip(axs, [("fp_per_image", "D2", "D2: detections per plant-free image"),
                                              ("leakage", "D0", "D0: attribution leakage"),
                                              ("d_ece", "D2", "D2: D-ECE")]):
        ms = [stat(runs, c, dom, metric) for c in conds]
        ax.bar(range(len(conds)), [m[0] for m in ms], 0.6, yerr=[m[1] for m in ms],
               color=[COLOURS[c] for c in conds], error_kw={"elinewidth": 0.8, "ecolor": MUTED, "capsize": 2})
        for i, m in enumerate(ms):
            if not np.isnan(m[0]):
                ax.text(i, m[0] + m[1], f"{m[0]:.2f}", ha="center", va="bottom", fontsize=7, color=INK)
        if metric == "leakage" and conds:
            ch = summary[conds[0]]["D0"]["leakage_chance"][0]
            ax.axhline(ch, color=MUTED, lw=1, ls="--")
            ax.text(len(conds) - 0.5, ch, "chance", ha="right", va="bottom", fontsize=7, color=MUTED)
        ax.set_xticks(range(len(conds)), conds)
        ax.set_title(title, fontsize=8.5, loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(out / "fig2_shortcut_diagnostics.png")
    plt.close(fig)

    # ------------------------------------------------------------------ fig 3: early warning (indexed, one axis)
    fig, axs = plt.subplots(1, len(conds), figsize=(7.2, 2.6), sharey=True, squeeze=False)
    for ax, c in zip(axs[0], conds):
        base_map, base_leak = summary[c]["D0"]["map50"][0], summary[c]["D0"]["leakage"][0]
        x = np.arange(len(SEVERITY))
        dm = [100 * (summary[c][d]["map50"][0] / base_map - 1) for d in SEVERITY]
        dl = [100 * (summary[c][d]["leakage"][0] / base_leak - 1) for d in SEVERITY]
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.plot(x, dm, "-o", color="#2a78d6", lw=2, ms=4, label="mAP@0.5")
        ax.plot(x, dl, "-s", color="#eb6834", lw=2, ms=4, label="leakage")
        ax.set_xticks(x, ["D0", "near", "mid", "far", "real"], fontsize=7)
        ax.set_title(COND_NAMES[c], fontsize=8, loc="left", color=INK)
    axs[0][0].set_ylabel("% change from D0")
    axs[0][0].legend(fontsize=7, loc="lower left")
    fig.suptitle("Does leakage move before accuracy? (shift severity →)", x=0.01, ha="left", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(out / "fig3_early_warning.png")
    plt.close(fig)

    # ------------------------------------------------------------------ fig 4: label efficiency
    if le:
        fig, ax = plt.subplots(figsize=(4.2, 3.0))
        for c, v in le.items():
            k, m, s = map(np.array, zip(*v["curve"]))
            ax.plot(k, m, "-o", color=COLOURS[c], lw=2, ms=4, label=COND_NAMES[c])
            ax.fill_between(k, m - s, m + s, color=COLOURS[c], alpha=0.15, lw=0)
            ax.axhline(v["target_mean"], color=COLOURS[c], lw=1, ls="--")
        ax.set_xlabel("labelled images from the new field (k)")
        ax.set_ylabel("D-real mAP@0.5")
        ax.set_title("Label efficiency (dashed: 90% of own D0 mAP)", loc="left", fontsize=8.5, color=INK)
        ax.legend(fontsize=7, loc="lower right")
        fig.savefig(out / "fig4_label_efficiency.png")
        plt.close(fig)

    # ------------------------------------------------------------------ fig 5: calibration per domain
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    grouped_bars(ax, runs, DOMAINS, "d_ece", "D-ECE")
    ax.set_title("Calibration error per domain (lower is better)", loc="left", color=INK)
    ax.legend(ncol=4, fontsize=8, loc="upper left")
    fig.savefig(out / "fig5_dece_per_domain.png")
    plt.close(fig)

    # ------------------------------------------------------------------ failure gallery (C1, all seeds)
    rows = []
    for s, r in runs.get("C1", {}).items():
        dets = json.loads((r["dir"] / "detections.json").read_text()).get("D2", [])
        rows += [(d["conf"], s, d) for d in dets]
    rows.sort(key=lambda t: -t[0])
    tiles = []
    for conf, s, d in rows[:12]:
        img = cv2.imread(str(args.domains / "D2" / "images" / d["image"]))
        x0, y0, x1, y1 = map(int, d["xyxy"])
        cx, cy, half = (x0 + x1) // 2, (y0 + y1) // 2, max(x1 - x0, y1 - y0, 120)
        ya, yb = max(0, cy - half), min(img.shape[0], cy + half)
        xa, xb = max(0, cx - half), min(img.shape[1], cx + half)
        crop = img[ya:yb, xa:xb].copy()
        cv2.rectangle(crop, (x0 - xa, y0 - ya), (x1 - xa, y1 - ya), (0, 0, 255), 2)
        crop = cv2.resize(crop, (240, 240))
        label = f"{'crop' if d['cls'] == 0 else 'weed'} {conf:.2f}  s{s} {Path(d['image']).stem}"
        cv2.rectangle(crop, (0, 0), (240, 22), (0, 0, 0), -1)
        cv2.putText(crop, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        tiles.append(crop)
    if tiles:
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
        cv2.imwrite(str(out / "fig6_failure_gallery.jpg"), grid)

    # ------------------------------------------------------------------ CAM grid: seed 0 of each condition
    cam_rows = []
    for c in conds:
        r = runs[c].get(0) or next(iter(runs[c].values()))
        tiles = []
        for d in ["D0", "D1_far", "D3", "Dreal"]:
            f = sorted((r["dir"] / "cams").glob(f"{d}_*.jpg"))
            t = cv2.resize(cv2.imread(str(f[0])), (360, 270)) if f else np.zeros((270, 360, 3), np.uint8)
            cv2.putText(t, f"{c} {d}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            tiles.append(t)
        cam_rows.append(np.hstack(tiles))
    if cam_rows:
        cv2.imwrite(str(out / "fig7_cam_examples.jpg"), np.vstack(cam_rows))
    print("wrote", out)


if __name__ == "__main__":
    main()
