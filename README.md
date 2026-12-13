# Background Shortcut Learning in Crop and Weed Detection

*Diagnosing background shortcut learning in crop/weed detection (ENSE 812 course project).*  `[NEW 2026-10-18]`

> **Finding:** *( Changing only the soil cost the baseline 9% of its mAP@0.5 (0.714 → 0.648). Background randomization removed that drop (0.749 on both the original and the unfamiliar soil). A real new field still failed for every model (about 0.08–0.10), but fine-tuning on 2 labelled images recovered it to about 0.50.`results/summary/tables.md` exists; lead with the D2 false-positive
> rate and the C1-vs-C3 leakage and label-efficiency numbers)*

A YOLOv8n crop/weed detector is trained on one carrot field (CWFID) and tested on images in which only the
background changes: soil swapped (D1), plants removed (D2), soil removed (D3), plus a real second field
(D-real, Carrot-Weed). Any detection on a plant-free image is a false positive by construction. Four training
conditions (baseline, photometric, background randomisation, both) are compared, 3 seeds each.

## Run it

Everything runs on a free Colab T4 from one notebook:

1. Open `experiments_colab.ipynb` on a Colab GPU kernel.
2. *Run All* (~2.5 h). Both datasets are downloaded and every domain and training set is rebuilt
   deterministically from the original data. Results go to `MyDrive/soil_shortcut/experiments/`.
   A dropped session can be resumed by running all again.

The notebook is generated from `scripts/`. After editing a script, run `python make_experiments_notebook.py`.

## Scripts

| Script | Does |
|---|---|
| `scripts/convert_cwfid.py` | CWFID polygons → YOLO boxes, 33 / 6 / 21 split (seed 0) |
| `scripts/prepare_carrotweed.py` | Carrot-Weed → YOLO; 9 soil donors / 15 fine-tuning pool / 15 D-real |
| `scripts/build_domains.py` | D0, D1-near/mid/far, D2, D3 from the CWFID test split |
| `scripts/build_train_sets.py` | C1–C4 training sets (165 images each) |
| `scripts/train.py` | train one condition and seed (60 epochs, 1024 px) |
| `scripts/evaluate.py` | mAP, D2 false positives, D-ECE, attribution leakage, CAM sanity check |
| `scripts/finetune.py` | label-efficiency curve on D-real (k = 0, 2, 5, 10, 15) |
| `scripts/analyze.py` | tables, figures and the failure gallery |
| `scripts/common.py` | shared helpers |

To run locally (a GPU is strongly recommended):

```
pip install ultralytics
python scripts/convert_cwfid.py --data cwfid
python scripts/prepare_carrotweed.py --src rgbweeddetection --out carrotweed
python scripts/build_domains.py --cwfid cwfid --carrotweed carrotweed --out domains
python scripts/build_train_sets.py --cwfid cwfid --out trainsets
python scripts/train.py --data trainsets/C1/data.yaml --name C1_s0 --seed 0 --project runs
python scripts/evaluate.py --weights runs/C1_s0/weights/best.pt --domains domains --carrotweed carrotweed --out results/C1_s0
python scripts/finetune.py --weights runs/C1_s0/weights/best.pt --carrotweed carrotweed --out results/C1_s0 --seed 0
python scripts/analyze.py --results results --domains domains
```

## Data

* **CWFID**: S. Haug, J. Ostermann, ECCV Workshops 2014. github.com/cwfid/dataset (non-commercial research use).
* **Carrot-Weed**: P. Lameski et al., ICT Innovations 2017. github.com/lameski/rgbweeddetection (non-commercial use).

Neither dataset is redistributed here; the notebook downloads both.
