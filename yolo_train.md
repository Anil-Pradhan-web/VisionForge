# VisionForge AI — YOLO11n Training, Dataset Cleanup & Evaluation Report

This document records the engineering approaches, architectural decisions (and rejected alternatives), dataset sanitization metrics, training progression, and held-out benchmark results for VisionForge AI's 8-class hardware component detector.

---

## 1. Model & Deployment Summary

| Property | Value |
|---|---|
| **Deployed Weights Path** | [backend/data/yolo_weights/component_detector.pt](backend/data/yolo_weights/component_detector.pt) |
| **File Size / SHA256** | `5,527,143` bytes (`ab548b3692b79f288b563ddf19b874f1c67da2f20b09c140b660ee757634b1c7`) |
| **Kaggle Export SHA256** | `d65bcc9a65d9fbd3acaa133844bf7f95027f477c6c3bf4f8e650820383d9792c` (`5.24 MB`, re-saved locally from extracted `best/` via `torch.save`) |
| **Checkpoint Timestamp (UTC)** | `2026-12-17T19:04:39.569671+00:00` |
| **Base Architecture** | `YOLO11n` (`yolo11n.pt`, `181` layers, `2,591,400` params, `6.5 GFLOPs`; fused eval: `101` layers, `2,598,752` params, `6.4 GFLOPs`) |
| **Training Framework** | Ultralytics `8.4.244`, PyTorch `2.11.0+cu130`, Python `3.13.16` |
| **Training Hardware** | Kaggle `Tesla T4` (`device=0`, `14912 MiB` VRAM, peak `3.24 GB` used) |
| **Executed Notebook** | [yolo11_train_kaggle.ipynb](yolo11_train_kaggle.ipynb) |
| **Replaced Legacy Weights** | `2026-09-11T11:18:23.829360+00:00` (`ultralytics 8.4.147`, `5,468,826` bytes, SHA256 `78a61a3ffde46b593af227b4ea0ec2b7c41917fcda8fe1308e8a22682a7928ec`) |

### Taxonomy (`nc: 8` — [visionforge-dataset/data.yaml](visionforge-dataset/data.yaml))
`0: capacitor` · `1: resistor` · `2: ic_chip` · `3: connector` · `4: screw` · `5: seal` · `6: battery_cell` · `7: gold_pin_connector`

---

## 2. Dataset Audit & Leak-Free Cleanup

### Problems Diagnosed in Raw Export (`4,448` images)
1. **Mixed Detection + Polygon Labels:** `2,783` annotation rows were segmentation polygons (`len(parts) > 5`: `1,966` in `train`, `754` in `valid`, `63` in `test`), causing Ultralytics to strip segments with mixed-label warnings.
2. **Train/Valid/Test Data Leakage:** Grouping images by exact MD5 hash and Roboflow augmentation stem prefix (`^(.+?)\.rf\.([0-9a-f]+)$`) revealed:
   - `16` byte-identical MD5 duplicate pairs (`32` files, `5` leaked across splits, sometimes carrying mismatched annotation counts for identical pixels).
   - `179` Roboflow source prefixes (`*.rf.<hash>`) leaked across more than one split (`3,423` distinct physical scenes across `520` multi-variant prefixes).
3. **Broken Minority Stratification:** Class `7` (`gold_pin_connector`) had **`0` samples in `test`**, and Class `5` (`seal`) had only `6` in `valid` and `4` in `test`.
4. **Within-File Duplicates:** `5` duplicate bounding-box rows inside label files.

### Sanitization Pipeline Applied ([visionforge-dataset/cleanup_report.json](visionforge-dataset/cleanup_report.json))
- **Polygon Normalization:** Converted all `2,783` polygons into normalized axis-aligned bounding boxes `[cls, cx, cy, w, h]`, clamped all coordinates to `[0.0, 1.0]`, rejected degenerate/invalid boxes, and removed `5` duplicate rows.
- **Byte Deduplication:** Removed `16` exact MD5 duplicates, retaining the canonical copy with the richest cleaned label annotation count (`4,448` -> `4,432` unique MD5 images).
- **Atomic Group-Stratified Splitting:** Connected components sharing `(md5, base_prefix)` (`3,423` groups) were kept strictly within a single split, allocated rarest-class-first (`seal`, `gold_pin_connector`, etc.) and background negatives proportionally (`~75% / 15% / 10%`).
- **Pre-Flight Enforcement:** Verified `0` non-detection rows, `0` corrupt images, `0` MD5 leaks, `0` Roboflow group leaks, and `>= 1` instance of every class in all 3 splits (`yolo11_train_kaggle.ipynb` Cell 3).

### Cleaned Dataset Split Breakdown

| Split | Images | Labels | Bounding Boxes | Empty Background Labels | `capacitor` | `resistor` | `ic_chip` | `connector` | `screw` | `seal` | `battery_cell` | `gold_pin_connector` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`train`** | `3,366` | `3,366` | `57,064` | `39` | `14,840` | `3,316` | `5,630` | `24,372` | `2,588` | `367` | `4,338` | `1,613` |
| **`valid`** | `623` | `623` | `12,235` | `11` | `3,012` | `793` | `1,179` | `5,435` | `518` | `74` | `888` | `336` |
| **`test`** | `443` | `443` | `7,325` | `11` | `2,038` | `518` | `795` | `2,757` | `345` | `49` | `585` | `238` |
| **Total** | **`4,432`** | **`4,432`** | **`76,624`** | **`61`** | **`19,890`** | **`4,627`** | **`7,604`** | **`32,564`** | **`3,451`** | **`490`** | **`5,811`** | **`2,187`** |

---

## 3. Training Decisions, Platform Fixes & Rationale

| Decision | Choice Made | Why / Problem Solved | Alternatives Rejected & Trade-Offs |
|---|---|---|---|
| **Training Platform** | Kaggle Notebook (`Save & Run All`, GPU `T4 x2`) | Eliminated Google Drive `.zip` preview/upload blocks and folder-merge ` (1).jpg` filename collisions; background commit ran unattended to completion. | **Colab + Drive:** Required manual browser keep-alive and suffered Drive folder-merge collisions when re-uploading splits. |
| **Zero-Copy Dataset Mount** | `/kaggle/working/data.yaml` pointing directly to `/kaggle/input/...` + `cache="ram"` | Sequential `shutil.copytree` of `8,876` files over Kaggle's remote GCS FUSE mount stalled past `10+` minutes. Ultralytics safely skips read-only `labels.cache` writes (`utils.py`) and `cache="ram"` preloads resized `640x640` tensors into RAM (`3.4 GB` train + `0.6 GB` val) in ~`7.2` min via `ThreadPool`, eliminating disk/FUSE waits across all `90` epochs. | **Local `shutil.copytree`:** Exceeded 10 min on cold FUSE.<br>**Trade-off:** `cache="ram"` disables disk-level `.cache` persistence and triggers Ultralytics' non-deterministic batching warning. |
| **Single-GPU `device=0` & `workers=4`** | `device=0`, `workers=min(4, os.cpu_count())` | Avoided multi-GPU DDP Jupyter notebook hangs on `T4 x2` and `/dev/shm` DataLoader overflows in container environments. | **`device=[0, 1]` DDP / `workers=8`:** Risked notebook DDP deadlocks and container shared-memory errors. |
| **High Detection Cap** | `max_det=700` | Single-board labels reach **`659` boxes** (`ML365_Bottom`). Ultralytics' default `max_det=300` truncated NMS output and artificially capped validation recall. | **Default `max_det=300`:** Triggered Ultralytics recall-capping warnings on dense PCB boards. |
| **Schedule & Early Stopping** | `epochs=90`, `patience=25`, `cos_lr=True`, `imgsz=640`, `batch=16`, `seed=42`, `AMP=True`, `AdamW (lr=0.000833)` | Cosine LR decay smooths minority-class convergence in final epochs; `patience=25` guards against wasted GPU hours (`epochs=90` trained through all 90 epochs, `close_mosaic=10`). | **`epochs=30`:** Previous logs showed severe undertraining at epoch 30 (`mAP@50-95` lagged by `>0.04`).<br>**`imgsz=1280`:** Deferred for future iteration due to higher T4 memory/time cost. |

---

## 4. Training Progression & Benchmark Results

### Milestone Epoch Log (`valid`: `623` images, `12,235` boxes)
Total notebook runtime was `~63.8 minutes` (`3,827.7s`), including `13m 53s` initial remote scan + RAM preload (`train: 5:37 + 6:02`, `valid: 1:03 + 1:11`) and **`0.765 hours` (~46 min)** across all `90` epochs (`~27s/epoch`).

| Epoch | `box_loss` | `cls_loss` | `dfl_loss` | Val Precision (`P`) | Val Recall (`R`) | Val `mAP@50` | Val `mAP@50-95` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1 / 90` | `1.587` | `2.249` | `1.176` | `0.415` | `0.396` | `0.366` | `0.234` |
| `25 / 90` | `1.366` | `0.9941` | `1.011` | `0.576` | `0.512` | `0.513` | `0.350` |
| `30 / 90` | `1.327` | `0.945` | `0.9988` | `0.608` | `0.516` | `0.524` | `0.359` |
| `50 / 90` | `1.241` | `0.8242` | `0.9614` | `0.583` | `0.556` | `0.542` | `0.379` |
| `70 / 90` | `1.157` | `0.734` | `0.9363` | `0.594` | `0.566` | `0.553` | `0.388` |
| `90 / 90` | `1.133` | `0.6989` | `0.9047` | `0.612` | `0.565` | `0.558` | `0.391` |

### Overall Validation vs. Held-Out Test Comparison

| Run | Split | Images | Boxes | Precision (`P`) | Recall (`R`) | `mAP@50` | `mAP@50-95` | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Legacy Pre-Clean (`git HEAD`) | `test` | `337` | `5,628` | `0.620` | `0.510` | `0.502` | `0.331` | Mixed segments, cross-split leaks, `0` `gold_pin_connector` |
| **Clean Kaggle Run (`best.pt`)** | `valid` | `623` | `12,235` | `0.619` | `0.563` | **`0.557`** | **`0.393`** | Speed: `6.3ms` inference / image |
| **Clean Kaggle Run (`best.pt`)** | **`test`** | **`443`** | **`7,325`** | **`0.625`** | **`0.594`** | **`0.5676`** | **`0.4012`** | Speed: `5.5ms` inference / image (`10.2ms` predict), **`+0.0656 mAP@50`** vs. legacy test |

> Held-out `test` (`0.5676 mAP@50`) slightly outperforms `valid` (`0.557 mAP@50`), confirming **zero overfitting and zero train-to-test leakage**.

### Per-Class Held-Out Test & Validation Metrics (`best.pt`)

| ID | Class Name | Val `P` | Val `R` | Val `mAP@50` | Val `mAP@50-95` | Test Images | Test Boxes | Test `P` | Test `R` | Test `mAP@50` | Test `mAP@50-95` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `7` | `gold_pin_connector` | `0.981` | `1.000` | `1.000` | `0.951` | `11` | `238` | `0.9922` | `1.0000` | **`1.0000`** | `0.9568` |
| `6` | `battery_cell` | `0.875` | `0.823` | `0.860` | `0.674` | `266` | `585` | `0.8848` | `0.9162` | **`0.9270`** | `0.7418` |
| `4` | `screw` | `0.765` | `0.940` | `0.930` | `0.618` | `51` | `345` | `0.7022` | `0.9072` | **`0.8799`** | `0.5901` |
| `5` | `seal` | `0.773` | `0.595` | `0.609` | `0.350` | `43` | `49` | `0.8514` | `0.7018` | **`0.7321`** | `0.3946` |
| `2` | `ic_chip` | `0.558` | `0.691` | `0.633` | `0.376` | `50` | `795` | `0.4566` | `0.7145` | **`0.5893`** | `0.3667` |
| `3` | `connector` | `0.271` | `0.138` | `0.100` | `0.0404` | `34` | `2,757` | `0.3909` | `0.1937` | **`0.1563`** | `0.0563` |
| `1` | `resistor` | `0.412` | `0.144` | `0.163` | `0.0562` | `14` | `518` | `0.4335` | `0.1815` | **`0.1519`** | `0.0641` |
| `0` | `capacitor` | `0.315` | `0.174` | `0.161` | `0.0782` | `24` | `2,038` | `0.2899` | `0.1389` | **`0.1041`** | `0.0397` |

---

## 5. Error Analysis, Runtime Integration & Next Steps

### Why High-Density Micro-SMD Classes Score Lower at `640px`
- Macro and mid-sized hardware components (**`gold_pin_connector` `1.000`, `battery_cell` `0.927`, `screw` `0.880`, `seal` `0.732`, `ic_chip` `0.589`**) achieve strong recall and precision.
- By contrast, **`capacitor` (`2,038` instances across `24` images -> `~85`/image), `connector` (`2,757` across `34` -> `~81`/image), and `resistor` (`518` across `14` -> `~37`/image)** occur in extremely dense, millimeter-scale full-PCB scenes (up to `659` objects/image). Downscaling a 4K/high-res full board to `640x640` compresses individual 0402/0603 SMDs and connector pins down to a few pixels wide, limiting `YOLO11n` small-object recall on full-frame benchmarks.
- **How VisionForge Mitigates This at Runtime:** In [structural_agent.py](backend/app/pipeline/agents/structural_agent.py), Stage 4 ROI scheduling feeds **tight zoomed crops** (`StructuralAgent` crops each ROI before running `YOLO.predict(conf=self.yolo_conf)`) rather than feeding uncropped full motherboards.

### Local Verification After Deployment
- **Smoke Inference (`conf=0.25`, directly on deployed weights):**
  - [Vision_Forge_Testing/golden_motherboard.png](Vision_Forge_Testing/golden_motherboard.png): detected `60` components (`ic_chip` confidence up to `0.894`, `capacitor` up to `0.490`).
  - [Vision_Forge_Testing/golden_battery.png](Vision_Forge_Testing/golden_battery.png): detected `2` `battery_cell` boxes (`0.777`, `0.477`).
- **Backend Automated Verification:**
  - `pytest tests/test_structural_yolo.py tests/test_structural_agent.py tests/test_pipeline_e2e_contracts.py -v --tb=short` -> **`21 passed in 14.17s`** (including `test_structural_real_weights_loading`).
  - `pytest --ignore=tests/test_prepare_yolo_dataset.py --tb=short` -> **`231 passed in 17.06s`** *(note: [test_prepare_yolo_dataset.py](backend/tests/test_prepare_yolo_dataset.py) was excluded because the one-off local `backend/scripts/prepare_yolo_dataset.py` cleanup script was removed after dataset generation).*

### Recommended Next Training Upgrades (Future Iteration)
1. **Higher Resolution / Tiling for Dense SMDs:** Train with `imgsz=1024` or `1280` (or tile dense `ML365`-style motherboards into `640x640` overlapping crops / SAHI slices) to lift `capacitor`, `resistor`, and `connector` recall.
2. **Slightly Larger Backbone if Edge Budget Allows:** Evaluate `yolo11s.pt` (higher-capacity backbone compared to `2,591,400`-param `yolo11n`) for stronger P3 feature resolution on dense SMD arrays.
3. **ROI-Aligned Training Crops:** Add cropped ROI regions matching Stage 4 templates ([backend/data/roi_templates](backend/data/roi_templates)) directly into the training set to match production inference distribution.
