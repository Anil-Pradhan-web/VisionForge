<div align="center">

<img src="frontend/src/assets/hero.png" alt="VisionForge" width="150" />

# VisionForge

**An AI inspection system that checks incoming electronics hardware against a trusted reference and flags fake, tampered, or defective parts.**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-pipeline-1C3C3C)
![YOLO11n](https://img.shields.io/badge/YOLO11n-detector-111F68)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![Status](https://img.shields.io/badge/status-working%20prototype-yellow)

[The Problem](#the-problem) · [How It Works](#how-it-works) · [Pipeline Run & Latency](#pipeline-execution-output--latency) · [Results](#results) · [Challenges](#challenges-and-how-we-solved-them) · [Quick Start](#quick-start) · [Known Issues](#known-issues) · [Roadmap](#roadmap)

</div>

> **Status: working prototype, not a finished product.** Most of the system works and is tested, but there are known bugs (listed below) and it should not be used for real inventory decisions yet.

---

## The Problem

Factories receive electronics (motherboards, batteries, RAM modules) from many vendors. Some parts are counterfeit, reworked, damaged, or have tampered serial numbers. Checking each one by eye is slow, and one photo-to-AI call is not reliable enough.

**VisionForge treats each inspection like a forensic case.** It runs several independent checks, combines the evidence, and ends with a clear decision: `ACCEPT`, `RETAKE`, `QUARANTINE`, or `VENDOR_VERIFICATION`.

It is built to run on **one server inside the factory network**. Most checks run locally. Cloud AI (Gemini and Groq) is optional.

---

## Features

| Feature | What it does |
|---|---|
| **8-stage pipeline** | Quality, authenticity, reference match, region planning, evidence checks, fusion, AI judge, policy |
| **Local vision** | A custom YOLO11n component detector, OpenCV structure checks, EasyOCR for serial text, label matching |
| **Forensics** | Detects edited images, screenshots, copy-paste tampering, and weak or missing camera metadata |
| **Reference matching** | Finds the right "golden" reference image using a FAISS vector index |
| **Evidence fusion** | Combines all findings into one risk score with a clear fraud category |
| **AI judge with fallback** | Uses Groq or Gemini when available. Falls back to fixed rules if neither works |
| **Live progress** | The web app streams each stage as it finishes (SSE, with polling backup) |
| **PDF report** | A case report with verdict, evidence, and a human review trail |
| **Roles** | `ADMIN` and `OPERATOR` with JWT login |

---

## How It Works

```mermaid
flowchart LR
    A["Upload 1-6 images"] --> B["1. Quality"]
    B -->|fail| X["RETAKE"]
    B --> C["2. Authenticity"]
    C -->|hard fail| Q["QUARANTINE"]
    C --> D["3. Reference match"]
    D -->|no match| V["VENDOR_VERIFICATION"]
    D --> E["4. ROI planning"]
    E --> F["5. Evidence checks"]
    F --> G["6. Fusion"]
    G --> H["7. AI judge"]
    H --> I["8. Policy decision"]
```

### The 8 stages

| # | Stage | What happens |
|---|---|---|
| 1 | **Quality check** | Rejects blurry, too dark or bright, low resolution, or duplicate images |
| 2 | **Authenticity** | Five forensic checks: error-level analysis, metadata, screenshot detection, noise consistency, copy-move detection |
| 3 | **Reference match** | Finds the closest golden reference (similarity must be at least 0.75) and checks the product category |
| 4 | **ROI scheduler** | Loads a template that lists which regions of the board to inspect |
| 5 | **Evidence execution** | Crops each region and runs four agents: Structural, Vision-language, OCR, Label |
| 6 | **Evidence fusion** | Turns agent findings into a single fraud score and category |
| 7 | **AI judge** | Writes the verdict and root cause. Uses fixed rules if no cloud model is reachable |
| 8 | **Policy engine** | Maps everything to the final action and saves the case and PDF |

### The four agents

| Agent | Method | Finds |
|---|---|---|
| **Structural** | SSIM comparison plus YOLO11n component counting | Missing, extra, or wrongly placed parts |
| **Vision-language** | Gemini or Groq vision on golden vs. inspection crops. Simple pixel-difference fallback offline | Visual differences a rule might miss |
| **OCR** | EasyOCR plus text similarity to the golden crop | Tampered or unreadable serial numbers |
| **Label** | OpenCV template matching | Wrong or fake labels |

### How the risk score is built

Each agent gives a 0-1 anomaly score. The fusion stage blends a weighted average (65%) with the single worst finding (35%), so one clear defect is not hidden by many clean regions. If an agent fails, the case is marked `incomplete_coverage` and the risk is floored at 0.35, which pushes it toward human review instead of silently accepting it.

---

## Pipeline Execution, Output & Latency

### Execution flow

1. Submitting an image via `POST /api/v1/inspections` creates the inspection record, returns `201 Created` immediately, and runs the 8-stage pipeline as a background task.
2. Live stage updates stream to the UI over Server-Sent Events (`GET /api/v1/inspections/{id}/events`), alongside HTTP state fetches (`GET /api/v1/inspections/{id}`) and static image serving under `/static/uploads/...` and `/static/golden/...`.
3. Stages 1–3 act as early gates (image quality, authenticity/ELA, reference match), while Stages 4–8 run ROI planning, parallel evidence extraction, fusion, LLM judgment, and policy/PDF generation.

### Observed single-run latency (`CASE-20261217194513-51445F`)

The table below comes directly from a live local cold-start run on Windows CPU (`2026-12-18 01:15`, single `.png` motherboard sample matched against `PCB-MCU-V2`, `13` ROIs analyzed, `0` agent failures):

| Stage | Observed Time | What Happened in This Run |
| --- | --- | --- |
| 1. Quality Check | `~111ms` | Passed image clarity/exposure gate |
| 2. Authenticity (ELA/EXIF) | `491.1ms` | `overall_score=0.94`, `status=passed`, `flagged=False` (PNG had no EXIF) |
| 3. Reference Match | `~4.45s` | `gemini-embedding-2` matched `PCB-MCU-V2` in the 3-vector `3072`-dim FAISS index (`similarity=0.8012`, `threshold=0.75`) |
| 4. ROI Scheduler | `~1ms` | Loaded `roi-motherboard-pcb-mcu-v2` (`8` ROIs across `4` batches) |
| 5. Evidence Execution | `31.7s` (`31,736.0ms`) | Includes `~14s` one-time cold load of EasyOCR (CPU) + YOLO (`component_detector.pt`), then `13` ROI checks (`1` label, `1` OCR, `5` structural, `6` VLM with `5` targeted validations). Groq `qwen/qwen3.8-27b` hit `429` (`7000` ITPM limit) and fast-failed over to `gemini-2.5-flash` |
| 6. Evidence Fusion | `~1ms` | Aggregated `13` issues -> `fraud_score=100.0%`, `category=missing_components` |
| 7. AI Judge | `~1.91s` | `gemini-2.5-flash` rendered verdict `reject` (`confidence=0.99`, `fallback=False`) |
| 8. Policy Engine & PDF | `~185ms` | Selected `quarantine` action and generated ReportLab PDF in `~137ms` |
| **Total (cold start)** | **`~38.9s`** | `POST` at `01:15:14` to completion at `01:15:52.950` |

> **Honest latency caveat:** EasyOCR and YOLO weights stay cached in process memory after the first inspection (saving that `~14s` startup cost on later runs), while actual run time varies with GPU vs. CPU hardware, ROI count, and cloud API network latency or rate limits. No separate warm-run benchmark has been timed yet.

### What each completed inspection outputs

- **Database `Inspection` record:** Stores `case_id`, `verdict`, `policy_action`, `fraud_probability`, `judge_confidence`, and `fraud_category` (for this run: `CASE-20261217194513-51445F`, `verdict=reject`, `policy_action=quarantine`, `fraud_probability=1.0`, `judge_confidence=0.99`, `fraud_category=missing_components`).
- **Append-only `Evidence` records:** Stores per-ROI findings across agents (`13` rows in this run: `1` label, `1` OCR, `5` structural, `6` VLM), powering the UI bounding-box overlays and evidence cards.
- **Forensic PDF report:** Saves a multi-section ReportLab report to `backend/data/reports/CASE-*.pdf` (for this run: `backend/data/reports/CASE-20261217194513-51445F.pdf`).

---

## Results

### Component detector (YOLO11n)

Trained for 90 epochs on cleaned data, then tested on a held-out split. These numbers come from the project's training report and are not re-run in this README.

| Metric | Value |
|---|---|
| Training images (cleaned) | 4,432 images, 76,624 bounding boxes, 8 classes |
| Test precision / recall | 0.625 / 0.594 |
| **Test mAP@50** | **0.568** |
| Test mAP@50-95 | 0.401 |

| Class | Test mAP@50 | Note |
|---|---:|---|
| gold_pin_connector | 1.00 | Strong |
| battery_cell | 0.93 | Strong |
| screw | 0.88 | Strong |
| seal | 0.73 | Good |
| ic_chip | 0.59 | Medium |
| connector | 0.16 | Weak |
| resistor | 0.15 | Weak |
| capacitor | 0.10 | Weak |

**Honest reading:** the model works well on large, distinct parts and is weak on tiny, dense parts. It should not be trusted alone for capacitors, resistors, or connectors at 640 px.

### Tests

- **235 backend tests pass** (when excluding one broken file, see [Known Issues](#known-issues)).
- Frontend lint passes and the production build succeeds. There are no frontend tests.

---

## Challenges and How We Solved Them

### 1. One AI call is not enough evidence
**Problem:** Asking one model "is this part fake?" is hard to trust and hard to explain.
**Solution:** Independent local checks first, then ROI-level agents, then weighted fusion, then a policy. The AI judge only explains and refines. It does not decide alone.

### 2. Cloud AI can fail or be unavailable
**Problem:** Providers rate-limit, time out, or return bad JSON. Some sites cannot send images out at all.
**Solution:** Retries with backoff, provider cooldowns, switching between Groq and Gemini, JSON repair, and a deterministic rule verdict (`degraded_offline = true`) when everything fails. No local text LLM exists, so offline mode is simpler and lower quality, and it is clearly labeled as such.

### 3. One bad region should not hide a defect
**Problem:** Averaging many clean regions can bury one serious problem.
**Solution:** Max-pooling in the fusion step. A single high-risk finding (0.75 or more) sets the floor for the case score.

### 4. A failed agent must not mean "accept"
**Problem:** If OCR or a model crashes, silently ignoring it would approve parts without being checked.
**Solution:** Each agent runs in isolation. Failures are recorded as evidence, set `incomplete_coverage`, and raise the case to review.

### 5. Embedding spaces cannot be mixed
**Problem:** A Gemini index (3072 dimensions) cannot be searched with a local CLIP vector (512 dimensions).
**Solution:** The system detects the mismatch, flags it instead of comparing wrong vectors, and can rebuild a local CLIP index from the golden images.

### 6. Training data was messy
**Problem:** The raw export had mixed polygon and box labels and duplicates, which hurt the first model (test mAP@50 was 0.502).
**Solution:** Converted 2,783 polygon rows to boxes, removed duplicate rows and byte-identical images, and split by source group so near-duplicates do not leak between train and test. mAP@50 improved to 0.568.

### 7. Heavy models on one machine
**Problem:** YOLO, OCR, and vision calls compete for CPU and memory.
**Solution:** A global concurrency limit of 4, a limit of 2 for vision calls, serialized YOLO prediction, and lazy loading of EasyOCR. The service is designed to run as a single worker.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python 3.13, FastAPI, LangGraph, SQLAlchemy (async) |
| Vision and ML | YOLO11n (Ultralytics), OpenCV, scikit-image, EasyOCR, OpenCLIP, FAISS |
| Cloud AI (optional) | Groq (judge, vision fallback), Gemini (vision, judge fallback, embeddings) |
| Database | SQLite for development, PostgreSQL supported |
| Frontend | React 19, Vite 8, Tailwind CSS, React Router, Recharts, Axios |
| Auth | JWT access and refresh tokens, bcrypt, `ADMIN` and `OPERATOR` roles |
| Reports | ReportLab PDF |

---

## Quick Start

**You need:** Python 3.13 and Node.js `^20.19.0` or `>=22.12.0` (required by Vite 8).

```bash
# Backend
cd backend
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # add GROQ_API_KEY / GEMINI_API_KEY if you want cloud AI
python -m uvicorn app.main:app --reload --port 8000

# Frontend (new terminal)
cd frontend
npm ci
npm run dev
```

| What | URL |
|---|---|
| App | http://localhost:5173 |
| API docs | http://localhost:8000/docs |
| Health / readiness | http://localhost:8000/health and `/ready` |

On Windows, `run_visionforge.bat` starts both servers.

**Important:** in development the app seeds demo accounts and demo data. **Never use those accounts or default settings on a shared network.** For any real use: set `ENVIRONMENT=production`, `DEBUG=false`, `SEED_DEMO_DATA=false`, and a random `JWT_SECRET_KEY` of at least 32 characters.

**Data note:** if Gemini or Groq keys are set, inspection images and crops are sent to those services. For no cloud use, leave both keys empty and expect the simpler offline fallback.

**Run the service with a single worker** (`--workers 1`). Progress, state, and cooldowns are kept in process memory.

---

## Testing

```bash
cd backend
python -m pytest --ignore=tests/test_prepare_yolo_dataset.py -q
```

Current result: **235 passed**. Update this number when it changes.

```bash
cd frontend
npm run lint
npm run build
```

---

## Known Issues

Listed openly so nobody is surprised:

| Issue | Effect |
|---|---|
| **RAM template bug** | `ram_ddr4_v1.json` requires `ram_ic_chip` x8, but the detector has no such class. RAM inspections can falsely report missing components |
| **Broken test file** | `tests/test_prepare_yolo_dataset.py` imports a script that is missing, so a full `pytest` run fails at collection |
| **Weak small-part detection** | capacitor, resistor, and connector classes have low mAP@50 (about 0.10-0.16) |
| **No CI** | There is no active GitHub Actions workflow in this checkout |
| **Migration not tracked** | `002_sync_schema_and_enums.py` is untracked, and startup uses `create_all`, not Alembic |
| **Stale UI numbers** | The landing page still shows old dataset counts (4,448 images, 59,773 components) |
| **Token handling** | Tokens are kept in browser `localStorage` and logout does not revoke them on the server |
| **Only 3 golden references** | Motherboard, battery, and RAM only |
| **No local text LLM** | Offline judging is rule-based only |
| **No frontend tests** | Only lint and build are checked |

---

## Roadmap

1. Fix the RAM template (map to a supported class, or add the class and retrain) and add a regression test with the real weights.
2. Fix test collection and add CI for backend tests, frontend lint, and build.
3. Retrain with higher resolution or tiling to improve the weak small-part classes.
4. Decide the database lifecycle (Alembic vs. `create_all`) and commit all migrations.
5. Harden for a pilot: token revocation, restricted API docs, rate limiting, audit logging.
6. Pre-cache OCR and CLIP models for true offline use, and build a local CLIP index.
7. Update stale UI metrics and docstrings.
8. Add more golden references and measure end-to-end accuracy on a labeled sample.

---

## Authors and License

Built by **[Anil Pradhan](https://github.com/Anil-Pradhan-web)** and **Disha Nayak**.

License: proprietary and confidential. All rights reserved. Not open source.