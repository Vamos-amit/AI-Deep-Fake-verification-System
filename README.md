# AI-Based Deepfake Image Detection System for Digital Identity Verification

B.Tech (CSE) Major Project, ITM University, Gwalior.
Team: Amit Singh (BETN1CS23008), Kamal Sahu (BETN1CS23036), Ravish Kumar (BETN1CS23062). Guide: Mr. Manoj Sharma.

A hybrid deep-learning detector that classifies a face image as authentic or AI-generated/manipulated, explains the
decision with a Grad-CAM heatmap, and plugs into a KYC/onboarding flow through a REST API and a reviewer dashboard.

## How the project maps to the synopsis

| Synopsis objective | Where it lives |
|---|---|
| 1. Deep-learning real/fake classifier trained on public benchmarks | `ml/model.py`, `ml/train.py`, `ml/prepare_data.py` |
| 2. Spatial (CNN) + frequency (DCT) fusion for unseen generators | `FrequencyBranch` + attention fusion in `ml/model.py`, `ml/frequency.py` |
| 3. Robustness to JPEG / resize / noise | training augmentation in `ml/data.py`; `--degrade` in `ml/evaluate.py` |
| 4. Grad-CAM evidence for every flagged image | `ml/gradcam.py` (Grad-CAM and Grad-CAM++), heatmap viewer in the dashboard |
| 5. REST-API integration into an identity-verification prototype | `backend/app/main.py`, `frontend/` |
| 7.6 DCGAN adversarial data augmentation | `ml/dcgan.py` |
| 7.7 Cross-dataset protocol, ablation, EER/AUC/F1 | `ml/evaluate.py`, `scripts/run_experiments.sh`, `docs/RESULTS_TEMPLATE.md` |
| 11 Ethics: consent, deletion, audit, bias monitoring | consent gate, `DELETE /api/verifications/{id}`, audit log, `group` subgroup report |

## Architecture

```mermaid
flowchart LR
  A[Uploaded image] --> B[Preprocessing<br/>MTCNN/dlib-style detect + align]
  B --> C[Spatial branch<br/>EfficientNet / Xception]
  B --> D[Frequency branch<br/>DCT log-spectrum CNN]
  C --> E[Attention fusion]
  D --> E
  E --> F[Classifier head<br/>P&#40;fake&#41;]
  C -.-> G[Grad-CAM heatmap]
  F --> H[FastAPI + JWT]
  G --> H
  H --> I[(PostgreSQL<br/>records + audit log)]
  H --> J[React dashboard<br/>verdict, score, heatmap, review]
```

## Quick start (demo, no training needed)

```bash
pip install -r requirements.txt            # install PyTorch for your platform first
ALLOW_UNTRAINED=1 uvicorn backend.app.main:app --reload     # PowerShell: $env:ALLOW_UNTRAINED=1; uvicorn ...
cd frontend && npm install && npm run dev                   # http://localhost:5173
```
Sign in with `admin` / `admin12345` (change via `ADMIN_USERNAME`, `ADMIN_PASSWORD`). `ALLOW_UNTRAINED=1` loads random weights
so you can click through the UI. The dashboard labels such results "Demo mode" because they are meaningless. Without a trained
checkpoint and without this flag, `/api/detect` returns 503.

## Training and evaluation (needs the datasets and a GPU; Google Colab works)

See `docs/DATASETS.md` for the folder layout and the subject-key rule, then run the whole pipeline:
```bash
bash scripts/run_experiments.sh        # prepare -> ablation -> cross-dataset -> robustness -> DCGAN -> ONNX export
```
or step by step:
```bash
python -m ml.prepare_data --src raw --dst data/faces --manifest data/manifest.csv
python -m ml.train --manifest data/manifest.csv --datasets ffpp --mode fused --epochs 10 --out models/fused
python -m ml.evaluate --ckpt models/fused/best.pt --manifest data/manifest.csv --dataset celebdf       # cross-dataset
python -m ml.evaluate --ckpt models/fused/best.pt --splits models/fused/splits.csv --degrade jpeg=50   # robustness
python -m ml.train ... --folds 5 --fold 0                                                              # k-fold CV
```
Training details: binary cross-entropy with label smoothing (0.1) and class-balancing `pos_weight`, Adam (lr 1e-4), cosine
schedule, best epoch chosen by validation AUC, operating threshold set at the validation EER point and stored in the checkpoint.
Splits are subject-disjoint (asserted in code). Switch backbone with `--backbone legacy_xception`.

### DCGAN augmentation
`python -m ml.dcgan train|generate` trains G/D on real faces of the **train split only**, then writes fake faces that are
added to the **train split only** (`--extra-manifest`). The DCGAN outputs 64x64 faces that are up-sampled to 224, so they are blurrier than
real photos. `--matched-reals` adds real faces through the same pipeline so the detector cannot learn "blurry means fake".

## Decision policy and calibration (read before deploying)

The service returns **three** verdicts: `passed`, `review` (a human must decide) and `flagged`. Scores are shown as
`sigmoid(logit / max(T, 1))`: the service never sharpens, and the old "confidence" figure was removed because it only
restated the score (`1 - p`) and said nothing about reliability.

Why this matters: a checkpoint with temperature `T < 1` (e.g. `best.pt`, T = 0.39) makes every logit 2.6x larger, so blank
images, noise and ordinary selfies all print "99.9 %". `python scripts/sanity_check.py --ckpt models/best.pt` shows this.

```bash
python -m ml.calibrate --ckpt models/fused/best.pt --splits models/fused/splits.csv --split val \
    --also-manifest data/manifest.csv --also-dataset celebdf       # writes models/calibration.json (picked up automatically)
python scripts/sanity_check.py --ckpt models/fused/best.pt --real my_real/ --fake my_fake/ --no-detect
```
`calibrate` fits T (>= 1) and the pass/flag levels on clean **plus degraded** validation images and, if given, an unseen dataset.
Without `calibration.json` the service falls back to the checkpoint's numbers and a default review band
(`REVIEW_BAND_LOGIT`, 3.0 logit units); `/health` shows which source is active. Quality gates (face < `MIN_FACE_PX`, no texture)
always send an image to review.

Known limit: validation AUC of 0.999 on a random split of the training datasets says little about new generators or modern AI
edits. Report cross-generator (`--exclude-generators` style) and degraded-input results before claiming robustness.

## Serving
Put the checkpoint at `models/best.pt`. Optionally export `models/detector.onnx` (`python -m ml.export_onnx`) and the API scores with
ONNX Runtime and uses PyTorch only to draw Grad-CAM for flagged images.
```bash
cp .env.example .env     # set SECRET_KEY, ADMIN_PASSWORD
docker compose up --build   # dashboard on :8080, API on :8000, PostgreSQL behind it
```

## API

| Method and path | Role | Purpose |
|---|---|---|
| `POST /api/auth/login` | any | JWT login (form fields `username`, `password`) |
| `POST /api/auth/register` | public if `ALLOW_SELF_REGISTER=1` | create an operator account |
| `POST /api/users` | admin | create operator / reviewer / admin |
| `POST /api/detect` | any | multipart `file`, `consent=true`, optional `explain=true`; returns verdict, score, confidence |
| `GET /api/verifications` (`?status=flagged\|passed`) | any (operators see their own) | list records |
| `GET /api/verifications/{id}/heatmap` | owner / staff | Grad-CAM overlay PNG |
| `POST /api/verifications/{id}/review` | reviewer, admin | `confirmed_fake` or `overridden_genuine` plus note |
| `DELETE /api/verifications/{id}` | owner / staff | erase record and heatmap |
| `GET /api/audit-logs`, `GET /api/stats` | admin / staff | audit trail and queue statistics |
| `GET /health` | public | model and detector status |

Interactive docs: `http://localhost:8000/docs`.

## Privacy and security choices
- The submitted photo is analysed in memory and **not stored**. Only the verdict, SHA-256 of the file, and a heatmap for flagged images are kept.
- Consent is required on every request. Records can be deleted. Every sign-in, check, review and deletion is audit-logged.
- Passwords use bcrypt, API access uses short-lived JWTs, uploads are type- and size-limited, and the container runs as a non-root user.
- The dashboard keeps the token in `sessionStorage` (cleared on tab close). For production put the API behind HTTPS and consider HttpOnly cookies.
- Bias: add a `group` column to the manifest and `ml.evaluate` reports false-accept and false-reject rates per group.

## Project layout
```
ml/          model, data, DCT, Grad-CAM, DCGAN, train / evaluate / export
backend/     FastAPI app (auth, inference service, records, audit)
frontend/    React + Tailwind dashboard (check image, review queue, audit log)
tests/       pytest suites for the ML code and the API
scripts/     run_experiments.sh   docs/  datasets guide, results template
```

## Status and honest limitations
- **No trained weights are included**, and the synopsis targets (accuracy 90-95 %, EER 8-10 %) have not been measured yet.
  They need FaceForensics++, Celeb-DF and DFDC (each has its own access terms) plus GPU time. `scripts/run_experiments.sh` produces every number the report needs.
- Verified so far: the frontend production build compiles; the DCT features and the metrics code run correctly on test data.
  The PyTorch model, training loop, Grad-CAM, DCGAN, ONNX export and API code were written but **not executed** in the environment where this
  project was generated (no PyTorch available). Run `pytest` first on your machine and fix anything that shows up. `tests/` covers every module.
- Redux is not used: React Context is enough for the auth state in this app.
- Detection is decision support. Heatmaps show where the model looked, not proof of manipulation, so keep the human-review step.
- Presentation-attack/liveness checks are outside the scope here. This module complements them.
