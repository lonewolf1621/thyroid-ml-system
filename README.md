# Thyroid ML System

[![tests](https://github.com/lonewolf1621/thyroid-ml-system/actions/workflows/ml_pipeline.yml/badge.svg)](https://github.com/lonewolf1621/thyroid-ml-system/actions/workflows/ml_pipeline.yml) [![uptime](https://github.com/lonewolf1621/thyroid-ml-system/actions/workflows/uptime.yml/badge.svg)](https://github.com/lonewolf1621/thyroid-ml-system/actions/workflows/uptime.yml)

End-to-end ML system for thyroid disease: **hypothyroidism risk from clinical lab values** (scikit-learn / XGBoost pipelines) and **benign vs malignant classification of thyroid ultrasound images** (EfficientNet-B0), served with FastAPI, tested in CI and deployed on Render.

**Live demo:** [thyroid-ml-system.onrender.com](https://thyroid-ml-system.onrender.com) · **API docs:** [/docs](https://thyroid-ml-system.onrender.com/docs)
<sub>Free tier: the first request after a quiet period takes ~1 minute to wake the server, and the first image prediction loads the model (~20 s, then ~0.3 s per image). Research demo, not a medical device.</sub>

---

## What it does

| Input | Model | Output |
|---|---|---|
| 28 clinical fields (age, sex, TSH, T3, TT4, T4U, FTI, medication/history flags) | RandomForest, XGBoost or LogisticRegression, each a full scikit-learn `Pipeline` (imputation, scaling, one-hot encoding) | `hypothyroid` / `negative` + probability |
| Thyroid ultrasound image (JPG/PNG) | EfficientNet-B0, ImageNet transfer learning | `benign` / `malignant` + class probabilities, optional **Grad-CAM heatmap** showing which regions drove the prediction |
| CSV of up to 1,000 patients | Any of the three tabular models | Per-row label and probability (JSON or downloadable CSV); invalid rows are reported with the reason instead of failing the whole file |

## Architecture

```mermaid
flowchart LR
    U[Browser demo page / API client] -->|JSON| P["POST /predict"]
    U -->|image upload| I["POST /predict-image"]
    P --> V[Pydantic validation] --> T[Field-name mapping] --> M[(models/v1/*.pkl<br/>sklearn Pipelines)]
    I --> L[Lazy-loaded EfficientNet-B0<br/>preprocessing from model card]
    M --> LOG[(Prediction log<br/>no identifiers)]
    L --> LOG
    subgraph Training
      TR[src/train.py<br/>MLflow tracking] --> M
      TI[src/train_image_model.py<br/>TN5000 official split] --> L
    end
    CI[GitHub Actions: pytest + Docker build] -.-> P
```

## Results

**Tabular models** (Garavan hypothyroid dataset via OpenML, n=3,772, 291 hypothyroid / 7.7% prevalence; stratified 5-fold cross-validation, preprocessing fitted inside each fold, positive class = hypothyroid; reproduce with `python src/evaluate_tabular.py`, full data in [`docs/results/tabular_credibility.json`](docs/results/tabular_credibility.json)):

| Model | OOF ROC-AUC | Fold AUC mean ± std | Balanced acc. mean ± std | Sensitivity @0.5 | Specificity @0.5 | Brier | ECE |
|---|---|---|---|---|---|---|---|
| RandomForest (200 trees) | 0.9996 | 0.9996 ± 0.0003 | 0.9948 ± 0.0065 | 0.993 | 0.997 | 0.0058 | 0.021 |
| XGBoost | 0.9983 | 0.9977 ± 0.0036 | 0.9884 ± 0.0126 | 0.979 | 0.997 | 0.0037 | 0.003 |
| LogisticRegression | 0.9842 | 0.9852 ± 0.0049 | 0.7527 ± 0.0417 | 0.509 | 0.997 | 0.0286 | 0.037 |

**Leakage / separability check:** removing TSH drops RandomForest OOF AUC to 0.847; labs-only (TSH, T3, TT4, T4U, FTI) gives 0.993; removing clinician-suspicion/treatment flags and referral source gives 0.994; no labs at all gives 0.634. TSH alone carries 60% of RandomForest feature importance. So the near-perfect score is driven by TSH — a lab value that is itself part of how hypothyroidism is defined — not by preprocessing leakage (imputation/scaling/encoding are fitted inside each fold) or by referral/treatment flags. **Caution:** this is still not evidence of clinical performance: the dataset is historical, single-source, has 61 exact duplicate rows, and has no external validation. Displayed scores are uncalibrated model scores; XGBoost was best calibrated out-of-fold (ECE 0.003), LogisticRegression at a 0.5 threshold misses about half of hypothyroid cases despite AUC 0.984. See [`docs/tabular-model-card.md`](docs/tabular-model-card.md).

**Image model** (EfficientNet-B0, ImageNet transfer learning, trained on TN5000's official train split, best epoch chosen on its validation split):

| | Internal test: TN5000 | **External test: TN3K** |
|---|---|---|
| Images (malignant / benign) | 1,000 (731 / 269) | 614 (236 / 378) |
| Source | Same dataset as training, never used for training or model selection | **Different hospital, scanners and team**; never seen in training |
| ROC-AUC | **0.930** | **0.803** |
| Accuracy | 87.3% (majority-class baseline 73.1%) | 73.8% (baseline 61.6%) |
| Balanced accuracy | 83.0% | 74.0% |
| Sensitivity (malignant caught) | 92.3% | 75.0% |
| Specificity (benign cleared) | 73.6% | 73.0% |

<p>
<img src="docs/results/tn5000_roc.png" width="230"> <img src="docs/results/tn5000_confusion_matrix.png" width="230">
<img src="docs/results/tn3k_roc.png" width="230"> <img src="docs/results/tn3k_confusion_matrix.png" width="230">
</p>

**What the numbers say:** the model separates benign from malignant nodules well on new images from the same source (AUC 0.93) and keeps real signal on a completely independent dataset (AUC 0.80), with the drop that is typical when ultrasound models change hospital and scanner. Sensitivity falls from 92% to 75% externally, so the model would need recalibration or fine-tuning on local data before it could be trusted anywhere new. That is why the external test is reported rather than only the internal one.

*An earlier version of this model scored ~95% on TN5000, but its training images could not be traced and likely overlapped with this test set, so it was retrained from scratch on the official split. Full metrics: [`docs/results/metrics.json`](docs/results/metrics.json), also served at [`/model-card`](https://thyroid-ml-system.onrender.com/model-card).*

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Demo page |
| `POST` | `/predict?model_name=RandomForest\|XGBoost\|LogisticRegression` | Tabular prediction |
| `POST` | `/predict-image?explain=true` | Image prediction (multipart `file`); `explain=true` adds a Grad-CAM overlay as a base64 PNG |
| `POST` | `/predict/batch?model_name=…&output=json\|csv` | Score a CSV of patients (multipart `file`, max 1,000 rows / 2 MB) |
| `GET` | `/predict/batch/template` | CSV template with the expected columns and two example rows |
| `GET` | `/models` | Available tabular models and version |
| `GET` | `/model-card` | How the image model was trained and how it scored |
| `GET` | `/health` | Status, loaded models |

```bash
curl -X POST "https://thyroid-ml-system.onrender.com/predict?model_name=XGBoost" \
  -H "Content-Type: application/json" \
  -d '{"age": 55, "sex": "F", "TSH": 60, "T3": 0.5, "TT4": 40, "T4U": 1.0, "FTI": 40}'
# {"model":"XGBoost","model_version":"v1","prediction":"hypothyroid","probability_hypothyroid":0.9993,...}
```

Only the lab values, age and sex are required; flags default to `"f"`. Inputs are validated (allowed values and physiological ranges) and rejected with `422` if invalid.

## Engineering notes

- **Field mapping bug fixed:** the API exposes `on_thyroxine` but the trained pipelines expect the dataset's column names (`on thyroxine`); requests are mapped explicitly, and tests cover every model.
- **Label semantics made explicit:** training encoded the dataset's majority class `P` as 1, so class 0 is the hypothyroid diagnosis. The API returns a named label and `probability_hypothyroid` instead of a raw class index.
- **Reproducible environment:** Python 3.11, scikit-learn pinned to 1.8.0 (the version the pickles were saved with), CPU-only PyTorch wheels to keep the image small.
- **Fits a 512 MB instance:** PyTorch and the image weights load on the first image request, so the tabular API starts instantly.
- **Model card:** retrained weights ship with `cancer_efficientnet.json` (preprocessing, training settings, val/test metrics); the API reads normalisation from it, so new weights drop in without code changes.
- **Privacy:** use synthetic/demo data only. Uploaded images/CSVs are processed in memory and not saved by the app. Prediction logs record model, outcome and score only — not lab values, image contents, CSV rows, names or identifiers. Operational logs may remain on the hosting instance until restart/redeploy; the demo has no accounts or deletion control.
- **Explainability:** Grad-CAM on the last EfficientNet feature block, computed on request so normal predictions stay fast. It shows where the model looked; it is a sanity check, not a localisation of the nodule.

## Owner admin

`/admin` is an owner dashboard (and `/admin/api/*` its API):

- **Usage:** predictions per model and outcome, batch rows scored, image predictions, requests, 5xx errors and p50/p95 latency per endpoint, uptime
- **Logs:** prediction events (model, outcome, probability; never the lab values) and recent requests
- **Maintenance:** a banner on the demo page, switches for lab-value, batch and image predictions (switched-off features answer 503 with the banner text), and reset statistics

Access needs `ADMIN_TOKEN` (24+ characters) set only in Render; the page keeps it in memory and sends it as `X-Admin-Token`. Without it admin is disabled; wrong tokens are rate-limited and logged. The service has no user accounts, so there is no user management.

## Running without anyone's laptop

| Workflow | When | What it does |
|---|---|---|
| [`ML Pipeline`](.github/workflows/ml_pipeline.yml) | every push, every PR, weekly | pytest (all three tabular models, image model, Grad-CAM, batch CSV) + Docker build |
| [`uptime`](.github/workflows/uptime.yml) | every 6 hours | Smoke-tests the live API: health, every tabular model on a normal and a hypothyroid profile, batch CSV, image + Grad-CAM. A failure opens a GitHub issue labelled `uptime`; the next passing run closes it. |
| [`keep-warm`](.github/workflows/keep-warm.yml) | every 10 min, 07:00–20:00 UTC Mon–Fri | Keeps the API out of Render's free-tier sleep during UK working hours, within the 750 free instance hours a month |
| [`workflow-keepalive`](.github/workflows/workflow-keepalive.yml) | twice a month | Stops GitHub pausing the scheduled workflows after 60 quiet days |
| [Dependabot](.github/dependabot.yml) | monthly | pip, Docker and Actions update PRs, each checked by CI |

## Run locally

```bash
git clone https://github.com/lonewolf1621/thyroid-ml-system
cd thyroid-ml-system
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn api.main:app --reload                       # http://localhost:8000
```

Tests: `pip install -r requirements-dev.txt && pytest -q` · Docker: `docker build -t thyroid-ml . && docker run -p 8000:8000 thyroid-ml`

### Retrain the image model

1. Open [`notebooks/retrain_image_model_tn5000.ipynb`](https://colab.research.google.com/github/lonewolf1621/thyroid-ml-system/blob/main/notebooks/retrain_image_model_tn5000.ipynb) in Colab with a T4 GPU and run all cells (~15 minutes). It downloads TN5000 from [figshare](https://figshare.com/s/cb6a67f17c04b29e7edd) and verifies its checksum.
2. Copy `cancer_efficientnet.pth` and `cancer_efficientnet.json` from `My Drive/thyroid_model_v2` into `image_models/`.

Or locally: `python src/train_image_model.py --data TN5000_forReview.zip --out outputs/`

## Project structure

```
api/            FastAPI app, image model + Grad-CAM, batch CSV scoring, demo page
scripts/        Live smoke test used by the uptime workflow
models/v1/      Tabular pipelines (RandomForest, XGBoost, LogisticRegression)
image_models/   EfficientNet-B0 weights (+ model card after retraining)
src/            Training: train.py (tabular, MLflow), train_image_model.py, tn5000.py;
                external test: evaluate_external.py, tn3k.py
notebooks/      Colab retraining notebook
monitoring/     Data drift report (Evidently)
tests/          API and data tests (pytest, run in GitHub Actions)
```

## Data

- Tabular: thyroid disease (hypothyroid) dataset, Garavan Institute / UCI, as distributed on OpenML.
- Images: TN5000, Zhang H., Liu Q., Han X., Niu L., Sun W. *TN5000: An Ultrasound Image Dataset for Thyroid Nodule Detection and Classification.* Scientific Data 12, 1437 (2025), CC BY. Downloaded at training time rather than stored in this repository.
- External test: TN3K, Gong H. et al. *Multi-Task Learning for Thyroid Nodule Segmentation with Thyroid Region Prior*, ISBI 2021, with benign/malignant labels from *Less is More: Adaptive Curriculum Learning for Thyroid Nodule Diagnosis*, MICCAI 2022.

## Limitations

This is a portfolio project. Neither model is validated for clinical use; images from other scanners and hospitals may perform worse than the reported test set, and the tabular dataset is decades old and small. The image model cannot verify that an upload is a thyroid ultrasound, so non-ultrasound/out-of-distribution images may still receive a label. CSV scoring warns when optional columns are missing/defaulted or unknown columns are ignored, reports per-row errors, and lets the demo user choose among the three tabular models.

---

Author: Vishal Kumar Reddy Gudla · [LinkedIn](https://www.linkedin.com/in/vishalkumar-gudla) · [GitHub](https://github.com/lonewolf1621)
