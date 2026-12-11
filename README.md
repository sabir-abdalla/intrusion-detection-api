# AI Threat Detection API

A production-oriented Machine Learning API that classifies network connections as
**Normal**, **DoS**, **Probe**, **R2L** or **U2R** using the
[NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html) intrusion-detection dataset.
The project covers the full MLOps path: data ingestion, preprocessing, model
training, a FastAPI inference service, Docker packaging, automated tests and CI.

**Live demo:** <https://threat-detection-api-4eky.onrender.com/demo> · **API docs:**
<https://threat-detection-api-4eky.onrender.com/docs>

> The demo runs on Render's free tier, which sleeps after 15 minutes idle. The
> first request can take about a minute to wake.

## What this project does

You give it the summary statistics of one network connection — protocol, service,
flag, bytes, connection counts, SYN-error rate — and it answers three things:

- **Is this connection a threat?** (`is_threat`)
- **What kind of threat?** (`threat_type`)
- **How sure is the model?** (`confidence`, 0–1)

| Label | Meaning | Typical NSL-KDD attacks |
|---|---|---|
| **Normal** | Benign traffic | normal |
| **DoS** | Denial of service; floods that exhaust a host | neptune, smurf, teardrop, back |
| **Probe** | Reconnaissance / scanning | nmap, portsweep, satan, ipsweep |
| **R2L** | Remote-to-local; breaking into an account from outside | guess_passwd, ftp_write, imap |
| **U2R** | User-to-root; privilege escalation after login | buffer_overflow, rootkit, perl |

The model does not watch packets live. It scores one already-measured connection,
which makes it a compact demonstration of how a trained model becomes a deployed
service — not a drop-in replacement for a production IDS.

## How it works

```text
NSL-KDD data (125,973 train / 22,544 test rows, 41 raw features)
        │
        ▼
10-feature contract ──► one-hot encode protocol_type, service, flag
                    ──► standardize duration, bytes, counts, serror_rate
        │
        ▼
Random Forest (200 trees) ──► model.pkl
        │                  ──► scaler.pkl
        ▼
FastAPI /api/v1/predict ──► {"is_threat": ..., "threat_type": ..., "confidence": ...}
```

1. **Data** — `data/download_data.py` fetches and validates the NSL-KDD splits.
2. **Preprocessing** — `src/preprocess.py` owns the feature contract, one-hot
   encodes the three categorical fields and standardizes the seven numeric ones.
3. **Training** — `src/train.py` trains the random forest on the 10 features,
   evaluates on the held-out split and writes `model.pkl`, `scaler.pkl` and
   `metadata.json`.
4. **Serving** — `src/model_loader.py` loads both artifacts once, runs the
   preprocessing matrix through the model and maps the class back to a label;
   `src/main.py` exposes it over HTTP with Pydantic validation.
5. **Packaging** — the Docker image, pytest suite and GitHub Actions workflow
   make the same service reproducible and testable.

## Try the demo

The service ships a one-page browser demo at `/demo`. Pick an example or edit the
fields, select **Check connection**, and read the verdict. The live version is at
<https://threat-detection-api-4eky.onrender.com/demo>.

![Browser demo](docs/images/demo.gif)

The screenshots later in this README show the same endpoint in the Swagger UI.

## Experiment with the demo

The demo accepts any values within the model's ranges. Load an example, then
change one field at a time to see how the verdict moves.

### Good ways to experiment

- Load the attack example, check it, then change `serror_rate` from `1.0` to
  `0.0` and check again. The confidence — and sometimes the class — changes.
- Try `flag` `S0` with `src_bytes` `0` and a high `serror_rate` for a SYN-flood
  shape.
- Try `service` `http`, `flag` `SF`, a few hundred source bytes and a few
  thousand destination bytes for a normal web request.

Keep bytes and counts as non-negative integers and `serror_rate` between `0` and
`1`. Use the example buttons as a starting point — the model is only as
meaningful as the values you feed it.

### Possible outcomes

The demo can return any of five classes:

| Outcome | What it means | Typical signals in these ten features |
|---|---|---|
| **Normal** | Benign traffic | `SF`, modest byte counts, low connection counts — **Load normal example** |
| **DoS** | Denial of service; a flood exhausting a host | `S0`, `0` bytes, `serror_rate` near `1`, high `count` — **Load attack example** |
| **Probe** | Scanning and reconnaissance | `REJ` or `S0`, short low-byte connections, many attempts |
| **R2L** | Remote-to-local; breaking into an account | Not reliably separable — the strongest R2L indicators (failed logins, logged-in state) are not in the ten features |
| **U2R** | User-to-root; privilege escalation | Not reliably separable — rare, and root-shell/compromised-count features are absent |

The model uses 10 of NSL-KDD's 41 features, so it can only react to these
aggregate connection statistics. R2L and U2R recall is low; the demo is honest
about that. The built-in Normal and DoS examples are the most dependable
demonstrations.

---

## Highlights

- **Random Forest** classifier (200 trees) trained on the ten most informative
  NSL-KDD features.
- **FastAPI** service with a strict Pydantic v2 request contract, typed responses
  and a model-card endpoint.
- **Reproducible training**: a downloader, a seed-fixed training script and
  `metadata.json` with the evaluation report.
- **Container-ready**: `python:3.10-slim` image, non-root user, healthcheck.
- **Tested and automated**: pytest suite (happy paths, validation errors,
  metadata) and a GitHub Actions workflow that tests and builds/runs the image.

---

## Project structure

```text
intrusion-detection-api/
├── .github/
│   └── workflows/
│       └── ci.yml               # GitHub Actions: pytest + Docker build/run
├── .dockerignore
├── .gitignore
├── Dockerfile
├── requirements.txt             # runtime dependencies
├── requirements-dev.txt         # runtime + pytest/httpx
├── README.md
├── docs/
│   └── images/                  # screenshots used in this README
├── metadata.json                # model card and evaluation metrics
├── model.pkl                    # trained RandomForestClassifier
├── scaler.pkl                   # fitted Preprocessor (OneHotEncoder + StandardScaler)
├── data/
│   ├── download_data.py         # NSL-KDD downloader (row-count validated)
│   ├── README.md
│   └── KDDTrain+.txt, KDDTest+.txt   # downloaded on demand (git-ignored)
├── notebooks/
│   └── eda_and_training.ipynb   # EDA, preprocessing, training, evaluation
├── src/
│   ├── __init__.py
│   ├── main.py                  # FastAPI entry point
│   ├── schemas.py               # Pydantic request/response models
│   ├── model_loader.py          # thread-safe lazy model loading + inference
│   ├── preprocess.py            # feature contract + encoder/scaler pipeline
│   ├── static/
│   │   └── demo.html            # browser demo at /demo
│   └── train.py                 # training, evaluation, artifact serialisation
└── tests/
    ├── __init__.py
    ├── conftest.py
    └── test_api.py              # API tests (pytest)
```

---

## Quickstart

### 1. Environment

Python 3.10+ is supported (the container uses 3.10).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # Windows PowerShell
# source .venv/bin/activate            # macOS / Linux
pip install -r requirements-dev.txt
```

### 2. Dataset

The training data is downloaded automatically by `src/train.py`. To download it
explicitly:

```powershell
python data/download_data.py
```

The script fetches `KDDTrain+.txt` (125,973 rows) and `KDDTest+.txt` (22,544
rows) from the NSL-KDD mirror and validates the row counts.

### 3. Train and evaluate

```powershell
python -m src.train
```

This writes `model.pkl`, `scaler.pkl` and `metadata.json` to the project root and
prints accuracy, macro F1, the per-class report, the confusion matrix and
aggregated feature importances.

### 4. Run the API

```powershell
uvicorn src.main:app --host 0.0.0.0 --port 8000
```

Interactive documentation: <http://127.0.0.1:8000/docs> · Browser demo:
<http://127.0.0.1:8000/demo> · ReDoc: <http://127.0.0.1:8000/redoc> · OpenAPI
JSON: `/openapi.json`

---

## Docker

```powershell
docker build -t threat-detection-api .
docker run --rm -p 8000:8000 threat-detection-api
```

The image:

- uses the required `python:3.10-slim` base,
- installs only `requirements.txt` (no test dependencies),
- ships `src/`, `model.pkl`, `scaler.pkl` and `metadata.json`,
- installs `libgomp1` (needed by scikit-learn's OpenMP runtime),
- runs as an unprivileged user,
- exposes port `8000` and defines a `/health` healthcheck.

### Test the running container

```bash
curl -s http://localhost:8000/health
# {"status":"ok","model_loaded":true}

curl -s -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
        "duration": 0,
        "protocol_type": "tcp",
        "service": "http",
        "flag": "SF",
        "src_bytes": 232,
        "dst_bytes": 8153,
        "count": 5,
        "srv_count": 5,
        "serror_rate": 0.2,
        "dst_host_srv_count": 255
      }'
# {"is_threat":false,"threat_type":"Normal","confidence":0.99}
```

A denial-of-service example:

```bash
curl -s -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
        "duration": 0,
        "protocol_type": "tcp",
        "service": "private",
        "flag": "S0",
        "src_bytes": 0,
        "dst_bytes": 0,
        "count": 123,
        "srv_count": 6,
        "serror_rate": 1.0,
        "dst_host_srv_count": 26
      }'
# {"is_threat":true,"threat_type":"DoS","confidence":1.0}
```

## Deployment

The service is deployed as a Docker web service on Render:

- Demo: <https://threat-detection-api-4eky.onrender.com/demo>
- API docs: <https://threat-detection-api-4eky.onrender.com/docs>
- Health: <https://threat-detection-api-4eky.onrender.com/health>

The container binds to Render's `PORT` variable and Render checks `/health`.
Free instances sleep after 15 minutes idle, so the first request can take about a
minute.

## Walkthrough with screenshots

The screenshots below were taken from the running service at
`http://localhost:8000` using the Swagger UI. For this walkthrough the service
was started with:

```bash
docker run --rm -p 8000:8000 threat-detection-api
```

### 1. Open the interactive docs

Start the service (see Quickstart or Docker above) and open
<http://localhost:8000/docs>. Swagger lists the four endpoints and lets you send
a request without writing any code.

![Swagger UI showing the four endpoints](docs/images/01-swagger.png)

### 2. Check that the model is loaded

Expand **GET /health** → **Try it out** → **Execute**. `model_loaded: true`
means `model.pkl` and `scaler.pkl` were found:

![Health check response](docs/images/04-health.png)

### 3. Classify a normal connection

Expand **POST /api/v1/predict** → **Try it out**. The example body is prefilled
with a normal HTTP connection; click **Execute** to send it. The response is
`200` with `is_threat: false`, `threat_type: "Normal"` and a confidence of 0.99:

![Normal connection prediction](docs/images/02-predict-normal.png)

### 4. Classify a denial-of-service connection

Replace the request body with a Neptune-style SYN flood (`tcp`, `private`, `S0`,
0 bytes, `serror_rate: 1.0`) and click **Execute** again. The same endpoint now
returns `is_threat: true` and `threat_type: "DoS"`:

![DoS connection prediction](docs/images/03-predict-dos.png)

### 5. Inspect the model card

```bash
curl -s http://localhost:8000/api/v1/metadata | python -m json.tool
```

returns the feature contract, class labels, training timestamp, evaluation
metrics, hyperparameters and feature importances recorded in `metadata.json`.

---

## API reference

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/v1/predict` | Classify one network connection |
| `GET` | `/health` | Liveness probe; reports whether model artifacts are loaded |
| `GET` | `/api/v1/metadata` | Feature contract + model card (metrics, hyperparameters, importances) |
| `GET` | `/` | Service name, version, docs URL and endpoint list |

### `POST /api/v1/predict`

All ten fields are **required**; unknown extra fields are rejected with `422`.

| Field | Type | Constraints | Description |
|---|---|---|---|
| `duration` | number | `>= 0` | Connection length in seconds |
| `protocol_type` | string | non-empty | `tcp`, `udp`, `icmp`, … |
| `service` | string | non-empty | `http`, `private`, `domain_u`, … |
| `flag` | string | non-empty | `SF`, `S0`, `REJ`, … |
| `src_bytes` | number | `>= 0` | Bytes sent from source to destination |
| `dst_bytes` | number | `>= 0` | Bytes sent from destination to source |
| `count` | number | `>= 0` | Connections to the same host in the last 2 s |
| `srv_count` | number | `>= 0` | Connections to the same service in the last 2 s |
| `serror_rate` | number | `0 <= x <= 1` | Fraction of SYN-error connections to the same host |
| `dst_host_srv_count` | number | `>= 0` | Connections to the same host+service in the last 100 connections |

Successful response:

```json
{
  "is_threat": false,
  "threat_type": "Normal",
  "confidence": 0.99
}
```

`is_threat` is `true` whenever `threat_type` is anything other than `Normal`;
`confidence` is the probability the model assigned to the predicted class.

Error handling:

- **422 Unprocessable Entity** — a field is missing, has the wrong type, is out
  of range, or an unexpected field was sent (standard FastAPI validation body).
- **503 Service Unavailable** — `model.pkl` / `scaler.pkl` are missing or cannot
  be loaded. `/health` still answers `200` with `"model_loaded": false`.
- **500 Internal Server Error** — unexpected inference failure (generic detail;
  the traceback is logged server-side).

Unknown categorical *values* (e.g. a service not present in training) are
accepted: the encoder uses `handle_unknown="ignore"`.

---

## Model card

| Property | Value |
|---|---|
| Algorithm | `RandomForestClassifier` |
| Estimators | 200 |
| `class_weight` | `balanced` |
| `random_state` | 42 |
| Features | 10 (7 numeric + 3 one-hot encoded) |
| Training rows | 125,973 (`KDDTrain+.txt`) |
| Test rows | 22,544 (`KDDTest+.txt`) |
| Test accuracy | **0.7422** |
| Test macro F1 | **0.5572** |

Per-class performance on `KDDTest+`:

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Normal | 0.6407 | 0.9661 | 0.7704 | 9,711 |
| DoS | 0.9580 | 0.7618 | 0.8487 | 7,460 |
| Probe | 0.8309 | 0.5969 | 0.6947 | 2,421 |
| R2L | 0.9812 | 0.0724 | 0.1349 | 2,885 |
| U2R | 0.8750 | 0.2090 | 0.3373 | 67 |

Top aggregated feature importances: `service` (0.221), `src_bytes` (0.155),
`dst_host_srv_count` (0.119), `flag` (0.110), `dst_bytes` (0.100).

### Why these numbers?

The production contract deliberately uses **10 features instead of all 41** to
keep the API simple. On the NSL-KDD test split this necessarily trades accuracy
for usability: the test set contains attack types (especially R2L and U2R) that
are rare or absent from training, so their recall is low while precision stays
high. The model is a solid demonstration of the end-to-end pipeline, not a
claim of state-of-the-art intrusion detection.

Retraining is one command (`python -m src.train`) and `metadata.json` always
records the exact metrics of the shipped artifacts.

---

## Testing

```powershell
python -m pytest -q
```

The suite covers:

- a **Normal** connection returning `is_threat: false`,
- a **DoS** connection returning `is_threat: true`,
- a missing field returning **422**,
- out-of-range values (negative bytes, `serror_rate > 1`) returning **422**,
- unexpected extra fields returning **422**,
- unknown categorical values being accepted,
- `/health`, `/` and `/api/v1/metadata`.

Tests use FastAPI's `TestClient`, require no network access, and load the
committed model artifacts.

---

## CI/CD

`.github/workflows/ci.yml` runs on every push to `main` and on pull requests:

1. **test** — Python 3.10, installs `requirements-dev.txt`, runs `pytest`.
2. **docker** — after tests pass, builds the image, starts the container, polls
   `/health` for up to ~60 s, prints container logs and fails if the service
   never becomes healthy.

---

## Reproducing from scratch

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
python data/download_data.py     # optional; train.py downloads on demand
python -m src.train
python -m pytest -q
uvicorn src.main:app --port 8000
```

## Dataset

NSL-KDD is a refined version of KDD Cup 1999. Each row describes a simulated
network connection and is labelled `normal` or with one of 22 attack types,
which this project groups into `DoS`, `Probe`, `R2L` and `U2R`.

If you use the dataset, cite:

> M. Tavallaee, E. Bagheri, W. Lu, and A. A. Ghorbani, "A Detailed Analysis of
> the KDD CUP 99 Data Set," *Proceedings of the 2009 IEEE Symposium on
> Computational Intelligence for Security and Defense Applications (CISDA)*,
> 2009.

The dataset files are not committed (see `.gitignore`); `data/download_data.py`
fetches and validates them.

---

## Design notes

- **Shared feature contract.** `src/preprocess.py` owns `FEATURES`,
  `CATEGORICAL_FEATURES`, `NUMERIC_FEATURES`, `LABELS` and `FEATURE_SPEC`; the
  schemas, training script and API all derive from it.
- **Artifacts are loaded lazily and once.** `src/model_loader.py` validates that
  the model and preprocessor agree on the encoded feature count, and exposes a
  process-wide cache guarded by a lock.
- **Probability mapping uses `model.classes_`**, not the reporting order in
  `LABELS`, because scikit-learn sorts class names alphabetically.
- **Graceful degradation.** The service starts even without artifacts: `/health`
  reports `model_loaded: false` and `/predict` returns `503` with an actionable
  message instead of crashing.
