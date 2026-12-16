# AI-Powered Fake News Detection System

An educational, English-first fake-news detection MVP based on the PRD/TRD. The application keeps two concerns separate:

1. **Model assessment**: a statistical classifier trained on labeled news text.
2. **Evidence verification**: a future retrieval/NLI workflow, never a replacement for the classifier or proof of truth.

## Current milestone

The repository contains the Phase 1/3/4/8/9 foundation: preprocessing, TF-IDF + Logistic Regression training, metrics, a FastAPI backend, SQLite history, a Streamlit UI, and tests. The ISOT dataset is intentionally not included. Place `True.csv` and `Fake.csv` in `datasets/raw/` before training.

## Setup (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-base.txt
python -m pip install -r requirements-api.txt
python -m pip install -r requirements-ui.txt
```

## Train the baseline

```powershell
python -m src.data.split
python -m src.models.train_classical
```

The split command writes stratified train/validation/test CSV files. Training creates three model artifacts under `models/classical/` and writes comparable metrics under `reports/generated/`. It expects ISOT files with a `text` column and optional `title`, `subject`, and `date` columns.

## Analyze the dataset first

```powershell
python -m src.data.analyze
```

This writes `reports/dataset_analysis.md` with actual counts and leakage warnings. Review it before treating model scores as meaningful.

## Evaluate the baseline models

```powershell
python -m src.models.train_classical
python -m src.evaluation.report
```

Review `reports/ml_comparison.md` before choosing a production model. The comparison keeps validation and test metrics separate.

## Optional LSTM phase

The LSTM building blocks are isolated in `src/models/lstm.py`. Install `requirements-dl.txt` only when beginning deep-learning experiments; the production API continues using the evaluated classical model until an LSTM is trained and compared on the locked test split.

Train the LSTM after the processed splits exist:

```powershell
python -m src.models.train_lstm --epochs 8
```

The best checkpoint is saved to `models/lstm/best.pt`, with validation history in `models/lstm/training_history.json`.

Evaluate the LSTM once on the locked test split:

```powershell
python -m src.evaluation.evaluate_lstm
```

This writes `reports/generated/lstm_test_metrics.json`. Compare it with the classical test metrics before changing the production model.

## Optional transformer phase (Colab GPU)

Install the transformer dependencies in Colab:

```powershell
python -m pip install -r requirements-transformers.txt
python -m src.models.train_transformer --epochs 2 --max-length 256
```

The default model is DistilBERT. Run it on a GPU runtime when possible and save the resulting model and validation metrics under `models/transformer/`.

Evaluate the saved transformer exactly once on the locked test split:
```powershell
python -m src.evaluation.evaluate_transformer
```
This writes `reports/generated/transformer_test_metrics.json`. Compare the result with `reports/ml_comparison.md` before selecting a production model.

Regenerate the comparison after transformer evaluation:
```powershell
python -m src.evaluation.report
```
The transformer row is added when both transformer validation and test metric files are present. In a fresh Colab clone, the report can be generated as a transformer-only report if classical metrics are not present.

## Inspect model errors

```powershell
python -m src.evaluation.error_analysis
```

This writes `reports/error_analysis.md` with false-positive and false-negative examples from the locked test split.

The baseline model's scope, evaluation policy, explainability behavior, and
known limitations are documented in [docs/model_card.md](docs/model_card.md).

Optional SHAP/LIME support can be installed with
`python -m pip install -r requirements-explainability.txt`. The API reports
`not_installed` for either method when its dependency is unavailable; the
existing linear TF-IDF explanation remains the default lightweight method.

Evidence search extracts candidate claims conservatively. To enable the Google
Fact Check Tools adapter, create an API key and set
`GOOGLE_FACT_CHECK_API_KEY` in `.env` (never commit it). The adapter uses a
short timeout, validates returned source URLs, preserves publisher/date/rating
metadata, and returns `not_configured`, `provider_error`, or `no_results` when
evidence cannot be retrieved. Model predictions are never used as evidence.

The GenAI claim-extraction endpoint is `POST /api/v1/evidence/claims`. It uses
local sentence extraction by default. To enable an OpenAI-compatible LLM, set
`LLM_API_KEY`, `LLM_MODEL`, and optionally `LLM_BASE_URL` in `.env`. LLM output
is parsed as JSON and accepted only when each returned claim occurs verbatim in
the submitted article; otherwise the service falls back to local extraction.
`POST /api/v1/evidence/verify` runs this extraction and fact-check lookup for
each claim in one request. When no provider is configured, it returns
`insufficient_evidence` and an empty source list instead of guessing.
When reviewed sources are available and the LLM is configured, the response
also includes a grounded `synthesis` object. Its cited URLs are restricted to
URLs returned by the evidence provider; if synthesis fails, the source records
remain available for direct human review.
`POST /api/v1/source/analyze` returns transparent URL-level indicators such as
HTTPS and IP-address usage. It intentionally returns `review_required` rather
than assigning a publisher reliability label.
`POST /api/v1/evidence/report` returns a structured claim report with claim IDs,
entities, evidence records, support/contradiction scores, temporal-analysis
status, and a human-review flag. It is the foundation for the future evidence
graph and multilingual verification layers.
The report also contains an `evidence_graph` with claim/source nodes and
explicit `supports`, `contradicts`, or `related_to` edges. These edges are
derived only from provider-returned review ratings.
Returned evidence records also include deterministic relevance ranking fields.
The current fact-check provider supplies review metadata, not source passages,
so `passage_available` remains false until a reviewed passage-retrieval provider
is integrated.
Set `EVIDENCE_PASSAGE_RETRIEVAL=true` only when you want the backend to fetch
bounded passages from returned public evidence URLs. URL safety checks, size
limits, and retrieval-failure states are preserved; unavailable passages are
never invented.
Reports now include conservative temporal context. An explicit claim year is
compared with returned review publication dates; a review that predates the
claimed event is flagged for human review, never automatically labeled false.
Semantic reranking is also optional. Set `EVIDENCE_EMBEDDING_MODEL` to a
Sentence Transformers model name after installing the optional dependency.
Without that setting, the deterministic CPU ranking remains the active path.

## Run the application

```powershell
uvicorn backend.main:app --reload
streamlit run frontend/app.py
```

Open the API docs at `http://127.0.0.1:8000/docs`.

## External evaluation

Evaluate the production model on an independent CSV with `content` and
`label` columns. Labels may be `0/1`, `fake/reliable`, or `false/true`:

```powershell
python -m src.evaluation.evaluate_external path/to/external.csv
```

`path/to/external.csv` is only an example. On Windows, use a real path, for
example `datasets/external/recent_news.csv`.

Measure confidence calibration with:

```powershell
python -m src.evaluation.calibration_report datasets/external/recent_news.csv
```

The report includes expected calibration error (ECE). It is diagnostic only;
do not present model confidence as factual probability.

The API also exposes process-local telemetry at `GET /api/v1/monitoring`,
including prediction count, label distribution, uptime, and recent inference
latency. This is suitable for local development; production multi-worker
deployments should export metrics to Prometheus or a managed monitoring system.

The generated report is explicitly marked `external_out_of_distribution` and
must not be interpreted as proof of factual truth-detection performance.

Review external mistakes with:

```powershell
python -m src.evaluation.external_error_analysis datasets/external/recent_news.csv
```

This writes false-positive and false-negative examples for human inspection.

Inspect probability-threshold trade-offs without changing production behavior:

```powershell
python -m src.evaluation.threshold_analysis datasets/external/recent_news.csv
```

The suggested threshold is for review only and must be validated on a
representative labeled dataset before adoption.

Inspect text distribution shift between the training reference and external
data with:

```powershell
python -m src.evaluation.drift_analysis datasets/processed/train.csv datasets/external/recent_news.csv
```

This reports text length, token counts, and overlap with the production TF-IDF
vocabulary. It is a diagnostic, not a factuality measure.

The versioned API contract is also available under `/api/v1`: `/health`, `/analyze`, `/history`, `/history/{id}`, `/evidence/search`, and `/analytics`. The original root routes remain available for Streamlit compatibility while the Next.js frontend is developed.

`POST /api/v1/analyze/url` also accepts public HTTP(S) article URLs. It blocks
private/local network targets, does not follow redirects, limits response size,
and accepts only HTML or plain text. URL extraction is best-effort; source
content still requires human review and separate evidence verification.

## Next.js frontend prototype

The new frontend lives in `frontend-next/` and uses the versioned API while Streamlit remains available as the prototype. Run it from a separate terminal:

```powershell
cd frontend-next
copy .env.example .env.local
npm install
npm run dev
```

Open `http://localhost:3000`. The backend must be running at `http://127.0.0.1:8000`.

### Database setup

Local development defaults to SQLite, so the application runs without a
PostgreSQL server. Install the database tooling when you are ready to use
PostgreSQL:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-db.txt
$env:DATABASE_URL = "postgresql+psycopg://app_user:change-me@localhost:5432/fake_news"
alembic upgrade head
```

For SQLite migrations, set `$env:DATABASE_URL = "sqlite:///./fake_news.db"`
before running `alembic upgrade head`. The FastAPI startup path still creates
missing tables for a convenient local first run; production deployments should
run Alembic migrations as a release step.

Run the services in two PowerShell terminals from the repository root:

Terminal 1:
```powershell
python -m uvicorn backend.main:app --reload
```

Terminal 2:
```powershell
python -m streamlit run frontend/app.py
```

Before opening Streamlit, confirm `http://127.0.0.1:8000/health` returns a healthy response with `model_loaded` set to `true`. Then paste an article with at least 20 characters, select **Analyze**, and verify the result appears in **History**.

The backend loads configuration from a local `.env` file. Copy `.env.example`
to `.env`, keep secrets only in that untracked file, and use a comma-separated
`ALLOWED_ORIGINS` value for trusted frontend origins.

The API also applies a configurable rolling-window limit through
`RATE_LIMIT_PER_MINUTE` and adds baseline security headers. This limiter is
process-local; production deployments with multiple workers should move the
counter to Redis before relying on it for global enforcement. Set `REDIS_URL`
and install `requirements-db.txt` to enable the distributed counter; the API
falls back locally if Redis is unavailable.

## Run the local Docker stack

Docker Compose starts PostgreSQL, Redis, FastAPI, and the Next.js frontend
together:

```powershell
docker compose up --build
```

Open `http://localhost:3000`. The backend image expects the trained model at
`models/classical/logreg_tfidf.joblib`; train the classical model locally first
if that file is not present. The Compose database password is for local
development only and must be replaced before any shared deployment.

## Important limitations

The classifier identifies patterns learned from its training data; confidence is not factual certainty. ISOT has known publisher/format leakage and distribution bias. Results must be validated on a held-out, out-of-distribution dataset before making performance claims. Evidence verification is a separate fact-check review workflow and must not be treated as equivalent to the model prediction.

