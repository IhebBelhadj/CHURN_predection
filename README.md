# Churn Pipeline

Production training and scoring pipeline for the ATB customer-churn model.

This project takes the model developed in the experimentation notebook
(_Étape 4 – Expérimentation ML_) and turns it into a reproducible, scheduled
pipeline. It reads point-in-time customer snapshots from a cleaned analytics
database (fed by the upstream ETL), trains and calibrates a churn model on a
**timestamp basis**, versions every run in an immutable registry, and writes
per-customer churn scores back to the analytics database.

The experimentation notebook stays as the research artifact. This codebase is
the thing that runs in production.

---

## What it does

A single training run (`churn-pipeline train --as-of 2026-06-01`) executes
seven stages:

1. **Extract** – pull the customer-feature snapshot for the requested
   `--as-of` date from the analytics DB (point-in-time: the latest snapshot on
   or before that date).
2. **Validate** – a data-contract gate. Leakage and missing required columns
   are _fatal_; churn-rate drift, null spikes, low volume and out-of-range
   values are _warnings_.
3. **Preprocess** – label-encode the 4 categoricals (unseen values fold into
   `INCONNU`), median-impute the 22 numerics, freeze the column order.
4. **Train** – fit the model with a stratified split, class weighting, and
   early stopping (LightGBM backend).
5. **Threshold + evaluate** – pick the decision threshold that minimises
   expected business cost (`cost_fp`, `cost_fn` in TND), and compute
   AUC / KS / Gini / F1 on a held-out test fold.
6. **Calibrate** – isotonic calibration on a separate holdout so the scores
   are usable as probabilities.
7. **Register + (optionally) score** – write the model, preprocessor and a
   full manifest to the registry, promote it to production, and score the
   snapshot.

`churn-pipeline score --as-of <date>` reuses an already-promoted model to
score a snapshot without retraining.

---

## Architecture

```
            ┌─────────────┐      snapshots        ┌────────────────────┐
   ETL ───► │  analytics  │ ────(point-in-time)──► │  churn-pipeline    │
            │     DB      │                        │                    │
            │ customer_   │ ◄───── churn_scores ───│  extract→validate→ │
            │  features   │                        │  preprocess→train→ │
            └─────────────┘                        │  threshold→        │
                                                   │  calibrate→register│
                                                   └─────────┬──────────┘
                                                             │
                                                   ┌─────────▼──────────┐
                                                   │  model_registry/   │
                                                   │  <run_id>/          │
                                                   │   model.joblib      │
                                                   │   preprocessor.joblib
                                                   │   manifest.json     │
                                                   │  latest.json ──────►│ production pointer
                                                   └────────────────────┘
```

Key design choices:

- **The schema is the contract.** `schema.py` is the single source of truth for
  the identifier, target, the 26 features, the leakage blocklist, and the risk
  tiers. The training pipeline, the scoring job and the validation gate all
  read from it, so they cannot disagree about what the model consumes.
- **The data source is swappable.** A `DataSource` interface has a
  `SqlAnalyticsSource` (SQLAlchemy) for production and an `InMemorySource` for
  tests, so the whole pipeline runs in CI without a database.
- **The model is behind a factory.** `backend: lightgbm` is the production
  model (with the tuned hyperparameters from the notebook). `backend:
random_forest` is a scikit-learn fallback that needs no extra dependency —
  useful for CI and local smoke runs.
- **Runs are immutable and versioned.** Every run is keyed by
  `run_id = {as_of}__{UTC-timestamp}Z` and never overwritten. Only promotion
  advances the mutable `latest.json` pointer, so rollback is just repointing.

---

## Data contract (analytics input table)

The pipeline expects a table (default `analytics.customer_features`) where each
row is one customer as observed in one snapshot. Required columns:

| Column                 | Type      | Notes                                                          |
| ---------------------- | --------- | -------------------------------------------------------------- |
| `CUSTOMER_NO`          | string    | Customer identifier.                                           |
| `snapshot_date`        | date      | Partition key for point-in-time extraction.                    |
| `CHURN`                | int (0/1) | Target. Required for training; not for scoring.                |
| 22 numeric features    | numeric   | `AGE`, `ANCIENNETE_MOIS`, `SALARY`, … `RATIO_ENT_SORT`         |
| 4 categorical features | string    | `NATURE_CLIENT`, `MARITAL_STATUS`, `PARTYCLASS`, `NATIONALITY` |

The full feature list lives in `src/churn_pipeline/schema.py`.

**Leakage blocklist (must NOT be present as features):** `FLAG_INACTIF_6M`,
`FLAG_INACTIF_3M`, `JOURS_INACTIVITE`, `NB_COMPTES_ACTIFS`, `NB_COMPTES_FERMES`.
These either define or are mechanically derived from the churn label. If an
upstream ETL change leaks one of these into the feature set, the validation
gate aborts the run.

### Output table (`analytics.churn_scores`)

| Column          | Description                                                    |
| --------------- | -------------------------------------------------------------- |
| `CUSTOMER_NO`   | Customer identifier.                                           |
| `CHURN_SCORE`   | Calibrated churn probability `[0,1]`.                          |
| `CHURN_PRED`    | 0/1 decision at the cost-optimised threshold.                  |
| `RISK_LEVEL`    | `CRITIQUE` ≥0.70, `ELEVE` ≥0.50, `MOYEN` ≥0.30, else `FAIBLE`. |
| `SNAPSHOT_DATE` | The snapshot scored.                                           |
| `MODEL_RUN_ID`  | Lineage: which model produced the score.                       |

Writes are idempotent per snapshot — re-scoring a date replaces that date's
rows.

---

## Installation

```bash
pip install -e .            # core: pandas, numpy, scikit-learn, joblib, PyYAML, SQLAlchemy
pip install -e ".[lightgbm]"  # production model backend
pip install -e ".[postgres]"  # psycopg2 driver
pip install -e ".[dev]"       # pytest
```

Python 3.11+. LightGBM needs `libgomp1` on the host (already in the Dockerfile).

---

## Configuration

All settings live in `config/config.yaml`. Secrets and per-environment values
are injected from the environment with `${VAR}` / `${VAR:-default}`
interpolation — no secrets in the file. Point `--config` at a different file
per environment, or override the referenced env vars. See `.env.example`.

The values that matter most:

- `database.url` – SQLAlchemy URL of the analytics DB (`${CHURN_DB_URL}`).
- `model.backend` – `lightgbm` (prod) or `random_forest` (dependency-light).
- `threshold.cost_fp` / `cost_fn` – the business costs (TND) that set the
  decision threshold. Defaults 50 / 500, from the notebook.
- `registry.base_dir` – where versioned runs are stored (`${CHURN_REGISTRY_DIR}`).
- `scoring.write_to_db` – set `true` in prod to publish scores to the DB.

---

## Usage

```bash
# Running ingestion pipeline
docker compose --profile ingest run --rm ingest
# Train on the latest available snapshot, promote it, and score
churn-pipeline train

# Train on a specific point-in-time snapshot
churn-pipeline train --as-of 2026-06-01

# Train without promoting (e.g. a candidate to inspect before going live)
churn-pipeline train --as-of 2026-06-01 --no-promote --no-score

# Score a snapshot with the current production model
churn-pipeline score --as-of 2026-06-01

# Score with a specific historical model version
churn-pipeline score --as-of 2026-06-01 --run-id 2026-05-01__20260501T030000Z


```

`train` prints the run manifest (metrics, threshold, calibration, lineage) as
JSON. Exit code is non-zero on any failure so a scheduler marks the task failed
and alerts.

---

## Scheduling

The CLI is built to be driven by a scheduler. Monthly retrain + daily score is
a typical cadence.

**cron**

```cron
# Retrain on the 2nd of each month (gives ETL time to land the snapshot)
0 3 2 * *  cd /opt/churn-pipeline && churn-pipeline train  >> /var/log/churn/train.log 2>&1
# Score every morning with the production model
0 6 * * *  cd /opt/churn-pipeline && churn-pipeline score  >> /var/log/churn/score.log 2>&1
```

**Airflow** (sketch)

```python
train = BashOperator(
    task_id="train_churn",
    bash_command="churn-pipeline train --as-of {{ ds }}",
)
score = BashOperator(
    task_id="score_churn",
    bash_command="churn-pipeline score --as-of {{ ds }}",
)
train >> score
```

Because every run is keyed by its `--as-of` date, backfills and reruns are
deterministic and never clobber prior runs.

---

## Testing

```bash
pytest                      # full suite (uses InMemorySource + random_forest)
```

Tests cover preprocessing (frozen order, unseen-category handling, no nulls),
the validation/leakage gate, cost-based threshold selection, point-in-time
snapshot resolution, and an end-to-end training→register→score smoke test —
all without a database or LightGBM.

---

## Project layout

```
src/churn_pipeline/
  schema.py          canonical features, target, leakage list, risk tiers
  config.py          dataclass config + YAML loader with env interpolation
  exceptions.py      typed error hierarchy
  data/
    sources.py       DataSource interface; SQL + in-memory implementations
    extract.py       point-in-time snapshot resolution + extraction
  validation/checks.py   leakage guard + snapshot data-contract checks
  features/preprocessing.py   fit/transform encoder + imputer, frozen columns
  models/
    factory.py       LightGBM / RandomForest backends + tuned defaults
    train.py         stratified split, class weighting, early stopping
    evaluate.py      AUC / KS / Gini / F1, decile lift
    threshold.py     cost- or F1-optimal decision threshold
    calibrate.py     isotonic / sigmoid probability calibration
  registry/registry.py   immutable versioned runs + production pointer
  scoring/score.py   apply model → scored table; idempotent DB write
  pipeline.py        7-stage orchestration → TrainingRun
  cli.py             `train` / `score` entry points
```
