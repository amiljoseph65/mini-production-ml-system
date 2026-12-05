# Mini Production ML System — Real-time Card Fraud Scoring

BITS Pilani WILP · ML Model Engineering · Graded Assignment 1 (Option B: Financial Transaction Fraud Detection)
Amil Joseph Joy · 2025em1200031

End-to-end system: leak-free temporal split → train-only preprocessing → class-weighted LightGBM vs
logistic baseline → serialized sklearn pipeline (joblib) → FastAPI `/health` + `/predict` with Pydantic
validation and a 3-level fallback chain → latency benchmark (p50/p95/p99) → PSI/KS drift monitor.

## Quickstart (Python 3.11+; tested on 3.13)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.data_pipeline --fetch     # downloads data/creditcard.csv (~100 MB, Kaggle ULB mirror) + prints split
python -m src.train                     # ~2-3 min on 2 CPUs -> artifacts/
python -m src.evaluate                  # -> reports/metrics.json, pr_curve.png, confusion.png
pytest -q                               # 11 tests: schema, edge cases, fallback, offline==online parity
```

Pre-trained artifacts are committed in `artifacts/`, so the API runs without retraining
(the dataset is still needed for `evaluate`, `benchmark`, `drift` and the parity test).

## Serve

```bash
uvicorn serving.app:app --port 8000

curl localhost:8000/health
curl -X POST localhost:8000/predict -H 'content-type: application/json' \
     -d '{"transaction_id":"tx-1","Time":150000,"Amount":12.5,"V14":-9.2,"V17":-6.1}'
# -> {"transaction_id":"tx-1","fraud_probability":...,"is_fraud":...,"threshold":0.963,
#     "model_used":"lightgbm","warnings":["imputed 26 missing feature(s)"]}

curl -X POST localhost:8000/predict -H 'content-type: application/json' -d '{"Time":1,"Amount":"ten"}'   # -> 422
FORCE_PRIMARY_FAIL=1 uvicorn serving.app:app --port 8000    # chaos switch: serve from logistic fallback
```

## Benchmark and drift

```bash
python -m serving.benchmark --n 2000    # starts uvicorn, 2000 real held-out rows -> reports/benchmark.json
python -m monitoring.drift              # PSI + KS, train reference vs test window -> reports/drift.json
python -m monitoring.drift --current some_new_batch.csv
```

## Layout

```
data/            creditcard.csv (fetched, git-ignored)
artifacts/       model.joblib (prep+LightGBM pipeline), fallback_logreg.joblib, metadata.json, drift_reference.parquet
src/             data_pipeline.py  train.py  evaluate.py
serving/         app.py  schemas.py  benchmark.py
monitoring/      drift.py
tests/           test_api.py
reports/         metrics / benchmark / drift JSON + plots used in the PDF report
```

Docker is optional per the brief and not included; the pinned `requirements.txt` is the reproducible environment.
