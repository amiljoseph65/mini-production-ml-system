"""Online fraud scoring service.

    uvicorn serving.app:app --port 8000
    curl localhost:8000/health
    curl -X POST localhost:8000/predict -H 'content-type: application/json' -d '{"Time": 1000, "Amount": 12.5, "V14": -9}'

Degradation chain: LightGBM -> logistic-regression fallback -> training prior (always answers).
"""
import json
import logging
import os
import time

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from serving.schemas import Prediction, Transaction
from src.data_pipeline import RAW_FEATURES, ROOT

ART = ROOT / "artifacts"
log = logging.getLogger("fraud-api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

META = json.loads((ART / "metadata.json").read_text())


def _load(name):
    try:
        return joblib.load(ART / name)
    except Exception:  # missing/corrupt artifact must not stop the service from starting
        log.exception("failed to load %s", name)
        return None


MODEL, FALLBACK = _load("model.joblib"), _load("fallback_logreg.joblib")
app = FastAPI(title="Fraud scoring API", version="1.0")
STATS = {"requests": 0, "fallbacks": 0, "rejected": 0}


@app.exception_handler(RequestValidationError)
def reject(_: Request, exc: RequestValidationError):
    # Don't echo raw input back: NaN/inf inputs would break JSON encoding (500 instead of 422).
    STATS["rejected"] += 1
    errs = [{"loc": e["loc"], "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errs})


def _frame(tx: Transaction):
    """Row in training column order; clip extreme numeric outliers to widened train bounds."""
    row, warnings = tx.model_dump(), []
    for col, (lo, hi) in META["clip"].items():
        v = row[col]
        if v is not None and not lo <= v <= hi:
            row[col] = float(np.clip(v, lo, hi))
            warnings.append(f"{col} clipped to training range")
    missing = [c for c in RAW_FEATURES if row[c] is None]
    if missing:
        warnings.append(f"imputed {len(missing)} missing feature(s)")
    return pd.DataFrame([[row[c] if row[c] is not None else np.nan for c in RAW_FEATURES]],
                        columns=RAW_FEATURES), warnings


@app.get("/health")
def health():
    return {"status": "ok" if MODEL is not None else "degraded",
            "primary_loaded": MODEL is not None, "fallback_loaded": FALLBACK is not None,
            "threshold": META["threshold"], **STATS}


@app.post("/predict", response_model=Prediction)
def predict(tx: Transaction):
    t0 = time.perf_counter()
    STATS["requests"] += 1
    X, warnings = _frame(tx)
    chain = [("lightgbm", MODEL, META["threshold"]),
             ("logreg_fallback", FALLBACK, META["fallback_threshold"])]
    if os.getenv("FORCE_PRIMARY_FAIL") == "1":   # chaos switch for testing degradation
        chain = chain[1:]
    for name, model, thr in chain:
        try:
            if model is None:
                raise RuntimeError("artifact not loaded")
            p = float(model.predict_proba(X)[0, 1])
            break
        except Exception as e:
            log.warning("model %s failed: %s", name, e)
            STATS["fallbacks"] += 1
    else:
        # ponytail: prior never crosses the threshold -> "not fraud"; route to manual review downstream
        name, p, thr = "prior_fallback", META["train_prior"], META["threshold"]
        warnings.append("all models unavailable; returned training prior")
    log.info("id=%s model=%s p=%.4f ms=%.2f", tx.transaction_id, name, p,
             (time.perf_counter() - t0) * 1e3)
    return Prediction(transaction_id=tx.transaction_id, fraud_probability=p, is_fraud=p >= thr,
                      threshold=thr, model_used=name, warnings=warnings)
