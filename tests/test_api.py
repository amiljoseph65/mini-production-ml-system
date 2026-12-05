"""Schema + inference-integrity tests.   pytest -q"""
import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import serving.app as api
from src.data_pipeline import RAW_FEATURES, load, temporal_split

client = TestClient(api.app)
BASE = {"Time": 150000.0, "Amount": 49.9, **{f"V{i}": 0.0 for i in range(1, 29)}}


def post(body):
    return client.post("/predict", json=body)


def test_health():
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["primary_loaded"]


def test_valid_payload():
    r = post({**BASE, "transaction_id": "t1"})
    assert r.status_code == 200
    j = r.json()
    assert 0 <= j["fraud_probability"] <= 1 and j["model_used"] == "lightgbm" and j["transaction_id"] == "t1"


@pytest.mark.parametrize("bad", [
    {k: v for k, v in BASE.items() if k != "Amount"},   # required field missing
    {**BASE, "Amount": "ten"},                          # wrong type
    {**BASE, "Amount": -5},                             # out of domain
    {**BASE, "merchant": "x"},                          # unknown field
])
def test_malformed_rejected(bad):
    assert post(bad).status_code == 422


def test_nan_and_inf_rejected():
    r = client.post("/predict", content=b'{"Time": 1, "Amount": NaN}',
                    headers={"content-type": "application/json"})
    assert r.status_code == 422


def test_missing_optional_features_imputed():
    j = post({"Time": 10.0, "Amount": 5.0}).json()
    assert j["model_used"] == "lightgbm" and any("imputed" in w for w in j["warnings"])


def test_extreme_outlier_clipped():
    j = post({**BASE, "V14": -1e9, "Amount": 999_999}).json()
    assert 0 <= j["fraud_probability"] <= 1 and any("clipped" in w for w in j["warnings"])


def test_fallback_chain(monkeypatch):
    monkeypatch.setenv("FORCE_PRIMARY_FAIL", "1")
    assert post(BASE).json()["model_used"] == "logreg_fallback"
    monkeypatch.setattr(api, "FALLBACK", None)
    j = post(BASE).json()
    assert j["model_used"] == "prior_fallback" and j["is_fraud"] is False


def test_api_matches_offline_pipeline():
    """Inference integrity: API score == offline pipeline score for real test rows."""
    _, _, test = temporal_split(load())
    rows = pd.concat([test[test.Class == 1].head(3), test[test.Class == 0].head(3)])
    offline = joblib.load(api.ART / "model.joblib").predict_proba(rows[RAW_FEATURES])[:, 1]
    online = [post(r[RAW_FEATURES].to_dict()).json()["fraud_probability"] for _, r in rows.iterrows()]
    assert np.allclose(offline, online, atol=1e-9)
