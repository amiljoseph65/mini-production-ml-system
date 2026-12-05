"""Feature-drift report: PSI + two-sample KS of a scoring window vs the training reference.

    python -m monitoring.drift                    # reference=train sample, current=held-out test
    python -m monitoring.drift --current new.csv  # any batch of raw transactions
Alert policy (see report): PSI >= 0.10 warn, PSI >= 0.25 or KS p<0.01 with D>=0.1 -> alert.
"""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.data_pipeline import ROOT, load, temporal_split

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount", "hour"]


def psi(ref, cur, bins=10):
    """Population Stability Index with quantile bins taken from the reference."""
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def with_hour(df):
    return df.assign(hour=(df["Time"] % 86400) / 3600)


def report(ref: pd.DataFrame, cur: pd.DataFrame):
    ref, cur = with_hour(ref), with_hour(cur)
    rows = []
    for f in FEATURES:
        p = psi(ref[f].to_numpy(float), cur[f].to_numpy(float))
        ks = ks_2samp(ref[f].dropna(), cur[f].dropna())
        status = ("ALERT" if p >= 0.25 or (ks.pvalue < 0.01 and ks.statistic >= 0.1)
                  else "WARN" if p >= 0.10 else "ok")
        rows.append({"feature": f, "psi": round(p, 4), "ks_D": round(float(ks.statistic), 4),
                     "ks_p": float(ks.pvalue), "status": status})
    return pd.DataFrame(rows).sort_values("psi", ascending=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--current")
    a = ap.parse_args()
    ref = pd.read_parquet(ROOT / "artifacts" / "drift_reference.parquet")
    cur = pd.read_csv(a.current) if a.current else temporal_split(load())[2]
    df = report(ref, cur)
    print(df.to_string(index=False))
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "drift.json").write_text(json.dumps(df.to_dict("records"), indent=2))
