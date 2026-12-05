"""Evaluate prior / logistic baseline / LightGBM on val + held-out (future) test.

    python -m src.evaluate      -> reports/metrics.json, reports/pr_curve.png, reports/confusion.png
"""
import json

import joblib
import matplotlib
import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, roc_auc_score)

from src.data_pipeline import ROOT, load, temporal_split, xy

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ART, REP = ROOT / "artifacts", ROOT / "reports"
REVIEW_COST = 5.0   # analyst cost of a false alarm (EUR); a missed fraud costs its Amount


def recall_at_precision(y, p, target=0.90):
    prec, rec, _ = precision_recall_curve(y, p)
    ok = rec[prec >= target]
    return float(ok.max()) if ok.size else 0.0


def metrics(y, p, thr, amount):
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    cost = fp * REVIEW_COST + amount[(y == 1) & (yhat == 0)].sum()
    return {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
            "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
            "f1": f1_score(y, yhat, zero_division=0),
            "f1_macro": f1_score(y, yhat, average="macro", zero_division=0),
            "recall_at_p90": recall_at_precision(y, p), "tp": int(tp), "fp": int(fp),
            "fn": int(fn), "tn": int(tn), "cost_eur": float(cost),
            "fraud_amount_total_eur": float(amount[y == 1].sum())}


def main():
    REP.mkdir(exist_ok=True)
    meta = json.loads((ART / "metadata.json").read_text())
    model, base = joblib.load(ART / "model.joblib"), joblib.load(ART / "fallback_logreg.joblib")
    _, val, test = temporal_split(load())
    out, curves = {}, {}
    for split, df in (("val", val), ("test", test)):
        X, y = xy(df)
        amt = df["Amount"].to_numpy()
        scores = {"prior (dummy)": np.full(len(y), meta["train_prior"]),
                  "logreg baseline": base.predict_proba(X)[:, 1],
                  "lightgbm": model.predict_proba(X)[:, 1]}
        thr = {"prior (dummy)": 0.5, "logreg baseline": meta["fallback_threshold"],
               "lightgbm": meta["threshold"]}
        out[split] = {k: {m: round(float(v), 4) if isinstance(v, float) else v
                          for m, v in metrics(y, s, thr[k], amt).items()} for k, s in scores.items()}
        if split == "test":
            curves = {k: precision_recall_curve(y, s)[:2] for k, s in scores.items()}
            cm = confusion_matrix(y, (scores["lightgbm"] >= meta["threshold"]).astype(int))
    (REP / "metrics.json").write_text(json.dumps(out, indent=2))

    fig, ax = plt.subplots(figsize=(5.5, 4))
    for k, (pr, rc) in curves.items():
        ax.plot(rc, pr, label=f"{k} (AP={out['test'][k]['pr_auc']:.3f})")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall, held-out test (future)")
    ax.legend(loc="lower left", fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(REP / "pr_curve.png", dpi=160)

    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(np.log1p(cm), cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center", color="black" if i != j or v < 1000 else "white")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["legit", "fraud"], yticklabels=["legit", "fraud"],
           xlabel="Predicted", ylabel="Actual", title=f"LightGBM @ thr={meta['threshold']:.3f}")
    fig.tight_layout(); fig.savefig(REP / "confusion.png", dpi=160)
    print(json.dumps(out["test"], indent=1))


if __name__ == "__main__":
    main()
