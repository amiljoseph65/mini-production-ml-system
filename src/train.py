"""Train baseline + LightGBM, tune threshold on validation, export artifacts.

    python -m src.train
"""
import json
import time

import joblib
import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import Pipeline

from src.data_pipeline import RAW_FEATURES, ROOT, build_preprocessor, load, temporal_split, xy

ART = ROOT / "artifacts"
SEED = 42
GRID = [dict(num_leaves=n, learning_rate=lr, min_child_samples=m)
        for n in (15, 31) for lr in (0.03, 0.08) for m in (20, 100)]


def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    i = int(np.nanargmax(f1[:-1]))
    return float(thr[i]), float(f1[i])


def main():
    ART.mkdir(exist_ok=True)
    train, val, test = temporal_split(load())
    Xtr, ytr = xy(train)
    Xva, yva = xy(val)
    spw = (ytr == 0).sum() / (ytr == 1).sum()           # ~497: weight for the rare class

    # Baseline: interpretable class-weighted logistic regression.
    base = Pipeline([("prep", build_preprocessor()),
                     ("clf", LogisticRegression(class_weight="balanced", max_iter=2000, C=0.1))])
    base.fit(Xtr, ytr)
    base_ap = average_precision_score(yva, base.predict_proba(Xva)[:, 1])
    print(f"baseline logreg  val PR-AUC={base_ap:.4f}")

    # Fit the preprocessor once on TRAIN, reuse for the tuning loop.
    prep = build_preprocessor().fit(Xtr)
    Ztr, Zva = prep.transform(Xtr), prep.transform(Xva)

    results = []
    for params in GRID:
        m = lgb.LGBMClassifier(n_estimators=2000, scale_pos_weight=spw, subsample=0.8,
                               subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                               random_state=SEED, verbose=-1, **params)
        m.fit(Ztr, ytr, eval_set=[(Zva, yva)], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(100, verbose=False)])
        ap = average_precision_score(yva, m.predict_proba(Zva)[:, 1])
        results.append({**params, "best_iter": int(m.best_iteration_), "val_pr_auc": round(ap, 4)})
        print(results[-1])
    best = max(results, key=lambda r: r["val_pr_auc"])

    # Refit final model with the chosen params / iteration count, as one pipeline.
    hp = {k: best[k] for k in ("num_leaves", "learning_rate", "min_child_samples")}
    model = Pipeline([("prep", build_preprocessor()),
                      ("clf", lgb.LGBMClassifier(n_estimators=best["best_iter"], scale_pos_weight=spw,
                                                 subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                                 reg_lambda=1.0, random_state=SEED, verbose=-1, **hp))])
    t0 = time.time()
    model.fit(Xtr, ytr)
    fit_s = time.time() - t0

    # Threshold tuned on VALIDATION only (test stays untouched until evaluate.py).
    thr, f1 = best_f1_threshold(yva, model.predict_proba(Xva)[:, 1])
    base_thr, _ = best_f1_threshold(yva, base.predict_proba(Xva)[:, 1])

    joblib.dump(model, ART / "model.joblib")
    joblib.dump(base, ART / "fallback_logreg.joblib")
    # Reference distribution for drift monitoring = training features.
    Xtr.sample(20000, random_state=SEED).to_parquet(ART / "drift_reference.parquet")
    meta = {"features": RAW_FEATURES, "threshold": thr, "fallback_threshold": base_thr,
            "val_f1_at_threshold": f1, "train_prior": float(ytr.mean()),
            "scale_pos_weight": float(spw), "best_params": best, "grid": results,
            "baseline_val_pr_auc": base_ap, "fit_seconds": fit_s,
            "split_sizes": {"train": len(train), "val": len(val), "test": len(test)},
            # clip bounds for extreme outliers at serving time (train 0.01/99.99 pct, widened)
            "clip": {c: [float(Xtr[c].quantile(0.0001)) * 3 if Xtr[c].quantile(0.0001) < 0 else 0.0,
                         float(Xtr[c].quantile(0.9999)) * 3] for c in RAW_FEATURES if c != "Time"}}
    (ART / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"chosen {best}; threshold={thr:.4f} val F1={f1:.4f}; saved to {ART}")


if __name__ == "__main__":
    main()
