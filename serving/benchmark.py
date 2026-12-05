"""Empirical latency / throughput profiling (ablation: HTTP vs in-process vs batch).

    python -m serving.benchmark --n 2000      -> reports/benchmark.json
Starts its own uvicorn server on --port, fires real held-out rows at /predict.
"""
import argparse
import json
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import joblib
import numpy as np

from src.data_pipeline import RAW_FEATURES, ROOT, load, temporal_split


def pct(ms):
    a = np.asarray(ms)
    return {"n": len(a), "mean_ms": round(a.mean(), 3), "p50_ms": round(np.percentile(a, 50), 3),
            "p95_ms": round(np.percentile(a, 95), 3), "p99_ms": round(np.percentile(a, 99), 3),
            "max_ms": round(a.max(), 3)}


def timed_post(client, body):
    t = time.perf_counter()
    r = client.post("/predict", json=body)
    r.raise_for_status()
    return (time.perf_counter() - t) * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--concurrency", type=int, default=8)
    a = ap.parse_args()

    _, _, test = temporal_split(load())
    X = test[RAW_FEATURES]
    bodies = [dict(zip(RAW_FEATURES, map(float, row))) for row in X.sample(a.n, random_state=0).to_numpy()]
    out = {"host": {"python": platform.python_version(), "cpu": platform.processor() or platform.machine()}}

    # 1) In-process model only (no HTTP): isolates pure scoring cost.
    model = joblib.load(ROOT / "artifacts" / "model.joblib")
    rows = [X.iloc[[i]] for i in range(300)]
    for r in rows[:20]:
        model.predict_proba(r)
    ms = []
    for r in rows:
        t = time.perf_counter(); model.predict_proba(r); ms.append((time.perf_counter() - t) * 1e3)
    out["in_process_single_row"] = pct(ms)

    # 1b) Component breakdown: preprocessing vs tree scoring.
    prep, clf = model.named_steps["prep"], model.named_steps["clf"]
    z = prep.transform(rows[0])
    for name, fn in (("preprocess_only", lambda r: prep.transform(r)),
                     ("lgbm_predict_only", lambda r: clf.predict_proba(z))):
        ms = []
        for r in rows:
            t = time.perf_counter(); fn(r); ms.append((time.perf_counter() - t) * 1e3)
        out[name] = pct(ms)

    # 2) Batch throughput (vectorized scoring).
    out["batch_throughput"] = []
    for bs in (1, 100, 1000, 10000, len(X)):
        chunk = X.iloc[:bs]
        reps = max(1, 2000 // bs)
        t = time.perf_counter()
        for _ in range(reps):
            model.predict_proba(chunk)
        dt = (time.perf_counter() - t) / reps
        out["batch_throughput"].append({"batch_size": bs, "seconds": round(dt, 5),
                                        "records_per_sec": round(bs / dt)})

    # 3) Real HTTP through uvicorn (single worker).
    srv = subprocess.Popen([sys.executable, "-m", "uvicorn", "serving.app:app", "--port", str(a.port),
                            "--log-level", "warning"], cwd=ROOT)
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{a.port}", timeout=10) as c:
            for _ in range(100):
                try:
                    if c.get("/health").status_code == 200:
                        break
                except httpx.TransportError:
                    time.sleep(0.2)
            for b in bodies[:50]:                       # warm-up, discarded
                timed_post(c, b)
            out["http_sequential"] = pct([timed_post(c, b) for b in bodies])

            t = time.perf_counter()
            with ThreadPoolExecutor(a.concurrency) as ex:
                lat = list(ex.map(lambda b: timed_post(c, b), bodies))
            wall = time.perf_counter() - t
            out["http_concurrent"] = {**pct(lat), "concurrency": a.concurrency,
                                      "requests_per_sec": round(len(bodies) / wall, 1)}

            bad = {"Time": 1, "Amount": "x"}
            out["http_reject_422"] = pct([(lambda: (t0 := time.perf_counter(),
                                                    c.post("/predict", json=bad),
                                                    (time.perf_counter() - t0) * 1e3)[2])() for _ in range(300)])
            out["server_stats"] = c.get("/health").json()
    finally:
        srv.terminate(); srv.wait()

    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "benchmark.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
