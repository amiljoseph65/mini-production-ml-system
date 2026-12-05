"""Ingestion, feature derivation and leak-free temporal split.

Dataset: ULB/Kaggle "Credit Card Fraud Detection" (284,807 txns over 2 days, 0.17% fraud).
Fetch with:  python -m src.data_pipeline --fetch
"""
import argparse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "creditcard.csv"
URL = ("https://raw.githubusercontent.com/nsethi31/"
       "Kaggle-Data-Credit-Card-Fraud-Detection/master/creditcard.csv")

PCA_COLS = [f"V{i}" for i in range(1, 29)]
RAW_FEATURES = PCA_COLS + ["Amount", "Time"]   # what a caller sends
TARGET = "Class"
SPLIT = (0.60, 0.20, 0.20)                     # train / val / test, by time


def fetch(path: Path = DATA) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {URL} -> {path}")
        urllib.request.urlretrieve(URL, path)
    return path


def load(path: Path = DATA) -> pd.DataFrame:
    df = pd.read_csv(fetch(path))
    df = df.drop_duplicates().reset_index(drop=True)
    return df


def temporal_split(df: pd.DataFrame):
    """Sort by Time and cut at fixed quantiles: training never sees the future."""
    df = df.sort_values("Time", kind="stable").reset_index(drop=True)
    n = len(df)
    a, b = int(n * SPLIT[0]), int(n * (SPLIT[0] + SPLIT[1]))
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


def _hour(x):
    # Time = seconds since first txn; hour-of-day is stationary, raw Time is not.
    return ((np.asarray(x, dtype=float) % 86400) / 3600.0).reshape(-1, 1)


def _hour_name(*_):
    return ["hour"]


def build_preprocessor() -> ColumnTransformer:
    """All statistics (medians, IQR) are learned in .fit() -> fit on TRAIN only."""
    num = Pipeline([("impute", SimpleImputer(strategy="median")),
                    ("scale", RobustScaler())])
    amount = Pipeline([("impute", SimpleImputer(strategy="median")),
                       ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                       ("scale", RobustScaler())])
    hour = Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("hour", FunctionTransformer(_hour, feature_names_out=_hour_name))])
    return ColumnTransformer([("pca", num, PCA_COLS),
                              ("amount", amount, ["Amount"]),
                              ("hour", hour, ["Time"])])


def xy(df: pd.DataFrame):
    return df[RAW_FEATURES], df[TARGET].to_numpy()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    df = load()
    for name, part in zip(("train", "val", "test"), temporal_split(df)):
        print(f"{name:5s} rows={len(part):7d} fraud={part[TARGET].sum():4d} "
              f"rate={part[TARGET].mean():.4%} time=[{part.Time.min():.0f},{part.Time.max():.0f}]")
