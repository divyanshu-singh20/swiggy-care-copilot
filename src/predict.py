"""Parts B and F: load versioned models and score orders, one at a time (real-time) or a whole file (batch).

Usage: python -m src.predict data/processed/orders_clean.csv data/processed/risk_scores.csv
"""
import json
import os
import sys
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src.data import FENCES_FILE
from src.features import build_features
from src.segments import SEGMENTS_FILE, SEGMENTER_FILE, SEG_COLS

RISK_THRESHOLD = 0.2
DEFAULT_VERSION = "v2"
MODEL_FILES = {"v1": os.path.join("models", "model_v1.pkl"), "v2": os.path.join("models", "model_v2.pkl")}


@lru_cache(maxsize=4)
def load_model(version=DEFAULT_VERSION):
    """Load models/model_<version>.pkl; returns a dict with keys model, features, name."""
    if version not in MODEL_FILES:
        raise ValueError(f"unknown model version {version!r}; use one of {sorted(MODEL_FILES)}")
    return joblib.load(MODEL_FILES[version])


@lru_cache(maxsize=1)
def _segment_lookup():
    s = pd.read_csv(SEGMENTS_FILE)
    return dict(zip(s.customer_id, s.segment.astype(int)))


@lru_cache(maxsize=1)
def _segmenter():
    return joblib.load(SEGMENTER_FILE)


@lru_cache(maxsize=1)
def _fences():
    return json.load(open(FENCES_FILE))


def _attach_segments(orders):
    orders = orders.copy()
    look = _segment_lookup()
    seg = orders["customer_id"].map(look)
    missing = seg.isna()
    if missing.any():  # unseen customer: assign with the saved scaler + K-Means
        sg = _segmenter()
        X = sg["scaler"].transform(orders.loc[missing, SEG_COLS].astype(float))
        seg.loc[missing] = sg["kmeans"].predict(X)
    orders["segment"] = seg.astype(int)
    return orders


def _prepare(orders):
    """Cleaned orders (without target) -> model matrix X with the saved feature order."""
    from src.train import model_matrix
    orders = orders.copy()
    if "is_high_value_order" not in orders.columns:
        f = _fences()
        v = orders["order_value_inr"].astype(float)
        orders["is_high_value_order"] = (v < f["lower"]) | (v > f["upper"])
    feats = build_features(orders.drop(columns=["refund_requested"], errors="ignore"))
    feats["segment"] = _attach_segments(orders)["segment"].to_numpy()
    return model_matrix(feats)


def _score(X, version):
    bundle = load_model(version)
    return bundle["model"].predict_proba(X[bundle["features"]])[:, 1]


def predict_one(order_dict, version=DEFAULT_VERSION):
    """Real-time: score one cleaned order (all cleaned columns except refund_requested) -> risk probability."""
    X = _prepare(pd.DataFrame([order_dict]))
    return float(_score(X, version)[0])


def predict_batch(input_csv, output_csv, version=DEFAULT_VERSION):
    """Batch: score every order in input_csv, write order_id, risk_probability, is_risky to output_csv,
    and return the probabilities as a NumPy array."""
    orders = pd.read_csv(input_csv)
    probs = _score(_prepare(orders), version)
    out = pd.DataFrame({"order_id": orders["order_id"], "risk_probability": probs,
                        "is_risky": probs >= RISK_THRESHOLD})
    out.to_csv(output_csv, index=False, float_format="%.12f")
    return probs


if __name__ == "__main__":
    src_csv = sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "processed", "orders_clean.csv")
    dst_csv = sys.argv[2] if len(sys.argv) > 2 else os.path.join("data", "processed", "risk_scores.csv")
    p = predict_batch(src_csv, dst_csv)
    print(f"scored {len(p)} orders, {int((p >= RISK_THRESHOLD).sum())} at or above RISK_THRESHOLD={RISK_THRESHOLD}")
