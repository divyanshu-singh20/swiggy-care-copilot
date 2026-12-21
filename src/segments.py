"""Part B task 1: customer segments with K-Means.

Usage: python -m src.segments   # writes orders_model.csv, customer_segments.csv, models/segmenter.pkl
"""
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.features import FEATURES_FILE

SEG_COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
MODEL_TABLE = os.path.join("data", "processed", "orders_model.csv")
SEGMENTS_FILE = os.path.join("data", "processed", "customer_segments.csv")
SEGMENTER_FILE = os.path.join("models", "segmenter.pkl")
SEGMENT_RESULTS = os.path.join("data", "processed", "segment_results.json")
FINAL_K = 3


def customer_table(feats):
    """One row per customer_id with the three segmentation columns."""
    return feats.groupby("customer_id")[SEG_COLS].first().reset_index()


def k_scan(X, ks=range(2, 7)):
    """Inertia and silhouette for each K."""
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
        rows.append({"K": k, "inertia": km.inertia_, "silhouette": silhouette_score(X, km.labels_)})
    return pd.DataFrame(rows)


def name_segments(profile):
    """Give each segment a short business name from its profile (rule based on the means)."""
    names = {}
    for seg, r in profile.iterrows():
        if r["avg_order_value_inr"] > 550:
            names[seg] = "Premium Planners"          # few, large orders
        elif r["orders_last_90d"] >= 9:
            names[seg] = "Loyal Regulars"             # frequent, long tenure, small baskets
        else:
            names[seg] = "New Occasionals"            # few orders, short tenure
    return names


def assign_segment(customer_row, segmenter=None):
    """Assign a segment to a customer from its three columns using the saved scaler + K-Means."""
    segmenter = segmenter or joblib.load(SEGMENTER_FILE)
    x = pd.DataFrame([[float(customer_row[c]) for c in SEG_COLS]], columns=SEG_COLS)
    return int(segmenter["kmeans"].predict(segmenter["scaler"].transform(x))[0])


def main():
    import json
    feats = pd.read_csv(FEATURES_FILE)
    cust = customer_table(feats)
    scaler = StandardScaler().fit(cust[SEG_COLS])
    X = scaler.transform(cust[SEG_COLS])
    scan = k_scan(X)
    km = KMeans(n_clusters=FINAL_K, random_state=42, n_init=10).fit(X)
    cust["segment"] = km.labels_
    model = feats.merge(cust[["customer_id", "segment"]], on="customer_id", how="left")
    assert model["segment"].notna().all() and len(model) == len(feats)
    prof = cust.groupby("segment").agg(customers=("customer_id", "count"),
                                       **{f"mean_{c}": (c, "mean") for c in SEG_COLS})
    prof["order_refund_rate_pct"] = model.groupby("segment")["refund_requested"].mean() * 100
    prof["orders"] = model.groupby("segment").size()
    names = name_segments(prof.rename(columns={f"mean_{c}": c for c in SEG_COLS}))
    prof.insert(0, "name", pd.Series(names))
    os.makedirs("models", exist_ok=True)
    model.to_csv(MODEL_TABLE, index=False)
    cust[["customer_id", "segment"]].to_csv(SEGMENTS_FILE, index=False)
    joblib.dump({"scaler": scaler, "kmeans": km, "columns": SEG_COLS, "names": names}, SEGMENTER_FILE)
    with open(SEGMENT_RESULTS, "w") as f:
        json.dump({"scan": scan.to_dict("records"), "profile": prof.reset_index().to_dict("records"),
                   "n_customers": len(cust)}, f, indent=2, default=float)
    print(scan.to_string(index=False))
    print(prof.to_string())


if __name__ == "__main__":
    main()
