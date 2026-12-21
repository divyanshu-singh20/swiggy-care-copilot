"""Part A: feature engineering on the cleaned orders.

Usage: python -m src.features   # writes data/processed/orders_features.csv
"""
import os

import pandas as pd

from src.data import CLEAN_ORDERS, DATE_FORMAT

FEATURES_FILE = os.path.join("data", "processed", "orders_features.csv")

DIST_EDGES = [0, 2, 4, 6, 9, 14]
DIST_LABELS = ["0-2km", "2-4km", "4-6km", "6-9km", "9-14km"]
MEMBERSHIP_MAP = {"Basic": 0, "Silver": 1, "Gold": 2}

# Fixed category lists so a single order always produces the same one-hot columns.
ONEHOT_CATEGORIES = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": ["Biryani", "Chinese", "Desserts", "Fast Food", "North Indian", "South Indian"],
    "payment_mode": ["Card", "Cash on Delivery", "UPI", "Wallet"],
    "weather": ["Clear", "Rain"],
}


def _onehot(df, col):
    cats = ONEHOT_CATEGORIES[col]
    unknown = set(df[col].unique()) - set(cats)
    if unknown:
        raise ValueError(f"unknown {col} value(s): {sorted(unknown)}")
    return pd.DataFrame({f"{col}_{c}": (df[col] == c).astype(int) for c in cats}, index=df.index)


def build_features(df):
    """Build the model feature table from cleaned orders (no scaling here; see docs/data_audit.md).

    Works on the full table or on a single cleaned order; refund_requested is kept when present.
    """
    df = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df["order_date"]):
        d = df["order_date"].astype(str).str.slice(0, 10)
        fmt = DATE_FORMAT if d.str.match(r"^\d{2}-\d{2}-\d{4}$").all() else "%Y-%m-%d"
        df["order_date"] = pd.to_datetime(d, format=fmt)

    out = pd.DataFrame(index=df.index)
    out["order_id"] = df["order_id"]
    out["customer_id"] = df["customer_id"]
    numeric = ["order_hour", "items_count", "order_value_inr", "delivery_distance_km", "promised_eta_min",
               "actual_delivery_min", "restaurant_rating", "customer_age", "customer_tenure_days",
               "orders_last_90d", "avg_order_value_inr"]
    for c in numeric:
        out[c] = df[c].astype(float)
    out["is_high_value_order"] = df["is_high_value_order"].astype(str).str.lower().isin(["true", "1"]).astype(int)

    out["order_month"] = df["order_date"].dt.month
    out["order_dayofweek"] = df["order_date"].dt.dayofweek
    out["is_weekend"] = (out["order_dayofweek"] >= 5).astype(int)

    out["delay_min"] = (df["actual_delivery_min"] - df["promised_eta_min"]).astype(float)
    out["delay_ratio"] = out["delay_min"] / df["promised_eta_min"]
    out["value_per_item"] = df["order_value_inr"] / df["items_count"]

    band = pd.cut(df["delivery_distance_km"], bins=DIST_EDGES, labels=DIST_LABELS, right=True, include_lowest=True)
    if band.isna().any():
        raise ValueError("delivery_distance_km outside the distance_band edges")
    out["distance_band"] = band.astype(str)

    out["membership_level_code"] = df["membership_level"].map(MEMBERSHIP_MAP)
    if out["membership_level_code"].isna().any():
        raise ValueError("unknown membership_level")
    out["membership_level_code"] = out["membership_level_code"].astype(int)

    for col in ONEHOT_CATEGORIES:
        out = pd.concat([out, _onehot(df, col)], axis=1)

    if "refund_requested" in df.columns:
        out["refund_requested"] = df["refund_requested"].astype(int)
    return out


def main():
    clean = pd.read_csv(CLEAN_ORDERS)
    feats = build_features(clean)
    feats.to_csv(FEATURES_FILE, index=False)
    print("features", feats.shape, "distance_band missing", int(feats["distance_band"].isna().sum()))
    print(feats["distance_band"].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
