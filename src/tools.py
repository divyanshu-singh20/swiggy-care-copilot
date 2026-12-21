"""Part E: the four agent tools. Each returns a dict; invalid or unknown order IDs return {"error": ...}."""
import os
import re
from functools import lru_cache

import pandas as pd

from src.data import CLEAN_ORDERS

ORDER_ID_RE = re.compile(r"^ORD\d{6}$")
P01_TIERS = [(60, 100), (30, 50)]  # (minimum delay in minutes, INR credit), checked in this order


@lru_cache(maxsize=1)
def _orders():
    df = pd.read_csv(CLEAN_ORDERS)
    return df.set_index("order_id", drop=False)


def _validate(order_id):
    if not isinstance(order_id, str) or not ORDER_ID_RE.match(order_id):
        return {"error": f"malformed order ID {order_id!r}: expected ORD followed by exactly six digits"}
    if order_id not in _orders().index:
        return {"error": f"order {order_id} not found"}
    return None


def get_order_details(order_id):
    """Look up an order in data/processed/orders_clean.csv.

    Returns order_id, city, payment_mode, promised_eta_min, actual_delivery_min, delay_min, order_value_inr and
    membership_level, or {"error": ...} when the ID is malformed (not ORD + six digits) or not found."""
    err = _validate(order_id)
    if err:
        return err
    r = _orders().loc[order_id]
    return {"order_id": order_id, "city": r["city"], "payment_mode": r["payment_mode"],
            "promised_eta_min": int(r["promised_eta_min"]), "actual_delivery_min": int(r["actual_delivery_min"]),
            "delay_min": int(r["actual_delivery_min"] - r["promised_eta_min"]),
            "order_value_inr": int(r["order_value_inr"]), "membership_level": r["membership_level"]}


def check_delay_compensation(order_id):
    """Apply policy P01 exactly: delay >= 60 min -> INR 100, delay >= 30 min -> INR 50, otherwise INR 0.

    Returns order_id, delay_min, compensation_inr and policy_id ("P01"), or {"error": ...}."""
    d = get_order_details(order_id)
    if "error" in d:
        return d
    amount = next((inr for limit, inr in P01_TIERS if d["delay_min"] >= limit), 0)
    return {"order_id": order_id, "promised_eta_min": d["promised_eta_min"],
            "actual_delivery_min": d["actual_delivery_min"], "delay_min": d["delay_min"],
            "compensation_inr": amount, "policy_id": "P01"}


def predict_refund_risk(order_id):
    """Build the order's features with the Part A functions, score it with models/model_v2.pkl and compare with
    RISK_THRESHOLD. Returns order_id, risk_probability, risk_threshold, is_high_risk, or {"error": ...}."""
    from src.predict import RISK_THRESHOLD, predict_one
    err = _validate(order_id)
    if err:
        return err
    row = _orders().loc[order_id].drop(labels=["refund_requested"]).to_dict()
    p = predict_one(row, version="v2")
    return {"order_id": order_id, "risk_probability": round(p, 4), "risk_threshold": RISK_THRESHOLD,
            "is_high_risk": bool(p >= RISK_THRESHOLD), "model_version": "v2"}


def search_policy(query):
    """Retrieve the top-3 policy sections for a query with the Part D retriever.

    Returns {"query", "results": [{"policy_id", "text", "score"}, ...]} sorted by descending score."""
    from src.rag import retrieve
    res = retrieve(query, k=3)
    return {"query": query, "results": [{"policy_id": r["source"], "text": r["text"], "score": round(r["score"], 4)}
                                        for r in res]}
