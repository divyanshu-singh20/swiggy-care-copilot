"""Class-notes extension: the care knowledge database (SQLite, one file, no server).

Builds data/processed/care.db with:
  policies   - the 12 handbook sections
  faqs       - frequently asked and closely related questions, each mapped to its policy
  customers  - one row per customer: synthetic name, masked phone, city, age, tenure, membership,
               preferred payment mode (mode only), purchase frequency
  suppliers  - restaurants (one per city x cuisine) with their average rating and order count
  logistics  - one row per order: delivery partner, distance, promised/actual minutes, delay, weather
  orders     - the cleaned order table linked to the three above

All values are synthetic (seeded). No real phone numbers, addresses, card or account numbers are stored.
Usage: python -m src.care_db
"""
import os
import sqlite3

import numpy as np
import pandas as pd

from src.data import CLEAN_ORDERS
from src.rag import load_handbook, section_chunks

DB_FILE = os.path.join("data", "processed", "care.db")
SEED = 2612

FIRST = ["Aarav", "Vivaan", "Aditya", "Vihaan", "Arjun", "Sai", "Reyansh", "Krishna", "Ishaan", "Rohan", "Ananya",
         "Diya", "Aadhya", "Saanvi", "Myra", "Anika", "Kiara", "Isha", "Meera", "Priya", "Kabir", "Neha", "Rahul",
         "Pooja", "Karan", "Sneha", "Vikram", "Riya", "Arnav", "Tara"]
LAST = ["Sharma", "Verma", "Gupta", "Singh", "Kumar", "Iyer", "Reddy", "Nair", "Patel", "Shah", "Mehta", "Joshi",
        "Das", "Rao", "Khan", "Bose", "Menon", "Pillai", "Chopra", "Malhotra"]

# Frequently asked and closely related questions per policy (written for this database; the 12 graded
# retrieval questions in src/rag.py are deliberately NOT repeated here).
FAQS = {
    "P01": ["What compensation do I get if my food is 45 minutes late?", "Is there a credit for a one-hour delay?",
            "Do I need to apply for the late delivery credit?"],
    "P02": ["How long does a refund to my card take?", "When will a wallet refund show up?",
            "From when is the refund time counted?"],
    "P03": ["An item was missing from my order, what can I do?", "I got the wrong dish, can I get a replacement?",
            "How soon must I report a missing item?"],
    "P04": ["My food was spilled in the bag, will I get a refund?", "Found a hair in my food, what happens now?",
            "Within how much time can I complain about food quality?"],
    "P05": ["My bank was charged but there is no order, when will I get it back?",
            "Payment failed but money was deducted, what should I do?", "What if the reversal does not come in 48 hours?"],
    "P06": ["What is the maximum order value for cash on delivery?", "Why can't I choose cash for my order?",
            "Can I lose the cash on delivery option?"],
    "P07": ["Can I cancel my order for free?", "What is the fee if I cancel after the restaurant accepts?",
            "Can I cancel after the rider picked up the order?"],
    "P08": ["Can I combine a promo code with wallet cashback?", "Why was my coupon rejected?",
            "How many coupons can I apply on one order?"],
    "P09": ["How do I update my phone number on the account?", "My account is locked, how do I unlock it?",
            "Do I need an OTP to change my mobile number?"],
    "P10": ["The app shows a blank screen, what should I do?", "The app crashes when I pay, how do I fix it?",
            "Will care raise a technical ticket for app problems?"],
    "P11": ["Who gets Gold membership?", "Do Gold members get faster support?",
            "Is delivery free for Gold members on every order?"],
    "P12": ["My complaint has been open for two days, what happens now?", "When is a ticket escalated?",
            "How fast does a senior care executive reply?"],
}


def _masked_phone(rng):
    """A clearly masked, non-dialable display value such as '+91 XXXXX X4821'."""
    return f"+91 XXXXX X{rng.integers(1000, 10000)}"


def build(db_path=DB_FILE):
    rng = np.random.default_rng(SEED)
    orders = pd.read_csv(CLEAN_ORDERS)

    pol = pd.DataFrame([{"policy_id": c["id"], "title": c["title"], "text": c["text"]}
                        for c in section_chunks(load_handbook())])
    faqs = pd.DataFrame([{"faq_id": f"F{pid[1:]}{i + 1}", "policy_id": pid, "question": q}
                         for pid, qs in FAQS.items() for i, q in enumerate(qs)])

    cust = (orders.sort_values("order_id").groupby("customer_id")
            .agg(city=("city", "first"), customer_age=("customer_age", "first"),
                 customer_tenure_days=("customer_tenure_days", "first"), membership_level=("membership_level", "first"),
                 orders_last_90d=("orders_last_90d", "first"), avg_order_value_inr=("avg_order_value_inr", "first"),
                 preferred_payment_mode=("payment_mode", lambda s: s.mode().iloc[0]),
                 orders_in_data=("order_id", "count")).reset_index())
    cust.insert(1, "name", [f"{FIRST[rng.integers(len(FIRST))]} {LAST[rng.integers(len(LAST))]}" for _ in range(len(cust))])
    cust.insert(2, "phone_masked", [_masked_phone(rng) for _ in range(len(cust))])
    cust["purchase_freq_per_month"] = (cust["orders_last_90d"] / 3).round(2)

    sup = orders.groupby(["city", "cuisine_category"]).agg(avg_rating=("restaurant_rating", "mean"),
                                                            orders=("order_id", "count")).reset_index()
    sup.insert(0, "restaurant_id", [f"R{i:03d}" for i in range(1, len(sup) + 1)])
    sup.insert(1, "restaurant_name", [f"{r.city} {r.cuisine_category} Kitchen" for r in sup.itertuples()])
    sup["avg_rating"] = sup["avg_rating"].round(2)

    o = orders.merge(sup[["restaurant_id", "city", "cuisine_category"]], on=["city", "cuisine_category"], how="left")
    riders = {c: [f"DP-{c[:3].upper()}-{i:03d}" for i in range(1, 41)] for c in o["city"].unique()}
    o["delivery_partner_id"] = [riders[c][rng.integers(40)] for c in o["city"]]
    log = pd.DataFrame({"order_id": o["order_id"], "delivery_partner_id": o["delivery_partner_id"],
                        "restaurant_id": o["restaurant_id"], "city": o["city"],
                        "delivery_distance_km": o["delivery_distance_km"], "promised_eta_min": o["promised_eta_min"],
                        "actual_delivery_min": o["actual_delivery_min"],
                        "delay_min": o["actual_delivery_min"] - o["promised_eta_min"], "weather": o["weather"]})
    log["on_time"] = log["delay_min"] <= 0

    order_cols = ["order_id", "customer_id", "restaurant_id", "order_date", "order_hour", "cuisine_category",
                  "payment_mode", "items_count", "order_value_inr", "refund_requested"]
    if os.path.exists(db_path):
        os.remove(db_path)
    con = sqlite3.connect(db_path)
    pol.to_sql("policies", con, index=False)
    faqs.to_sql("faqs", con, index=False)
    cust.to_sql("customers", con, index=False)
    sup.to_sql("suppliers", con, index=False)
    log.to_sql("logistics", con, index=False)
    o[order_cols].to_sql("orders", con, index=False)
    for sql in ["CREATE UNIQUE INDEX ix_cust ON customers(customer_id)", "CREATE UNIQUE INDEX ix_ord ON orders(order_id)",
                "CREATE UNIQUE INDEX ix_log ON logistics(order_id)", "CREATE INDEX ix_faq ON faqs(policy_id)"]:
        con.execute(sql)
    con.commit()
    counts = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
              for t in ["policies", "faqs", "customers", "suppliers", "logistics", "orders"]}
    con.close()
    return counts


def connect(db_path=DB_FILE):
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    return con


def order_profile(order_id, db_path=DB_FILE):
    """Order joined with its customer, supplier (restaurant) and logistics rows, or None."""
    con = connect(db_path)
    row = con.execute("""
        SELECT o.order_id, o.order_date, o.order_hour, o.cuisine_category, o.payment_mode, o.items_count,
               o.order_value_inr,
               c.customer_id, c.name AS customer_name, c.phone_masked, c.city, c.membership_level,
               c.preferred_payment_mode, c.purchase_freq_per_month, c.customer_tenure_days,
               s.restaurant_id, s.restaurant_name, s.avg_rating AS restaurant_avg_rating,
               l.delivery_partner_id, l.delivery_distance_km, l.promised_eta_min, l.actual_delivery_min,
               l.delay_min, l.weather, l.on_time
        FROM orders o JOIN customers c USING (customer_id) JOIN suppliers s USING (restaurant_id)
             JOIN logistics l USING (order_id)
        WHERE o.order_id = ?""", (order_id,)).fetchone()
    con.close()
    return dict(row) if row else None


def faqs_for(policy_id=None, db_path=DB_FILE):
    con = connect(db_path)
    q = "SELECT f.faq_id, f.policy_id, p.title, f.question FROM faqs f JOIN policies p USING (policy_id)"
    rows = con.execute(q + (" WHERE f.policy_id = ?" if policy_id else "") + " ORDER BY f.faq_id",
                       (policy_id,) if policy_id else ()).fetchall()
    con.close()
    return [dict(r) for r in rows]


if __name__ == "__main__":
    print(build())
    print(order_profile("ORD000266"))
