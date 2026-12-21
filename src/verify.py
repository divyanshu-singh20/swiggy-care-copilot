"""Check the brief's acceptance criteria against the committed files and code. Usage: python -m src.verify"""
import os
import re
import subprocess

import numpy as np
import pandas as pd

REQUIRED = ["README.md", "requirements.txt", "app.py", "src/generate_data.py", "src/data.py", "src/features.py",
            "src/segments.py", "src/train.py", "src/predict.py", "src/text.py", "src/rag.py", "src/llm.py",
            "src/tools.py", "src/memory.py", "src/agent.py", "models/model_registry.md", "prompts/system_prompt.md",
            "docs/data_audit.md", "docs/eda_findings.md", "docs/modelling_report.md", "docs/text_report.md",
            "docs/rag_report.md", "docs/agent_report.md", "docs/api_log.md", "data/raw/orders.csv",
            "data/raw/tickets.csv", "data/raw/policies.md", "models/model_v1.pkl", "models/model_v2.pkl"]
checks = []


def check(name, ok):
    checks.append((name, bool(ok)))
    print(("PASS " if ok else "FAIL ") + name)


def main():
    from src.agent import run_agent
    from src.data import clean_orders, read_orders, read_tickets
    from src.features import build_features
    from src.llm import build_prompt, mock_llm
    from src.memory import Memory
    from src.predict import RISK_THRESHOLD, load_model, predict_batch, predict_one
    from src.rag import retrieve, section_chunks, load_handbook
    from src.text import classify_ticket, clean_text
    from src.tools import get_order_details

    # Part A
    check("every required path exists", all(os.path.exists(p) for p in REQUIRED))
    req = open("requirements.txt").read().split()
    check("requirements pinned with ==", all("==" in r for r in req))
    readme = open("README.md").read()
    heads = ["Overview", "Setup", "How to reproduce", "Repository layout", "Versions used", "Results summary",
             "Model card", "Monitoring and retraining", "Versioning", "Responsible AI checklist"]
    check("README has all headings", all(f"## {h}" in readme for h in heads))
    log = subprocess.run(["git", "log", "--format=%s", "main"], capture_output=True, text=True).stdout.splitlines()
    check(f"git main has >= 15 commits ({len(log)})", len(log) >= 15)
    check("each Part A-F named in a commit", all(any(f"Part {p}" in m for m in log) for p in "ABCDEF"))
    raw = read_orders()
    check("raw orders 4080 x 21 with 80 duplicates", raw.shape == (4080, 21) and raw.duplicated().sum() == 80)
    c = clean_orders(raw)
    check("clean_orders: 4000 rows, 0 missing, unique order_id",
          len(c) == 4000 and c.isna().sum().sum() == 0 and c.order_id.is_unique)
    f = build_features(c)
    need = ["order_month", "order_dayofweek", "is_weekend", "delay_min", "delay_ratio", "value_per_item",
            "distance_band", "membership_level_code", "customer_id", "order_id", "refund_requested"]
    check("build_features has every listed column", all(x in f.columns for x in need))
    check("distance_band has no missing", f.distance_band.notna().all())
    lv = c.assign(code=f.membership_level_code).groupby("membership_level").code.first()
    check("membership code Basic < Silver < Gold", lv["Basic"] < lv["Silver"] < lv["Gold"])

    # Part B
    check("load_model v1 and v2", load_model("v1") is not None and load_model("v2") is not None)
    md = open("docs/modelling_report.md").read()
    m = re.search(r"Cheapest threshold: ([0-9.]+)", md)
    check("RISK_THRESHOLD equals cheapest threshold in report", m and float(m.group(1)) == RISK_THRESHOLD)

    # Part C
    tk = read_tickets()
    bad = [t for t in tk.ticket_text if re.search(r"http|www\.|@|#|ord\d|[^a-z ]", " ".join(clean_text(t)))]
    check("clean_text clean on all 900 tickets", not bad)
    check("classify_ticket late example -> late_delivery",
          classify_ticket("my order has not arrived and it is late")[0] == "late_delivery")
    import json
    tr = json.load(open("data/processed/text_results.json"))
    check(f"classifier 1 macro-F1 >= 0.85 ({tr['tfidf_macro']:.4f})", tr["tfidf_macro"] >= 0.85)

    # Part D
    sc = section_chunks(load_handbook())
    check("section chunker -> 12 chunks with IDs", len(sc) == 12 and all(re.match(r"P\d\d", x["id"]) for x in sc))
    r = retrieve("Can I use two coupons together?", 3)
    check("retrieve sorted by descending score", all(r[i]["score"] >= r[i + 1]["score"] for i in range(len(r) - 1)))
    p = build_prompt("q", [{"source": "P05", "text": "x."}], [])
    check("prompt has the five labelled sections",
          all(f"### {s}" in p for s in ["Goal", "Context", "Constraint", "Format", "Example"]))
    check("mock_llm deterministic", mock_llm(p) == mock_llm(p))

    # Part E
    check("malformed ID -> error, no raise", "error" in get_order_details("ORD00026"))
    a = run_agent("Where is ORD00026?", Memory())
    check("malformed ID refused with no tool", a["tools_called"] == [])
    a = run_agent("   ", Memory())
    check("empty message refused with no tool", a["tools_called"] == [])
    a = run_agent("ORD999999 never reached me", Memory())
    check("unknown ID: only get_order_details", a["tools_called"] == ["get_order_details"])
    check("trace keys", all({"thought", "action", "action_input", "observation"} <= set(t) for t in a["trace"]))
    ag = open("docs/agent_report.md").read()
    check("8/8 scenarios match", "Matches: **8/8**" in ag)

    # Part F
    rows = c.drop(columns=["refund_requested"]).to_dict("records")
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:  # works on Windows, macOS and Linux
        pb = predict_batch("data/processed/orders_clean.csv", os.path.join(tmp, "verify_scores.csv"))
    idx = list(range(7, 4000, 197))[:20]
    check("predict_one == predict_batch within 1e-9 on 20 orders",
          max(abs(predict_one(rows[i]) - pb[i]) for i in idx) <= 1e-9)
    api = open("docs/api_log.md").read()
    check("api_log has 3+ calls and a 422 for each POST endpoint",
          all(api.count(f"POST {e} -> HTTP") >= 3 and f"POST {e} -> HTTP 422" in api
              for e in ["/predict-risk", "/triage", "/ask"]))

    # Class-notes extensions
    import sqlite3
    import tempfile
    os.environ["SCC_RUNTIME_DB"] = os.path.join(tempfile.mkdtemp(), "verify_runtime.db")
    from src.agent_store import list_tickets, read_log
    from src.model_size import LIMIT, count_all
    con = sqlite3.connect("data/processed/care.db")
    n = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
         for t in ["policies", "faqs", "customers", "suppliers", "logistics", "orders"]}
    con.close()
    check(f"care.db tables filled {n}", n["policies"] == 12 and n["faqs"] >= 24 and n["customers"] == 1048
          and n["logistics"] == 4000 and n["suppliers"] > 0)
    import joblib
    from src.text import TFIDF_MODEL
    check("TF-IDF ticket model loads outside src.text", joblib.load(TFIDF_MODEL).predict(["app crashes"])[0] != "")
    m = Memory(session_id="verify")
    r = run_agent("ORD000266 was delivered so late, what do I get?", m)
    check("late order raises a ticket", r["ticket"] is not None and "raise_ticket" in r["tools_called"])
    small = Memory(session_id="verify-small", token_budget=1500)
    from src.agent import SESSION_SCRIPT
    rules = [run_agent(x, small)["rule"] for x in SESSION_SCRIPT[:6]]
    check(f"small token budget is never exceeded ({small.tokens_used} <= 1500) and hands off",
          small.tokens_used <= 1500 and "R8" in rules)
    check("agent-only log written", len(read_log()) >= 7 and len(list_tickets()) >= 2)
    rows, total = count_all()
    check(f"all models below 1 billion parameters ({total:,})", total < LIMIT)
    check("API log covers /orders, /customers, /faqs and /tickets",
          all(f"GET {p}" in api for p in ["/orders/", "/customers/", "/faqs", "/tickets"]))
    from src.care_db import customer_profile
    cp = customer_profile("C0861")
    need_cols = ["name", "phone", "address_line", "area", "city", "pincode", "customer_age", "preferred_payment_mode",
                 "payment_instrument_masked", "total_spent_inr", "purchase_freq_per_month"]
    check("customer profile has name, phone, address, age, payment details and purchase frequency",
          cp is not None and all(cp.get(c) not in (None, "") for c in need_cols))
    con = sqlite3.connect("data/processed/care.db")
    phones = [r[0] for r in con.execute("SELECT phone FROM customers")]
    instr = [r[0] for r in con.execute("SELECT payment_instrument_masked FROM customers")]
    con.close()
    check("phones only in the unallotted +91 5 series; no full card or UPI numbers stored",
          all(re.match(r"^\+91 5\d{4} \d{5}$", p) for p in phones)
          and not any(re.search(r"\d{8,}", i) for i in instr))
    print(f"\n{sum(ok for _, ok in checks)}/{len(checks)} checks passed")


if __name__ == "__main__":
    main()
