"""Write README.md from the saved result files so every number matches docs/.

Usage: python -m src.write_readme   (run last)
"""
import json
import os
import platform


def _j(name):
    return json.load(open(os.path.join("data", "processed", name)))


def main():
    import numpy as np
    import pandas as pd
    import sklearn

    from src.md import rows_to_md
    from src.predict import RISK_THRESHOLD
    from src.rag import MIN_SCORE
    from src.text import ROUTING_CLASSIFIER

    tr, tx, rg, api = _j("train_results.json"), _j("text_results.json"), _j("rag_results.json"), _j("api_results.json")
    ext = _j("extensions_results.json")
    v2, fair = tr["v2"], tr["fairness"]
    g = fair["groups"]
    hits = rg["hits"]
    routing = {"tfidf": "TF-IDF + logistic regression", "mlp": "MiniLM embeddings + MLP"}[ROUTING_CLASSIFIER]
    results = rows_to_md(["component", "metric", "value", "source"], [
        ["Part B champion (" + v2["name"] + ")", "test ROC AUC", v2["roc_auc"], "docs/modelling_report.md s.5"],
        ["", f"test precision / recall / F1 at RISK_THRESHOLD={RISK_THRESHOLD}",
         f"{v2['precision_at_thr']:.4f} / {v2['recall_at_thr']:.4f} / {v2['f1_at_thr']:.4f}", "s.6"],
        ["", "test precision / recall / F1 at 0.5", f"{v2['precision']:.4f} / {v2['recall']:.4f} / {v2['f1']:.4f}", "s.5"],
        ["", "test cost at RISK_THRESHOLD (INR)", tr["threshold_costs"][str(RISK_THRESHOLD)], "s.6"],
        ["Part C classifier 1 (TF-IDF + LR)", "test macro-F1", tx["tfidf_macro"], "docs/text_report.md"],
        ["Part C classifier 2 (MiniLM + MLP)", "test macro-F1", tx["mlp_macro"], "docs/text_report.md"],
        ["Part D semantic retrieval, section chunks", "hit@1 / hit@3",
         f"{hits['semantic (section)'][0]}/12 / {hits['semantic (section)'][1]}/12", "docs/rag_report.md"],
        ["Part D semantic retrieval, fixed-size chunks", "hit@1 / hit@3",
         f"{hits['semantic (fixed-size)'][0]}/12 / {hits['semantic (fixed-size)'][1]}/12", "docs/rag_report.md"],
        ["Part D keyword baseline", "hit@1 / hit@3",
         f"{hits['keyword (section)'][0]}/12 / {hits['keyword (section)'][1]}/12", "docs/rag_report.md"],
        ["Part D answer()", "correct policy cited / out-of-scope refused",
         f"{rg['in_ok']}/12 / {rg['out_ok']}/3", "docs/rag_report.md s.6"],
    ])
    R = f"""# Swiggy Care Copilot

## Overview

One Python repository that predicts refund risk for food-delivery orders, routes care tickets to the right queue,
answers care-policy questions from the policy handbook with a citation, and joins these into a tool-using agent with
memory, served through a local FastAPI app. It is built in six connected Parts:

- **Part A** (`src/data.py`, `src/features.py`): audit, cleaning and feature engineering of the order table.
- **Part B** (`src/segments.py`, `src/train.py`, `src/predict.py`): customer segments and the refund-risk model.
- **Part C** (`src/text.py`): ticket cleaning and two ticket classifiers; `classify_ticket` routes tickets.
- **Part D** (`src/rag.py`, `src/llm.py`, `prompts/system_prompt.md`): policy retrieval and grounded answers with a
  deterministic mock LLM.
- **Part E** (`src/tools.py`, `src/memory.py`, `src/agent.py`): the care agent with four tools and three-part memory.
- **Part F** (`app.py`, `src/api_demo.py`): the API, batch versus real-time prediction, and this model card.

All data is **synthetic**, produced by `src/generate_data.py` with a fixed seed. It imitates a food-delivery care
operation; it is not Swiggy's data and contains no real customer information. Money is in INR everywhere. No paid
service, API key or cloud account is used; the "LLM" is the offline `mock_llm` function.

## Setup

Python {platform.python_version()} on a laptop CPU.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

macOS: run `brew install libomp` before using XGBoost. The sentence-embedding model `all-MiniLM-L6-v2` is downloaded
once from the public Hugging Face hub (no key needed) the first time Part C runs and is then cached locally.
To use a local copy of the same model instead (for example on a machine without internet), set the environment
variable `SCC_EMBED_MODEL` to its folder.

## How to reproduce

Run from the repository root, in this order:

```bash
python src/generate_data.py      # data/raw/orders.csv, tickets.csv, policies.md
python -m src.data               # data/processed/orders_clean.csv, docs/data_audit.md, docs/eda_findings.md
python -m src.features           # data/processed/orders_features.csv
python -m src.segments           # orders_model.csv, customer_segments.csv, models/segmenter.pkl
python -m src.train              # models/model_v1.pkl, model_v2.pkl, model_registry.md, docs/modelling_report.md
python -m src.predict            # data/processed/risk_scores.csv (batch scoring of all orders)
python -m src.text               # models/ticket_tfidf_v1.pkl, ticket_mlp_v1.pt, docs/text_report.md
python -m src.rag                # data/processed/policy_store_*.jsonl, docs/rag_report.md
python -m src.agent              # docs/agent_report.md
python -m src.care_db            # data/processed/care.db (FAQs, customers, suppliers, logistics)
python -m src.api_demo           # starts the API on localhost, writes docs/api_log.md
python -m src.extensions         # docs/extensions_report.md (class-notes requirements)
python -m src.write_readme       # this README (numbers read from data/processed/*_results.json)
python -m src.verify             # checks the brief's acceptance criteria
```

Serve the API yourself with `uvicorn app:app --host 127.0.0.1 --port 8000` (localhost only, never deployed).

## Repository layout

```text
README.md, requirements.txt, app.py (Part F API)
data/raw/          orders.csv, tickets.csv, policies.md  (written by the generator, never edited)
data/processed/    every derived file: cleaned and feature tables, segments, scores, vector stores, result JSONs
notebooks/         optional exploration (not used)
src/               generate_data.py, data.py, features.py, segments.py, train.py, predict.py, text.py, rag.py,
                   llm.py, tools.py, memory.py, agent.py, api_demo.py, md.py (Markdown tables), write_readme.py,
                   verify.py (acceptance checks); class-notes extensions: care_db.py, agent_store.py,
                   learn_from_log.py, model_size.py, chat_client.py, extensions.py
data/runtime/      tickets and the agent-only log at run time (git-ignored, created on first use)
models/            segmenter.pkl, model_v1.pkl, model_v2.pkl, model_registry.md, ticket_tfidf_v1.pkl, ticket_mlp_v1.pt
prompts/           system_prompt.md
docs/              data_audit.md, eda_findings.md, modelling_report.md, text_report.md, rag_report.md,
                   agent_report.md, api_log.md, extensions_report.md
```

## Versions used

| item | version |
|---|---|
| Python | {platform.python_version()} |
| NumPy | {np.__version__} |
| pandas | {pd.__version__} |
| scikit-learn | {sklearn.__version__} |

All other packages are pinned in `requirements.txt`. With these versions the generator output matches the brief's
reference counts exactly: 4,080 raw rows, 80 duplicates, 4,000 unique orders, 1,048 customers, 169/195 missing
rating/age cells (165/189 after de-duplication), 427 refunds (10.675%), 900 tickets (150 per category), 12 policies.

## Results summary

{results}

The routing classifier used by `/triage` and the agent is **{routing}**. Retrieval uses section chunks with
`MIN_SCORE = {MIN_SCORE}`.

## Class-notes extensions

Requirements added in class are implemented on top of Parts A-F without changing their graded behaviour; details
and real outputs are in `docs/extensions_report.md`.

| class-notes point | how it is handled |
|---|---|
| Agent raises tickets | `raise_ticket` tool, rules T1-T3, one ticket per issue per session; `GET /tickets` |
| Problem 1: one customer has 10k tokens | {ext['session_tokens']:,} of 10,000 tokens used by the full 12-turn session; the agent checks the budget before every answer and hands off with a ticket (rule R8) instead of exceeding it |
| Problem 2: no 1-billion-parameter model | {ext['params_total']:,} learned numbers in total ({ext['params_total'] / 1e9 * 100:.2f}% of 1 billion) |
| Problem 3: local server with API | FastAPI on 127.0.0.1 and `python -m src.chat_client` (terminal chat over `POST /ask`) |
| FAQ / care database | `data/processed/care.db`: {ext['db']['policies']} policies, {ext['db']['faqs']} FAQs, {ext['db']['customers']:,} customers, {ext['db']['suppliers']} suppliers, {ext['db']['logistics']:,} logistics rows; `GET /faqs`, `GET /orders/{{id}}`, `GET /customers/{{id}}` |
| Agent-only log, learn and train | `agent_log` table written only by the agent; `python -m src.learn_from_log` retrains the TF-IDF ticket model from confirmed and high-confidence logged messages and keeps it only if test macro-F1 does not drop |
| Problem 4: real time | single requests answered in milliseconds after the first call (see `docs/api_log.md`) |

Customer details (name, phone, address, age, payment details, purchase frequency) are served by
`GET /customers/{{id}}`. All customer, supplier and logistics values are synthetic: phones use the +91 5xxxx series
(not allotted to Indian mobiles), addresses are invented, and payment instruments are masked (card last four
digits or masked UPI handle only).

## Model card

- **Intended use.** Rank delivered orders by the probability that the customer will ask for a refund, so care can
  check the riskiest orders proactively; route incoming tickets; answer policy questions with a citation. It supports
  care staff; it does not approve or reject refunds on its own.
- **Data.** Synthetic orders (4,000 unique), tickets (900) and a 12-policy handbook from `src/generate_data.py`
  (seed 2604). Results on real data would differ.
- **Model.** `models/model_v2.pkl`, {v2['name']}, trained on 80% of the orders (stratified, random_state=42), chosen
  by 5-fold cross-validated average precision; decision threshold `RISK_THRESHOLD = {RISK_THRESHOLD}`, the cheapest of
  0.2-0.5 under FP = INR 15, FN = INR 120 (chosen on the test set, so its cost is optimistic).
- **Metrics.** Test ROC AUC {v2['roc_auc']:.4f}; at the threshold precision {v2['precision_at_thr']:.4f}, recall
  {v2['recall_at_thr']:.4f}, F1 {v2['f1_at_thr']:.4f}. Ticket routing macro-F1 {max(tx['tfidf_macro'], tx['mlp_macro']):.4f}.
- **Fairness (city_tier, test set, at the threshold).** Share flagged: Metro {g['Metro']['flag_rate']:.3f}, Tier-2
  {g['Tier-2']['flag_rate']:.3f} (gap {fair['gaps']['flag_rate']:.3f}); recall Metro {g['Metro']['recall']:.3f}, Tier-2
  {g['Tier-2']['recall']:.3f} (gap {fair['gaps']['recall']:.3f}); precision Metro {g['Metro']['precision']:.3f}, Tier-2
  {g['Tier-2']['precision']:.3f} (gap {fair['gaps']['precision']:.3f}). Tier-2 has only {g['Tier-2']['pos']} positive
  test orders, so these gaps are indicative only. See `docs/modelling_report.md` section 8 for the mitigation.
- **Known limitations.** Synthetic data; modest ranking power (most refunds are not predictable from order data
  alone); the threshold and the routing-classifier choice were made on the test sets; cleaning medians, IQR fences and
  segments are computed on all rows; `mock_llm` only copies sentences from the first context chunk and cannot reason
  or combine policies; retrieval refuses questions whose wording is far from every policy.
- **Human oversight rule.** No refund is rejected automatically. Every order at or above RISK_THRESHOLD and every
  ticket escalated under P12 is reviewed by a care executive before any rejection, and compensation beyond P01's fixed
  credits needs a person's approval.

## Monitoring and retraining

| signal | how it is measured | retraining / review trigger |
|---|---|---|
| Refund rate | weekly share of orders with refund_requested = 1 | outside 8.5%-13% (training rate 10.675%) for two weeks in a row |
| Delivery delay distribution | weekly median and 90th percentile of delay_min; population stability index vs training | PSI > 0.2 or median delay moves by more than 5 minutes |
| Model quality on fresh labels | ROC AUC and recall at RISK_THRESHOLD on last month's labelled orders | ROC AUC below 0.72 or recall below 0.35 |
| Ticket category mix | weekly share per category vs the training mix (1/6 each) | any category share changes by more than 10 points, or routing macro-F1 on an audited sample < 0.85 |
| Retrieval health | share of /ask policy questions refused by MIN_SCORE | refusal rate doubles week on week, or any policy text changes (re-embed immediately) |

## Versioning

Code, prompts, reports, the registry and small text configuration belong in **Git**: they are text, diff well and are
reviewed line by line. Data files (`data/raw`, `data/processed`) and binary model artefacts (`models/*.pkl`, `*.pt`,
vector stores) belong in a data-and-model version control system such as **DVC**, which keeps large binaries out of
Git while recording in Git a small pointer file with each artefact's hash. A model cannot be reproduced from code
alone because its weights depend on the exact data version it saw (rows, duplicates, missing values, the split) as
well as the library versions and seeds; if the data changes, the same code trains a different model. In this project
the data is small and generated by a seeded script, so it is committed to Git as the brief requires.

## Responsible AI checklist

| item | status | evidence |
|---|---|---|
| Data representativeness | met (with caveat) | synthetic data, stated everywhere; Metro/Tier-2, payment and weather groups profiled in docs/eda_findings.md (d); real-data validation still needed |
| Missing data and outliers handled | met | docs/data_audit.md "Cleaning choices" (median fills, IQR flag instead of deletion) |
| Bias evaluated on all groups | met | docs/modelling_report.md section 8 (Metro and Tier-2, parity, recall, precision) |
| Stability under cross-validation | met | docs/modelling_report.md sections 4-5 (5-fold CV mean and std) |
| Explainability | met | docs/modelling_report.md section 7 (L1/L2 coefficients, impurity and permutation importance); cited policy IDs in every answer |
| Privacy | met | no real customer data (synthetic names, unallotted +91 5xxxx phone series, invented addresses, masked payment instruments), no secrets in the repository, API on localhost only, chat memory kept per session in process; the agent-only log and tickets live in data/runtime/, which is git-ignored and not exposed by the API |
| Human oversight for high-risk decisions | met | "Human oversight rule" above; policy P12 |
| Continuous monitoring | met (planned) | "Monitoring and retraining" above with concrete triggers |
"""
    open("README.md", "w", encoding="utf-8").write(R)
    print("README written")


if __name__ == "__main__":
    main()
