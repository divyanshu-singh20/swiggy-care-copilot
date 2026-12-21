"""Class-notes extension: learn from the agent-only log and retrain the ticket classifier.

Training labels taken from the log, in order of trust:
  1. corrected_category on a ticket (a care executive confirmed or fixed the category), else
  2. the agent's own predicted category when its confidence was >= PSEUDO_LABEL_MIN (pseudo-labelling).
The new examples are added to the original 720 training tickets, a TF-IDF + logistic regression model is
retrained, and it is evaluated on the SAME 180 held-out test tickets as Part C. The new model is saved as
models/ticket_tfidf_v2.pkl only if its test macro-F1 is not lower than v1's; otherwise v1 stays.

Usage: python -m src.learn_from_log
"""
import os

import joblib
import numpy as np

PSEUDO_LABEL_MIN = 0.95
V2_FILE = os.path.join("models", "ticket_tfidf_v2.pkl")


def labelled_examples(log_rows):
    out = []
    for r in log_rows:
        if not (r["message"] or "").strip() or r["rule"] in ("R0", "R1"):
            continue
        if r.get("corrected_category"):
            out.append((r["message"], r["corrected_category"], "care executive"))
        elif r["category"] and (r["confidence"] or 0) >= PSEUDO_LABEL_MIN:
            out.append((r["message"], r["category"], "pseudo-label"))
    # one example per distinct message
    seen, uniq = set(), []
    for m, c, s in out:
        if m not in seen:
            seen.add(m)
            uniq.append((m, c, s))
    return uniq


def retrain(log_rows, save=True):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline

    from src.data import read_tickets
    from src.text import TFIDF_MODEL, preprocess

    tk = read_tickets()
    texts, y = tk["ticket_text"].tolist(), tk["category"].to_numpy()
    idx_tr, idx_te = train_test_split(np.arange(len(tk)), test_size=0.2, random_state=42, stratify=y)
    new = labelled_examples(log_rows)
    Xtr = [texts[i] for i in idx_tr] + [m for m, _, _ in new]
    ytr = list(y[idx_tr]) + [c for _, c, _ in new]
    Xte, yte = [texts[i] for i in idx_te], y[idx_te]

    v1 = joblib.load(TFIDF_MODEL)
    f1_v1 = f1_score(yte, v1.predict(Xte), average="macro")
    v2 = Pipeline([("tfidf", TfidfVectorizer(analyzer=preprocess)),
                   ("clf", LogisticRegression(max_iter=2000, C=10, random_state=42))]).fit(Xtr, ytr)
    f1_v2 = f1_score(yte, v2.predict(Xte), average="macro")
    kept = f1_v2 >= f1_v1
    if save and kept:
        joblib.dump(v2, V2_FILE)
    return {"log_rows": len(log_rows), "new_examples": len(new),
            "by_source": {s: sum(1 for *_, x in new if x == s) for s in ("care executive", "pseudo-label")},
            "examples": new, "train_size": len(Xtr), "macro_f1_v1": f1_v1, "macro_f1_v2": f1_v2,
            "saved_v2": bool(save and kept)}


if __name__ == "__main__":
    from src.agent_store import read_log
    res = retrain(read_log())
    print({k: v for k, v in res.items() if k != "examples"})
