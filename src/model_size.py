"""Class-notes extension, problem 2: the AI agent must not need a 1-billion-parameter model.

Counts the learned numbers in every model the system loads. Neural networks and linear models are counted in
parameters; tree ensembles have no weights, so their stored numbers (one threshold or leaf value per node) are
counted instead, which is an upper-bound style count.
"""
import joblib
import numpy as np

LIMIT = 1_000_000_000


def _trees_nodes(est):
    est = est[-1] if hasattr(est, "steps") else est
    name = type(est).__name__
    if name == "RandomForestClassifier":
        return int(sum(t.tree_.node_count for t in est.estimators_)), "tree nodes (thresholds / leaf values)"
    if name == "XGBClassifier":
        df = est.get_booster().trees_to_dataframe()
        return int(len(df)), "tree nodes (thresholds / leaf values)"
    if name == "LogisticRegression":
        return int(est.coef_.size + est.intercept_.size), "weights + biases"
    raise ValueError(name)


def count_all():
    import torch

    from src.text import MLP_MODEL, TFIDF_MODEL, get_encoder
    rows = []
    enc = get_encoder()
    rows.append(["all-MiniLM-L6-v2 sentence encoder (Parts C, D, E)",
                 int(sum(p.numel() for p in enc.parameters())), "transformer parameters"])
    ck = torch.load(MLP_MODEL, map_location="cpu")
    rows.append(["Ticket MLP (routing, Part C)", int(sum(v.numel() for v in ck["state_dict"].values())),
                 "weights + biases"])
    tf = joblib.load(TFIDF_MODEL)
    rows.append(["TF-IDF + logistic regression (Part C)", int(tf[-1].coef_.size + tf[-1].intercept_.size),
                 "weights + biases"])
    for v in ["v1", "v2"]:
        b = joblib.load(f"models/model_{v}.pkl")
        n, unit = _trees_nodes(b["model"])
        rows.append([f"Refund-risk model_{v} ({b['name']})", n, unit])
    seg = joblib.load("models/segmenter.pkl")
    rows.append(["K-Means segmenter (3 centres x 3 features + scaler)",
                 int(seg["kmeans"].cluster_centers_.size + 2 * seg["scaler"].mean_.size), "centres + scaler stats"])
    total = int(np.sum([r[1] for r in rows]))
    return rows, total


if __name__ == "__main__":
    rows, total = count_all()
    for r in rows:
        print(f"{r[0]:60s} {r[1]:>12,d}  {r[2]}")
    print(f"TOTAL {total:,d}  ({total / LIMIT * 100:.3f}% of 1 billion)")
