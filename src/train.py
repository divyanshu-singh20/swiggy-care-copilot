"""Part B tasks 2-9: split, baselines, ensembles, CV, tuning, threshold, regularization, importance,
fairness and versioning. Writes docs/modelling_report.md, models/model_v1.pkl, models/model_v2.pkl,
models/model_registry.md and data/processed/train_results.json.

Usage: python -m src.segments && python -m src.train
"""
import datetime as dt
import json
import os
import re

import joblib
import numpy as np
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.md import df_to_md, rows_to_md
from src.segments import MODEL_TABLE, SEGMENT_RESULTS, FINAL_K

TARGET = "refund_requested"
SEED = 42
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
TUNE_SCORING = "average_precision"
FP_COST, FN_COST = 15, 120
THRESHOLDS = [0.2, 0.3, 0.4, 0.5]
RESULTS_FILE = os.path.join("data", "processed", "train_results.json")
DIST_LABELS = ["0-2km", "2-4km", "4-6km", "6-9km", "9-14km"]
DROP = ["order_id", "customer_id", TARGET, "distance_band", "segment"]


def model_matrix(df):
    """Turn the order-level model table (features + segment) into the numeric X used by every model.
    distance_band and segment are one-hot encoded with fixed categories."""
    X = df.drop(columns=[c for c in DROP if c in df.columns]).astype(float)
    for lab in DIST_LABELS:
        X[f"distance_band_{lab}"] = (df["distance_band"] == lab).astype(float)
    for s in range(FINAL_K):
        X[f"segment_{s}"] = (df["segment"].astype(int) == s).astype(float)
    return X


def split(df):
    """80/20 stratified split with random_state=42."""
    return train_test_split(df, test_size=0.2, random_state=SEED, stratify=df[TARGET])


def metrics(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    return {"precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
            "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, p), "cm": confusion_matrix(y, pred).tolist()}


def cm_md(cm):
    return rows_to_md(["", "pred 0 (no refund)", "pred 1 (refund)"],
                      [["true 0", cm[0][0], cm[0][1]], ["true 1", cm[1][0], cm[1][1]]])


def make_models():
    lr = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=2000, random_state=SEED))])
    rf = RandomForestClassifier(n_estimators=300, oob_score=True, random_state=SEED, n_jobs=-1)
    xgb = XGBClassifier(n_estimators=300, random_state=SEED, n_jobs=2, eval_metric="logloss")
    return {"Logistic regression": lr, "Random forest": rf, "XGBoost": xgb}


def main():
    df = pd.read_csv(MODEL_TABLE)
    seg = json.load(open(SEGMENT_RESULTS))
    train, test = split(df)
    Xtr, Xte = model_matrix(train), model_matrix(test)
    ytr, yte = train[TARGET].to_numpy(), test[TARGET].to_numpy()
    R = {"n_features": Xtr.shape[1], "features": list(Xtr.columns)}
    L = ["# Modelling report (Part B)", "",
         "All numbers below are printed by `python -m src.segments` and `python -m src.train` "
         "(random_state=42 everywhere).", ""]

    # ---- 1. segments
    scan = pd.DataFrame(seg["scan"])
    prof = pd.DataFrame(seg["profile"]).set_index("segment")
    best_sil = scan.loc[scan.silhouette.idxmax(), "K"]
    L += ["## 1. Customer segments", "",
          f"Customer table: **{seg['n_customers']}** customers (one row per customer_id) with orders_last_90d, "
          "avg_order_value_inr and customer_tenure_days, standardised with StandardScaler.", "",
          df_to_md(scan, index=False), "",
          f"**Chosen K = {FINAL_K}.** K={best_sil} has the highest silhouette ({scan.silhouette.max():.3f}), clearly above "
          f"every other K, and it is also the elbow of the inertia curve: inertia drops by "
          f"{scan.inertia[0] - scan.inertia[1]:.0f} from K=2 to K=3 but only by {scan.inertia[1] - scan.inertia[2]:.0f} from "
          "K=3 to K=4. Both measures agree, and three groups are easy for care managers to act on.", "",
          "Segment profile (means are per customer; refund rate is over the orders of that segment):", "",
          df_to_md(prof, nd=2), "",
          "- **Loyal Regulars**: about 14 orders in 90 days, small baskets, about two years of tenure; lowest refund rate.",
          "- **Premium Planners**: few but large orders (about 740 INR), long tenure; highest refund rate.",
          "- **New Occasionals**: about 2 orders in 90 days, around two months of tenure.", "",
          "Saved: `data/processed/orders_model.csv`, `data/processed/customer_segments.csv`, `models/segmenter.pkl`.", ""]

    # ---- 2. split
    L += ["## 2. Train/test split", "",
          "80/20 split stratified on refund_requested (random_state=42); `segment` and `distance_band` are one-hot "
          f"encoded, giving {Xtr.shape[1]} model features.", "",
          rows_to_md(["part", "rows", "refund=0", "refund=1", "refund rate %"],
                     [["train", len(ytr), int((ytr == 0).sum()), int(ytr.sum()), ytr.mean() * 100],
                      ["test", len(yte), int((yte == 0).sum()), int(yte.sum()), yte.mean() * 100]], nd=3), ""]
    R["split"] = {"train": [int((ytr == 0).sum()), int(ytr.sum())], "test": [int((yte == 0).sum()), int(yte.sum())]}

    # ---- 3. baselines
    dummy = DummyClassifier(strategy="constant", constant=0).fit(Xtr, ytr)
    acc0 = accuracy_score(yte, dummy.predict(Xte))
    models = make_models()
    fitted, test_m, cv_rows = {}, {}, []
    for name, m in models.items():
        m.fit(Xtr, ytr)
        fitted[name] = m
        p = m.predict_proba(Xte)[:, 1]
        test_m[name] = metrics(yte, p)
        cv = cross_val_score(m, Xtr, ytr, cv=CV, scoring="roc_auc", n_jobs=1)
        tr_auc = roc_auc_score(ytr, m.predict_proba(Xtr)[:, 1])
        cv_rows.append([name, tr_auc, cv.mean(), cv.std(), tr_auc - cv.mean()])
    lrm = test_m["Logistic regression"]
    L += ["## 3. Baselines and the right metric", "",
          f"Always predicting 'no refund' gives test accuracy **{acc0:.4f}**. Accuracy is a poor measure here because "
          "about 89% of orders are not refunded, so a model that never flags anything looks 89% accurate while catching "
          "zero refunds. What matters is how many refunds we catch (recall), how many flags are wasted (precision), and "
          "how well probabilities rank risky orders (ROC AUC), so those are reported instead.", "",
          "### Logistic regression (StandardScaler fitted on the training part only, inside a Pipeline), threshold 0.5", "",
          cm_md(lrm["cm"]), "",
          rows_to_md(["precision", "recall", "F1", "ROC AUC"], [[lrm["precision"], lrm["recall"], lrm["f1"], lrm["roc_auc"]]]),
          ""]
    R["always_no_refund_accuracy"] = acc0

    # ---- 4. ensembles + CV
    L += ["## 4. Ensembles and 5-fold stratified cross-validation (untuned models)", "",
          "Test metrics at threshold 0.5; CV = 5-fold StratifiedKFold(shuffle=True, random_state=42) on the training part.", "",
          rows_to_md(["model", "test precision", "test recall", "test F1", "test ROC AUC", "CV ROC AUC mean", "CV ROC AUC std"],
                     [[n, test_m[n]["precision"], test_m[n]["recall"], test_m[n]["f1"], test_m[n]["roc_auc"], r[2], r[3]]
                      for n, r in zip(models, cv_rows)]), "",
          "Confusion matrices (test, threshold 0.5):", ""]
    for n in models:
        L += [f"**{n}**", "", cm_md(test_m[n]["cm"]), ""]
    L += ["Overfitting check (training-set ROC AUC versus cross-validated ROC AUC):", "",
          rows_to_md(["model", "train ROC AUC", "CV ROC AUC", "gap"], [[r[0], r[1], r[2], r[4]] for r in cv_rows]), ""]
    for r in cv_rows:
        verdict = ("no meaningful overfitting" if r[4] < 0.03 else
                   "mild overfitting" if r[4] < 0.1 else "strong overfitting (it memorises the training rows)")
        L.append(f"- **{r[0]}**: gap {r[4]:.3f} -> {verdict}.")
    L.append(f"- Random forest out-of-bag score (accuracy on out-of-bag rows): {fitted['Random forest'].oob_score_:.4f}.")
    L.append("")
    R["untuned"] = {n: {k: v for k, v in test_m[n].items()} for n in models}
    R["cv_untuned"] = {r[0]: {"train_auc": r[1], "cv_mean": r[2], "cv_std": r[3]} for r in cv_rows}

    # ---- 5. tuning
    rf_grid = {"max_depth": [4, 8, None], "min_samples_leaf": [1, 5, 20], "max_features": ["sqrt", 0.5]}
    gs = GridSearchCV(RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1), rf_grid,
                      scoring=TUNE_SCORING, cv=CV, n_jobs=1).fit(Xtr, ytr)
    xgb_dist = {"n_estimators": randint(100, 500), "max_depth": randint(2, 7), "learning_rate": uniform(0.01, 0.2),
                "subsample": uniform(0.6, 0.4), "colsample_bytree": uniform(0.5, 0.5), "min_child_weight": randint(1, 10)}
    N_ITER = 25
    rs = RandomizedSearchCV(XGBClassifier(random_state=SEED, n_jobs=2, eval_metric="logloss"), xgb_dist, n_iter=N_ITER,
                            scoring=TUNE_SCORING, cv=CV, random_state=SEED, n_jobs=1).fit(Xtr, ytr)
    n_grid = int(np.prod([len(v) for v in rf_grid.values()]))
    tuned = {"Tuned random forest (GridSearchCV)": gs, "Tuned XGBoost (RandomizedSearchCV)": rs}
    tuned_m = {n: metrics(yte, s.best_estimator_.predict_proba(Xte)[:, 1]) for n, s in tuned.items()}
    champ_name = max(tuned, key=lambda n: tuned[n].best_score_)
    champ = tuned[champ_name].best_estimator_
    bp = lambda d: ", ".join(f"{k}={round(v, 4) if isinstance(v, float) else v}" for k, v in d.items())
    L += ["## 5. Hyperparameter tuning", "",
          f"Scoring metric for both searches: **{TUNE_SCORING}** (area under the precision-recall curve). With only "
          "about 11% positives, it focuses on how well the model ranks the rare refund orders at the top, and unlike "
          "accuracy or F1 it does not depend on one threshold (the threshold is chosen separately in task 6). Both use "
          "the same 5-fold stratified CV on the training part.", "",
          f"- Random forest grid: {rf_grid} -> **{n_grid} combinations** x 5 folds = {n_grid * 5} fits.",
          f"- XGBoost randomized search: n_iter = **{N_ITER} combinations** x 5 folds = {N_ITER * 5} fits, sampled from "
          "n_estimators 100-499, max_depth 2-6, learning_rate 0.01-0.21, subsample 0.6-1.0, colsample_bytree 0.5-1.0, "
          "min_child_weight 1-9.", "",
          rows_to_md(["model", "best_params_", f"CV {TUNE_SCORING}", "test precision", "test recall", "test F1", "test ROC AUC"],
                     [[n, bp(s.best_params_), s.best_score_, tuned_m[n]["precision"], tuned_m[n]["recall"],
                       tuned_m[n]["f1"], tuned_m[n]["roc_auc"]] for n, s in tuned.items()]), "",
          f"**Champion: {champ_name}**, chosen because it has the higher cross-validated {TUNE_SCORING} "
          f"({tuned[champ_name].best_score_:.4f}); test metrics were not used for the choice. Test metrics above use threshold 0.5.", ""]
    R["tuning"] = {n: {"best_params": s.best_params_, "cv": s.best_score_, "test": tuned_m[n]} for n, s in tuned.items()}
    R["champion"] = champ_name

    # ---- 6. threshold
    pc = champ.predict_proba(Xte)[:, 1]
    trows, costs = [], {}
    for t in THRESHOLDS:
        pred = (pc >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
        cost = fp * FP_COST + fn * FN_COST
        costs[t] = cost
        trows.append([t, tn, fp, fn, tp, precision_score(yte, pred, zero_division=0), recall_score(yte, pred),
                      f1_score(yte, pred), f"{fp}x15 + {fn}x120 = {cost}"])
    best_t = min(costs, key=lambda t: (costs[t], t))
    L += ["## 6. Decision threshold with a cost", "",
          f"Champion probabilities on the test set; cost = FP x INR {FP_COST} + FN x INR {FN_COST}.", "",
          rows_to_md(["threshold", "TN", "FP", "FN", "TP", "precision", "recall", "F1", "total cost (INR)"], trows), "",
          f"**Cheapest threshold: {best_t}** (INR {costs[best_t]}). It is stored as `RISK_THRESHOLD = {best_t}` in "
          "`src/predict.py`. A missed refund costs eight times a proactive check, so a low threshold that catches more "
          "refunds pays off. Limitation: this threshold was chosen on the test set (as the brief asks), so the test cost at "
          "this threshold is optimistic and should be re-checked on fresh data.", ""]
    R["threshold_costs"] = {str(k): int(v) for k, v in costs.items()}
    R["risk_threshold"] = best_t
    p = "src/predict.py"
    s = open(p).read()
    s = re.sub(r"^RISK_THRESHOLD = .*$", f"RISK_THRESHOLD = {best_t}", s, flags=re.M)
    open(p, "w").write(s)

    # ---- 7. regularization + importance
    C = 0.1
    l2 = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(penalty="l2", C=C, solver="liblinear", random_state=SEED))]).fit(Xtr, ytr)
    l1 = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(penalty="l1", C=C, solver="liblinear", random_state=SEED))]).fit(Xtr, ytr)
    c2, c1 = l2[-1].coef_[0], l1[-1].coef_[0]
    removed = [f for f, c in zip(Xtr.columns, c1) if c == 0]
    rf = fitted["Random forest"]
    imp = pd.Series(rf.feature_importances_, index=Xtr.columns).sort_values(ascending=False).head(10)
    perm = permutation_importance(rf, Xte, yte, scoring="roc_auc", n_repeats=10, random_state=SEED, n_jobs=1)
    perm_s = pd.Series(perm.importances_mean, index=Xte.columns)
    perm_sd = pd.Series(perm.importances_std, index=Xte.columns)
    noise = [f for f in imp.index if perm_s[f] <= 0.002]
    weak = [f for f in imp.index if f not in noise]
    L += ["## 7. Regularization and interpretation", "",
          f"Logistic regression with C = {C} for both penalties, solver **liblinear** for both (it supports L1 and L2; "
          "the default lbfgs does not support L1), features standardised on the training part.", "",
          rows_to_md(["penalty", "coefficients", "exactly zero", "test ROC AUC"],
                     [["L2", len(c2), int((c2 == 0).sum()), roc_auc_score(yte, l2.predict_proba(Xte)[:, 1])],
                      ["L1", len(c1), int((c1 == 0).sum()), roc_auc_score(yte, l1.predict_proba(Xte)[:, 1])]]), "",
          f"Features L1 removes (coefficient exactly 0): {', '.join('`' + f + '`' for f in removed) or 'none'}.", "",
          f"Random forest (untuned, 300 trees) **out-of-bag score: {rf.oob_score_:.4f}**.", "",
          "Top 10 features by impurity importance, with permutation importance on the test set (scoring='roc_auc', "
          "10 repeats; reporting only, nothing is chosen from it):", "",
          rows_to_md(["rank", "feature", "impurity importance", "permutation importance (mean drop in ROC AUC)", "std"],
                     [[i + 1, f, imp[f], perm_s[f], perm_sd[f]] for i, f in enumerate(imp.index)]), "",
          "The top features make business sense: lateness (delay_min, delay_ratio, actual_delivery_min) and restaurant "
          "rating are exactly what makes a customer ask for money back, and they match how the data was generated. "
          f"Other top-10 columns ({', '.join(f for f in imp.index if f in noise)}) rank high on impurity mainly because they "
          "are continuous with many possible split points, not because they predict refunds.",
          "",
          f"Features in the top 10 with **no real signal** (shuffling them on the test set lowers ROC AUC by 0.002 or less, "
          f"often it even rises): {', '.join('`' + f + '`' for f in noise) or 'none'}. Features with signal: "
          f"{', '.join('`' + f + '`' for f in weak)}. delay_min and delay_ratio carry almost the same information, so "
          "shuffling one of them alone understates its importance (the forest falls back on the other).", ""]
    R["l1_removed"] = removed
    R["oob"] = rf.oob_score_

    # ---- 8. fairness
    from src.predict import RISK_THRESHOLD as _  # noqa: F401 (file just updated)
    pred = (pc >= best_t).astype(int)
    frows, g = [], {}
    for tier in ["Metro", "Tier-2"]:
        msk = (test["city_tier_" + tier] == 1).to_numpy()
        yt, pt = yte[msk], pred[msk]
        g[tier] = {"n": int(msk.sum()), "pos": int(yt.sum()), "flag_rate": pt.mean(),
                   "recall": recall_score(yt, pt), "precision": precision_score(yt, pt, zero_division=0)}
        frows.append([tier, g[tier]["n"], g[tier]["pos"], g[tier]["flag_rate"], g[tier]["recall"], g[tier]["precision"]])
    gaps = {k: abs(g["Metro"][k] - g["Tier-2"][k]) for k in ["flag_rate", "recall", "precision"]}
    frows.append(["absolute gap", "", "", gaps["flag_rate"], gaps["recall"], gaps["precision"]])
    ok = lambda v: "acceptable" if v <= 0.10 else "not acceptable"
    L += ["## 8. Fairness check (city_tier, champion at RISK_THRESHOLD)", "",
          rows_to_md(["group", "test orders", "positives", "share predicted risky (demographic parity)", "recall", "precision"], frows), "",
          f"- Demographic parity gap {gaps['flag_rate']:.3f}: {ok(gaps['flag_rate'])} by a 0.10 rule of thumb. "
          "A higher flag rate for Tier-2 is partly expected because Tier-2 orders really are delayed more and refunded more "
          "often (Part A), so equal flag rates are not the goal on their own.",
          f"- Recall gap {gaps['recall']:.3f}: {ok(gaps['recall'])}. Precision gap {gaps['precision']:.3f}: {ok(gaps['precision'])}.",
          "- Mitigation for any gap above 0.10 (here the precision gap): set a separate threshold per city tier, raising the "
          "Tier-2 threshold until its precision matches Metro while keeping recall close (group-specific post-processing), "
          "and confirm it on a larger, fresh sample before going live.",
          f"- These gaps are indicative only: Tier-2 has {g['Tier-2']['n']} test orders and only {g['Tier-2']['pos']} positives, "
          "so one more or one fewer caught refund moves Tier-2 recall by several points.", ""]
    R["fairness"] = {"groups": g, "gaps": gaps}

    # ---- 9. versioning
    v1_name = max(R["cv_untuned"], key=lambda n: R["cv_untuned"][n]["cv_mean"])
    v1 = fitted[v1_name]
    for m in [v1, champ]:
        m.feature_names_ = list(Xtr.columns)
    joblib.dump({"model": v1, "features": list(Xtr.columns), "name": v1_name}, os.path.join("models", "model_v1.pkl"))
    joblib.dump({"model": champ, "features": list(Xtr.columns), "name": champ_name}, os.path.join("models", "model_v2.pkl"))
    today = dt.date.today().isoformat()

    def hp(m):
        est = m[-1] if isinstance(m, Pipeline) else m
        keys = {"LogisticRegression": ["C", "solver", "max_iter"],
                "RandomForestClassifier": ["n_estimators", "max_depth", "min_samples_leaf", "max_features"],
                "XGBClassifier": ["n_estimators", "max_depth", "learning_rate", "subsample", "colsample_bytree", "min_child_weight"]}
        ps = est.get_params()
        return ", ".join(f"{k}={round(ps[k], 4) if isinstance(ps[k], float) else ps[k]}" for k in keys[type(est).__name__])

    m1, m2 = test_m[v1_name], tuned_m[champ_name]
    reg = ["# Model registry", "",
           "Test metrics on the 20% stratified hold-out (800 orders). ROC AUC is threshold-free; F1 is shown at 0.5 and, "
           "for v2, also at RISK_THRESHOLD.", "",
           rows_to_md(["version", "file", "training data", "model type", "key hyperparameters", "test ROC AUC", "test F1 @0.5", "date"],
                      [["v1", "models/model_v1.pkl", "data/processed/orders_model.csv (80% train split, random_state=42)",
                        f"{v1_name} (best untuned baseline by CV ROC AUC)", hp(v1), m1["roc_auc"], m1["f1"], today],
                       ["v2", "models/model_v2.pkl", "data/processed/orders_model.csv (80% train split, random_state=42)",
                        f"{champ_name} (champion)", hp(champ), m2["roc_auc"], m2["f1"], today]]), "",
           f"v2 at RISK_THRESHOLD = {best_t}: F1 = {f1_score(yte, pred):.4f}, recall = {recall_score(yte, pred):.4f}, "
           f"precision = {precision_score(yte, pred):.4f}.", ""]
    open(os.path.join("models", "model_registry.md"), "w").write("\n".join(reg))
    L += ["## 9. Versioning", "",
          f"- `models/model_v1.pkl`: {v1_name}, the best untuned baseline by CV ROC AUC.",
          f"- `models/model_v2.pkl`: {champ_name}, the champion.",
          "- Both files hold a dict with the fitted estimator and the exact feature column list; "
          "`src/predict.load_model('v1'|'v2')` loads them. See `models/model_registry.md`.", ""]
    R["v1"], R["v2"] = {"name": v1_name, **m1}, {"name": champ_name, **m2,
                                                  "f1_at_thr": f1_score(yte, pred), "recall_at_thr": recall_score(yte, pred),
                                                  "precision_at_thr": precision_score(yte, pred)}
    open(os.path.join("docs", "modelling_report.md"), "w").write("\n".join(L) + "\n")
    json.dump(R, open(RESULTS_FILE, "w"), indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("\n".join(L))


if __name__ == "__main__":
    main()
