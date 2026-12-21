# Model registry

Test metrics on the 20% stratified hold-out (800 orders). ROC AUC is threshold-free; F1 is shown at 0.5 and, for v2, also at RISK_THRESHOLD.

| version | file | training data | model type | key hyperparameters | test ROC AUC | test F1 @0.5 | date |
|---|---|---|---|---|---|---|---|
| v1 | models/model_v1.pkl | data/processed/orders_model.csv (80% train split, random_state=42) | Logistic regression (best untuned baseline by CV ROC AUC) | C=1.0, solver=lbfgs, max_iter=2000 | 0.7934 | 0.3429 | 2026-12-21 |
| v2 | models/model_v2.pkl | data/processed/orders_model.csv (80% train split, random_state=42) | Tuned random forest (GridSearchCV) (champion) | n_estimators=300, max_depth=8, min_samples_leaf=20, max_features=0.5 | 0.7747 | 0.3168 | 2026-12-21 |

v2 at RISK_THRESHOLD = 0.2: F1 = 0.4041, recall = 0.4588, precision = 0.3611.
