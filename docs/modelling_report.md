# Modelling report (Part B)

All numbers below are printed by `python -m src.segments` and `python -m src.train` (random_state=42 everywhere).

## 1. Customer segments

Customer table: **1048** customers (one row per customer_id) with orders_last_90d, avg_order_value_inr and customer_tenure_days, standardised with StandardScaler.

| K | inertia | silhouette |
|---|---|---|
| 2 | 1473.6338 | 0.5337 |
| 3 | 465.9061 | 0.7000 |
| 4 | 362.4480 | 0.5825 |
| 5 | 305.2331 | 0.5777 |
| 6 | 260.3505 | 0.4919 |

**Chosen K = 3.** K=3 has the highest silhouette (0.700), clearly above every other K, and it is also the elbow of the inertia curve: inertia drops by 1008 from K=2 to K=3 but only by 103 from K=3 to K=4. Both measures agree, and three groups are easy for care managers to act on.

Segment profile (means are per customer; refund rate is over the orders of that segment):

| segment | name | customers | mean_orders_last_90d | mean_avg_order_value_inr | mean_customer_tenure_days | order_refund_rate_pct | orders |
|---|---|---|---|---|---|---|---|
| 0 | New Occasionals | 366 | 2.22 | 325.95 | 60.99 | 11.41 | 675 |
| 1 | Loyal Regulars | 412 | 14.00 | 278.58 | 704.57 | 9.90 | 2605 |
| 2 | Premium Planners | 270 | 5.12 | 740.00 | 510.99 | 12.78 | 720 |

- **Loyal Regulars**: about 14 orders in 90 days, small baskets, about two years of tenure; lowest refund rate.
- **Premium Planners**: few but large orders (about 740 INR), long tenure; highest refund rate.
- **New Occasionals**: about 2 orders in 90 days, around two months of tenure.

Saved: `data/processed/orders_model.csv`, `data/processed/customer_segments.csv`, `models/segmenter.pkl`.

## 2. Train/test split

80/20 split stratified on refund_requested (random_state=42); `segment` and `distance_band` are one-hot encoded, giving 41 model features.

| part | rows | refund=0 | refund=1 | refund rate % |
|---|---|---|---|---|
| train | 3200 | 2858 | 342 | 10.688 |
| test | 800 | 715 | 85 | 10.625 |

## 3. Baselines and the right metric

Always predicting 'no refund' gives test accuracy **0.8938**. Accuracy is a poor measure here because about 89% of orders are not refunded, so a model that never flags anything looks 89% accurate while catching zero refunds. What matters is how many refunds we catch (recall), how many flags are wasted (precision), and how well probabilities rank risky orders (ROC AUC), so those are reported instead.

### Logistic regression (StandardScaler fitted on the training part only, inside a Pipeline), threshold 0.5

|  | pred 0 (no refund) | pred 1 (refund) |
|---|---|---|
| true 0 | 713 | 2 |
| true 1 | 67 | 18 |

| precision | recall | F1 | ROC AUC |
|---|---|---|---|
| 0.9000 | 0.2118 | 0.3429 | 0.7934 |

## 4. Ensembles and 5-fold stratified cross-validation (untuned models)

Test metrics at threshold 0.5; CV = 5-fold StratifiedKFold(shuffle=True, random_state=42) on the training part.

| model | test precision | test recall | test F1 | test ROC AUC | CV ROC AUC mean | CV ROC AUC std |
|---|---|---|---|---|---|---|
| Logistic regression | 0.9000 | 0.2118 | 0.3429 | 0.7934 | 0.7675 | 0.0291 |
| Random forest | 0.9375 | 0.1765 | 0.2970 | 0.7306 | 0.7361 | 0.0152 |
| XGBoost | 0.7200 | 0.2118 | 0.3273 | 0.6999 | 0.7034 | 0.0100 |

Confusion matrices (test, threshold 0.5):

**Logistic regression**

|  | pred 0 (no refund) | pred 1 (refund) |
|---|---|---|
| true 0 | 713 | 2 |
| true 1 | 67 | 18 |

**Random forest**

|  | pred 0 (no refund) | pred 1 (refund) |
|---|---|---|
| true 0 | 714 | 1 |
| true 1 | 70 | 15 |

**XGBoost**

|  | pred 0 (no refund) | pred 1 (refund) |
|---|---|---|
| true 0 | 708 | 7 |
| true 1 | 67 | 18 |

Overfitting check (training-set ROC AUC versus cross-validated ROC AUC):

| model | train ROC AUC | CV ROC AUC | gap |
|---|---|---|---|
| Logistic regression | 0.7931 | 0.7675 | 0.0257 |
| Random forest | 1.0000 | 0.7361 | 0.2639 |
| XGBoost | 1.0000 | 0.7034 | 0.2966 |

- **Logistic regression**: gap 0.026 -> no meaningful overfitting.
- **Random forest**: gap 0.264 -> strong overfitting (it memorises the training rows).
- **XGBoost**: gap 0.297 -> strong overfitting (it memorises the training rows).
- Random forest out-of-bag score (accuracy on out-of-bag rows): 0.9044.

## 5. Hyperparameter tuning

Scoring metric for both searches: **average_precision** (area under the precision-recall curve). With only about 11% positives, it focuses on how well the model ranks the rare refund orders at the top, and unlike accuracy or F1 it does not depend on one threshold (the threshold is chosen separately in task 6). Both use the same 5-fold stratified CV on the training part.

- Random forest grid: {'max_depth': [4, 8, None], 'min_samples_leaf': [1, 5, 20], 'max_features': ['sqrt', 0.5]} -> **18 combinations** x 5 folds = 90 fits.
- XGBoost randomized search: n_iter = **25 combinations** x 5 folds = 125 fits, sampled from n_estimators 100-499, max_depth 2-6, learning_rate 0.01-0.21, subsample 0.6-1.0, colsample_bytree 0.5-1.0, min_child_weight 1-9.

| model | best_params_ | CV average_precision | test precision | test recall | test F1 | test ROC AUC |
|---|---|---|---|---|---|---|
| Tuned random forest (GridSearchCV) | max_depth=8, max_features=0.5, min_samples_leaf=20 | 0.4073 | 1.0000 | 0.1882 | 0.3168 | 0.7747 |
| Tuned XGBoost (RandomizedSearchCV) | colsample_bytree=0.7962, learning_rate=0.0193, max_depth=4, min_child_weight=7, n_estimators=120, subsample=0.7802 | 0.4071 | 1.0000 | 0.2118 | 0.3495 | 0.7849 |

**Champion: Tuned random forest (GridSearchCV)**, chosen because it has the higher cross-validated average_precision (0.4073); test metrics were not used for the choice. Test metrics above use threshold 0.5.

## 6. Decision threshold with a cost

Champion probabilities on the test set; cost = FP x INR 15 + FN x INR 120.

| threshold | TN | FP | FN | TP | precision | recall | F1 | total cost (INR) |
|---|---|---|---|---|---|---|---|---|
| 0.2000 | 646 | 69 | 46 | 39 | 0.3611 | 0.4588 | 0.4041 | 69x15 + 46x120 = 6555 |
| 0.3000 | 691 | 24 | 56 | 29 | 0.5472 | 0.3412 | 0.4203 | 24x15 + 56x120 = 7080 |
| 0.4000 | 713 | 2 | 67 | 18 | 0.9000 | 0.2118 | 0.3429 | 2x15 + 67x120 = 8070 |
| 0.5000 | 715 | 0 | 69 | 16 | 1.0000 | 0.1882 | 0.3168 | 0x15 + 69x120 = 8280 |

**Cheapest threshold: 0.2** (INR 6555). It is stored as `RISK_THRESHOLD = 0.2` in `src/predict.py`. A missed refund costs eight times a proactive check, so a low threshold that catches more refunds pays off. Limitation: this threshold was chosen on the test set (as the brief asks), so the test cost at this threshold is optimistic and should be re-checked on fresh data.

## 7. Regularization and interpretation

Logistic regression with C = 0.1 for both penalties, solver **liblinear** for both (it supports L1 and L2; the default lbfgs does not support L1), features standardised on the training part.

| penalty | coefficients | exactly zero | test ROC AUC |
|---|---|---|---|
| L2 | 41 | 0 | 0.7945 |
| L1 | 41 | 26 | 0.7991 |

Features L1 removes (coefficient exactly 0): `order_value_inr`, `delivery_distance_km`, `promised_eta_min`, `actual_delivery_min`, `customer_age`, `customer_tenure_days`, `is_high_value_order`, `order_month`, `order_dayofweek`, `is_weekend`, `delay_ratio`, `value_per_item`, `membership_level_code`, `city_tier_Metro`, `city_tier_Tier-2`, `cuisine_category_North Indian`, `cuisine_category_South Indian`, `payment_mode_Card`, `payment_mode_Cash on Delivery`, `payment_mode_Wallet`, `weather_Clear`, `weather_Rain`, `distance_band_2-4km`, `distance_band_4-6km`, `segment_0`, `segment_1`.

Random forest (untuned, 300 trees) **out-of-bag score: 0.9044**.

Top 10 features by impurity importance, with permutation importance on the test set (scoring='roc_auc', 10 repeats; reporting only, nothing is chosen from it):

| rank | feature | impurity importance | permutation importance (mean drop in ROC AUC) | std |
|---|---|---|---|---|
| 1 | delay_min | 0.1047 | 0.0270 | 0.0173 |
| 2 | delay_ratio | 0.1045 | 0.0279 | 0.0176 |
| 3 | actual_delivery_min | 0.0888 | 0.0051 | 0.0088 |
| 4 | value_per_item | 0.0553 | -0.0036 | 0.0093 |
| 5 | avg_order_value_inr | 0.0537 | -0.0027 | 0.0075 |
| 6 | restaurant_rating | 0.0521 | 0.0102 | 0.0081 |
| 7 | order_value_inr | 0.0520 | -0.0069 | 0.0073 |
| 8 | customer_tenure_days | 0.0509 | -0.0018 | 0.0050 |
| 9 | delivery_distance_km | 0.0488 | -0.0043 | 0.0079 |
| 10 | promised_eta_min | 0.0435 | -0.0063 | 0.0078 |

The top features make business sense: lateness (delay_min, delay_ratio, actual_delivery_min) and restaurant rating are exactly what makes a customer ask for money back, and they match how the data was generated. Other top-10 columns (value_per_item, avg_order_value_inr, order_value_inr, customer_tenure_days, delivery_distance_km, promised_eta_min) rank high on impurity mainly because they are continuous with many possible split points, not because they predict refunds.

Features in the top 10 with **no real signal** (shuffling them on the test set lowers ROC AUC by 0.002 or less, often it even rises): `value_per_item`, `avg_order_value_inr`, `order_value_inr`, `customer_tenure_days`, `delivery_distance_km`, `promised_eta_min`. Features with signal: `delay_min`, `delay_ratio`, `actual_delivery_min`, `restaurant_rating`. delay_min and delay_ratio carry almost the same information, so shuffling one of them alone understates its importance (the forest falls back on the other).

## 8. Fairness check (city_tier, champion at RISK_THRESHOLD)

| group | test orders | positives | share predicted risky (demographic parity) | recall | precision |
|---|---|---|---|---|---|
| Metro | 634 | 67 | 0.1199 | 0.4478 | 0.3947 |
| Tier-2 | 166 | 18 | 0.1928 | 0.5000 | 0.2812 |
| absolute gap |  |  | 0.0729 | 0.0522 | 0.1135 |

- Demographic parity gap 0.073: acceptable by a 0.10 rule of thumb. A higher flag rate for Tier-2 is partly expected because Tier-2 orders really are delayed more and refunded more often (Part A), so equal flag rates are not the goal on their own.
- Recall gap 0.052: acceptable. Precision gap 0.113: not acceptable.
- Mitigation for any gap above 0.10 (here the precision gap): set a separate threshold per city tier, raising the Tier-2 threshold until its precision matches Metro while keeping recall close (group-specific post-processing), and confirm it on a larger, fresh sample before going live.
- These gaps are indicative only: Tier-2 has 166 test orders and only 18 positives, so one more or one fewer caught refund moves Tier-2 recall by several points.

## 9. Versioning

- `models/model_v1.pkl`: Logistic regression, the best untuned baseline by CV ROC AUC.
- `models/model_v2.pkl`: Tuned random forest (GridSearchCV), the champion.
- Both files hold a dict with the fitted estimator and the exact feature column list; `src/predict.load_model('v1'|'v2')` loads them. See `models/model_registry.md`.

