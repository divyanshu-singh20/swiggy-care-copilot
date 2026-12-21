# EDA findings (Part A)

All numbers are computed by `python -m src.data` on the 4000 unique orders (raw file with the 80 exact duplicates removed, before missing values are filled; missing ratings are ignored in the rating statistics).

## (a) Five-number summaries

| column | min | Q1 | median | Q3 | max |
|---|---|---|---|---|---|
| order_value_inr | 95 | 245.00 | 311.00 | 429.00 | 8874 |
| delivery_distance_km | 0.40 | 2.40 | 3.70 | 5.40 | 14.00 |
| actual_delivery_min | 13 | 39.00 | 49.00 | 59.00 | 290 |
| restaurant_rating | 2.50 | 3.70 | 4.10 | 4.40 | 5.00 |

Sample skewness (pandas `skew()`):

| column | skewness |
|---|---|
| order_value_inr | 12.594 |
| delivery_distance_km | 1.065 |
| actual_delivery_min | 2.599 |
| restaurant_rating | -0.137 |

**Most skewed: `order_value_inr`** (skewness 12.59). Its maximum is many times its Q3 because the injected 4,500-9,000 INR orders and the high-AOV customer group form a long right tail, while the median sits close to the low-AOV bulk.

## (b) Outliers by the 1.5 x IQR rule (lower fence Q1 - 1.5*IQR, upper fence Q3 + 1.5*IQR)

| column | lower fence | upper fence | below lower | above upper | total outliers |
|---|---|---|---|---|---|
| order_value_inr | -31.00 | 705.00 | 0 | 410 | 410 |
| delivery_distance_km | -2.10 | 9.90 | 0 | 105 | 105 |
| actual_delivery_min | 9.00 | 89.00 | 0 | 105 | 105 |
| restaurant_rating | 2.65 | 5.45 | 12 | 0 | 12 |

## (c) Correlation of each numeric column with refund_requested (sorted by absolute value)

| column | Pearson r |
|---|---|
| actual_delivery_min | 0.3323 |
| restaurant_rating | -0.1226 |
| order_hour | 0.0784 |
| items_count | 0.0503 |
| avg_order_value_inr | 0.0366 |
| orders_last_90d | -0.0364 |
| customer_tenure_days | -0.0175 |
| delivery_distance_km | 0.0161 |
| promised_eta_min | 0.0143 |
| customer_age | -0.0074 |
| order_value_inr | 0.0032 |

The strongest linear signal is `actual_delivery_min` (r = 0.332): later deliveries end in refunds more often. `restaurant_rating` follows (r = -0.123). Most customer-profile columns are near zero.

## (d) Refund rate by group

### By city_tier

| city_tier | orders | refunds | refund_rate_pct |
|---|---|---|---|
| Metro | 3183 | 320 | 10.05 |
| Tier-2 | 817 | 107 | 13.10 |

### By payment_mode

| payment_mode | orders | refunds | refund_rate_pct |
|---|---|---|---|
| Card | 743 | 80 | 10.77 |
| Cash on Delivery | 694 | 84 | 12.10 |
| UPI | 2157 | 217 | 10.06 |
| Wallet | 406 | 46 | 11.33 |

### By weather

| weather | orders | refunds | refund_rate_pct |
|---|---|---|---|
| Clear | 3230 | 314 | 9.72 |
| Rain | 770 | 113 | 14.68 |

Tier-2 orders refund at 13.10% versus 10.05% for Metro, and rainy orders at 14.68% versus 9.72% for clear weather. Both groups get longer delays in this data (mean delay Tier-2 19.8 vs Metro 13.0 min; Rain 21.0 vs Clear 12.8 min), which is the likely mechanism behind the gap. Among payment modes, `Cash on Delivery` has the highest rate (12.10%) and `UPI` the lowest (10.06%); the spread is small compared with the delay effect.
