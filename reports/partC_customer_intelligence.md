# Part C — Customer Intelligence

## 1. Customer segmentation

The four behavioural columns (monthly_orders, avg_order_value_inr,
promo_share, late_night_share) for 1800
customers are standardised (zero mean, unit variance) so no column
dominates distance by its units, then clustered with K-Means
(10 inits, seed 42) for K = 2..7. The Dunn index is computed from its
definition — smallest between-cluster point distance divided by the
largest within-cluster diameter — on the scaled features.

| K | WCSS | Dunn index | Cluster sizes |
|---|---|---|---|
| 2 | 3587.0 | 0.1740 | 958, 842 |
| 3 | 900.6 | 0.3342 | 338, 842, 620 |
| 4 | 811.8 | 0.0108 | 620, 427, 338, 415 |
| 5 | 741.8 | 0.0138 | 433, 296, 338, 409, 324 |
| 6 | 702.1 | 0.0282 | 292, 235, 338, 328, 322, 285 |
| 7 | 667.2 | 0.0282 | 285, 171, 338, 241, 217, 340, 208 |

K is chosen using both criteria. The WCSS elbow is at
K = 3: WCSS falls 74.9%
from K = 2 to K = 3 and only
single-digit percentages after that. The Dunn index also peaks at
K = 3 (0.3342,
against at most
0.1740 for any
other K), so the segments are simultaneously the elbow choice and the
most compact-and-separated choice. The script asserts the two criteria
agree.

Segment profiles on unscaled means, with a business name and one
action each:

| Segment | Customers | Monthly orders | Avg value (INR) | Promo share | Late-night share | Action |
|---|---|---|---|---|---|---|
| 0 — Late-night premium diners | 338 | 5.08 | 647 | 0.150 | 0.402 | Protect the late-night experience (rider availability and restaurant choice after 10 pm) and sell premium bundles; this segment pays full price, so do not discount it. |
| 1 — Occasional budget orderers | 842 | 3.06 | 281 | 0.101 | 0.054 | Low-cost reactivation only (push/email nudges, first-order-of-the-month offers); do not spend rider incentives or deep discounts here until frequency rises. |
| 2 — Frequent promo-driven regulars | 620 | 9.01 | 421 | 0.451 | 0.097 | Keep a targeted promo calendar for this segment and test shallower discounts plus loyalty points, so frequency survives with less margin given away. |

## 2. PCA view of the segments

PCA on the same scaled features: explained variance ratios
0.5341, 0.4046, 0.0337, 0.0276, cumulative
0.5341, 0.9387, 0.9724, 1.0000. Reaching 95% of
variance needs 3 components; the first two alone keep
93.9%. Segment centroids projected into PC1-PC2:

| Segment | PC1 | PC2 |
|---|---|---|
| 0 — Late-night premium diners | 1.434 | 2.230 |
| 1 — Occasional budget orderers | -1.511 | 0.040 |
| 2 — Frequent promo-driven regulars | 1.270 | -1.270 |

The centroids sit far apart in the plane, consistent with the Dunn
result. Limitation: PCA is a linear, variance-maximising projection —
its axes are statistical directions, not business levers, the 2D view
discards the remaining 6.1% of variance and
distorts true distances, and the components themselves depend on the
standardisation choice. It is a visualisation and sanity check, not
evidence about what causes customers to behave differently.

## 3. Anomaly detection

Cleaned orders, train + test together (11960 rows),
numerics median-imputed. Ground truth is the 120 injected
anomalies in `data/anomaly_truth.csv` (baskets of 25-39 items,
INR 14,000-40,000). Order value has mean INR 1019,
standard deviation INR 2721 and maximum INR
39937, so the |z| > 3 rule flags values above about
INR 9184. The IQR fences are INR -584
to INR 2052 (Q1 405, Q3 1064).
The isolation forest uses items, order value, distance, prep time and
rider load at contamination 0.01, seed 42.

| Detector | Flagged | True positives | Precision | Recall | F1 |
|---|---|---|---|---|---|
| z-score \|z\| > 3 (order value) | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR rule (order value) | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| Isolation forest (contamination 0.01) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

Isolation-forest sensitivity — contamination is effectively a flag
budget: at 0.005 it may only flag about 60 orders, so recall is capped
near 0.5 however good the ranking; at 0.02 it must flag about 240, so
precision is capped near 0.5. The 0.01 setting matches the true
anomaly rate (120 of 11960) and lands near-perfect.

| Contamination | Flagged | True positives | Precision | Recall | F1 |
|---|---|---|---|---|---|
| 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 0.01 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| 0.02 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

Deployment note: Deploy the isolation forest, not the z-score rule. A z-score detector fails when anomalies inflate the mean and standard deviation it is judged against (masking), when the underlying distribution is heavy-tailed rather than normal, and when abnormality lives in feature combinations rather than one column. Those conditions are present here: order value is strongly right-skewed (Part A skew 10.58) and its standard deviation is inflated by the injected extremes. The z-score rule still caught everything only because the injected values sit far beyond mean + 3 sigma; subtler production fraud would slip under the raised threshold. Monitor flagged rate and precision weekly and retune contamination deliberately.

## 4. Restaurant recommender

`data/interactions.csv` holds 19694 ratings from
2996 users over 80 restaurants; sparsity is
0.9178, so about 92% of the
user-restaurant matrix is empty. A 20% rating holdout (seed 42) gives
15755 train and 3939 test ratings. Method: user
mean-centring on the training ratings, item-item cosine similarity on
the centred columns (missing entries count as 0 after centring),
neighbours restricted to positive similarity, top 10, ties broken by
smaller restaurant ID; prediction is the user mean plus the
similarity-weighted average of the user's centred ratings on the
neighbours, falling back to the user mean, then the global mean, when
no neighbour or no user history exists.

| Model | Test RMSE |
|---|---|
| Global mean (2.938) | 1.1751 |
| Item-based collaborative filtering | 1.0055 |

Refit on all ratings, top-5 recommendations (already-rated excluded,
predicted rating in brackets):

| User | Top 5 (restaurant_id, predicted rating) |
|---|---|
| 1 | 71 (2.469), 58 (2.344), 56 (2.289), 46 (2.282), 6 (2.279) |
| 2 | 42 (4.782), 68 (4.724), 10 (4.699), 8 (4.680), 59 (4.645) |
| 3 | 1 (4.000), 11 (4.000), 12 (4.000), 13 (4.000), 14 (4.000) |

User 3's list is the fallback made visible: every candidate predicts
at the same value, so the tie-break by smaller restaurant ID decides
the order — an honest sign that this user has too little usable
neighbour signal, not a personalised ranking.

## 5. Limitations

Segmentation uses only four behavioural columns and K-Means' spherical
clusters; city and tenure are ignored, and segment membership is a
snapshot, not a lifecycle state. Anomaly ground truth is injected and
extreme, so detector scores here are an upper bound on production
performance against subtler abuse; contamination must be set from an
expected flag budget, not tuned to the truth. The recommender is
memory-based collaborative filtering on ratings alone — no restaurant
content, no cold-start handling beyond fallbacks, and popularity bias
is unmeasured. All three analyses inherit the synthetic generator's
simplifications.
