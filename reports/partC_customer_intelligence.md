# Part C: Customer Intelligence

## 1. Customer segmentation

Four behavioral columns describe 1800 customers: `monthly_orders`,
`avg_order_value_inr`, `promo_share` and `late_night_share`. Each column was standardized to
zero mean and unit variance so that differences in units do not affect the distances. The
customers were then clustered with K-Means for values of K from 2 to 7, using 10
initializations and seed 42. The Dunn index was computed from its definition on the scaled
features. It is the smallest distance between points in different clusters divided by the
largest cluster diameter.

| K | WCSS | Dunn index | Cluster sizes |
|---|---|---|---|
| 2 | 3587.0 | 0.1740 | 958, 842 |
| 3 | 900.6 | 0.3342 | 338, 842, 620 |
| 4 | 811.8 | 0.0108 | 620, 427, 338, 415 |
| 5 | 741.8 | 0.0138 | 433, 296, 338, 409, 324 |
| 6 | 702.1 | 0.0282 | 292, 235, 338, 328, 322, 285 |
| 7 | 667.2 | 0.0282 | 285, 171, 338, 241, 217, 340, 208 |

Both criteria were used to choose K. The WCSS elbow occurs at K = 3, where WCSS falls by
74.9% between K = 2 and K = 3. Each further increase in K reduces it by less than 10%.
The Dunn index is also highest at K = 3, with a value of 0.3342 compared with at most
0.1740 for any other K. The selected segments are therefore both compact and well separated.
The script includes an assertion that the two criteria agree.

The following table shows the mean of each unscaled feature by segment, together with a
business name and one recommended action.

| Segment | Customers | Monthly orders | Avg value (INR) | Promo share | Late-night share | Action |
|---|---|---|---|---|---|---|
| 0, Late-night premium diners | 338 | 5.08 | 647 | 0.150 | 0.402 | Maintain reliable late-night service through rider availability and restaurant choice after 10 pm, and offer premium bundles. This segment uses few promotions, so discounts are not recommended. |
| 1, Occasional budget orderers | 842 | 3.06 | 281 | 0.101 | 0.054 | Use low-cost reactivation methods, such as push notifications, email reminders and an offer on the first order of the month. Avoid large discounts until order frequency increases. |
| 2, Frequent promo-driven regulars | 620 | 9.01 | 421 | 0.451 | 0.097 | Maintain targeted promotions for this segment, and test smaller discounts combined with loyalty points to protect both order frequency and margin. |

## 2. PCA view of the segments

PCA was applied to the same scaled features. The explained variance ratios are
0.5341, 0.4046, 0.0337, 0.0276, cumulative
0.5341, 0.9387, 0.9724, 1.0000. At least
3 components are required to retain 95% of the variance. The first two components retain
93.9%. The segment centroids have the following coordinates on these two components:

| Segment | PC1 | PC2 |
|---|---|---|
| 0, Late-night premium diners | 1.434 | 2.230 |
| 1, Occasional budget orderers | -1.511 | 0.040 |
| 2, Frequent promo-driven regulars | 1.270 | -1.270 |

The centroids are far apart in this two-dimensional view, which is consistent with the Dunn
index. PCA has several limitations. It is a linear projection that maximizes variance, so
its axes are statistical directions and do not correspond to business variables. The
two-dimensional view omits the remaining 6.1% of the variance and distorts some
distances. The components also depend on how the features were standardized. PCA is therefore
useful for visualizing the segments, but it does not explain why customers behave
differently.

## 3. Anomaly detection

This analysis uses all 11960 cleaned orders from the training and test sets. Missing
numeric values were replaced with the median. The ground truth consists of the 120 injected
anomalies in `data/anomaly_truth.csv`, which are baskets of 25 to 39 items worth INR 14,000
to INR 40,000. Order value has a mean of INR 1019,
a standard
deviation of INR 2721 and a maximum of INR 39937. The |z| > 3 rule therefore flags
values above approximately INR 9184. The IQR limits are INR -584 and INR
2052, based on Q1 = 405 and Q3 = 1064. The isolation forest uses the number of
items, order value, distance, preparation time and rider load, with a contamination of 0.01
and seed 42.

| Detector | Flagged | True positives | Precision | Recall | F1 |
|---|---|---|---|---|---|
| z-score \|z\| > 3 (order value) | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR rule (order value) | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| Isolation forest (contamination 0.01) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

The contamination parameter determines how many orders the isolation forest flags. At 0.005,
it flags about 60 orders, so recall cannot exceed approximately 0.5. At 0.02, it flags about
240 orders, so precision cannot exceed approximately 0.5. The value 0.01 matches the true
anomaly rate of 120 in 11,960 orders, which explains the high precision and recall.

| Contamination | Flagged | True positives | Precision | Recall | F1 |
|---|---|---|---|---|---|
| 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 0.01 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| 0.02 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

**Deployment recommendation.** Deploy the z-score rule. It has the highest F1 score in the table (1.0000 compared with 0.9750) and is the easiest detector to explain. A z-score rule can fail when the data is strongly skewed or when extreme values inflate the mean and standard deviation used to judge them (masking). Both conditions exist here. Order value has a skewness of 10.58, and the injected baskets inflate its standard deviation to INR 2,721. The rule succeeds only because those baskets are far above the limit of about INR 9,184. An abnormal basket of INR 6,000 would not be detected. The isolation forest could be tested on smaller abnormal baskets before any change.

## 4. Restaurant recommender

The file `data/interactions.csv` contains 19694 ratings from 2996 users for
80 restaurants. The sparsity is 0.9178, which means that about
92% of the user-restaurant matrix is empty. Holding out 20% of the ratings with
seed 42 gives 15755 training ratings and 3939 test ratings.

The method has three steps. First, each user's mean training rating is subtracted from that
user's ratings. Second, cosine similarity is computed between the centered restaurant
columns, with missing entries treated as 0. Third, the prediction combines the user's mean
with the similarity-weighted average of the user's centered ratings for the neighboring
restaurants. The neighbors are the 10 most similar restaurants with positive similarity that
the user has rated, and ties are broken by the smaller restaurant ID. If no neighbor exists,
the prediction is the user's mean. If the user has no history, it is the global mean.

| Model | Test RMSE |
|---|---|
| Global mean (2.938) | 1.1751 |
| Item-based collaborative filtering | 1.0055 |

The recommender was then refitted on all ratings. The table lists the five highest predicted
ratings for each user, excluding restaurants that the user has already rated:

| User | Top 5 (restaurant_id, predicted rating) |
|---|---|
| 1 | 71 (2.469), 58 (2.344), 56 (2.289), 46 (2.282), 6 (2.279) |
| 2 | 42 (4.782), 68 (4.724), 10 (4.699), 8 (4.680), 59 (4.645) |
| 3 | 1 (4.000), 11 (4.000), 12 (4.000), 13 (4.000), 14 (4.000) |

The list for user 3 needs an explanation. This user rated only three restaurants:
restaurant 2 with 2, restaurant 28 with 4, restaurant 39 with 2. The mean rating is therefore 2.667, and the centered
rating of restaurant 28 is 4 - 2.667 = +1.333. For each of the five restaurants in the list,
restaurant 28 is the only rated neighbor with a positive similarity. With a single neighbor, the
similarity appears in both the numerator and the denominator and cancels out. The prediction is
2.667 + 1.333 = 4.000. The predictions are therefore not the fallback value. The fallback, which is
the user's mean of 2.667, applies to the 33 of 77 candidates without a positive neighbor. In total,
21 candidates share the highest prediction of 4.000, and the tie-break rule selects those with
the smallest IDs. The five restaurants match the reference list in the assignment. However, the assignment
describes 4.0 as the user's mean, which does not agree with the ratings in the generated file.
The list depends on one rating and is not a reliable personalized ranking.

### Discussion

**Segmentation.** K-Means is suitable for this data because all four columns are numeric and
comparable after scaling. The choice of K is clear because the data generator creates three
customer groups. Real customer groups usually overlap more, so the two criteria might
disagree and the choice of K would require judgment. The differences between the groups are
large enough to justify testing different offers. The late-night group has the highest
average order value and uses few promotions, whereas the frequent group uses promotions for
almost half of its orders. The actions in section 1 are proposals and have not been tested.

**Anomaly detection.** The z-score rule achieves the highest F1 score. Every injected basket
has an order value far above its limit, so one variable is sufficient to identify them. The
IQR rule also detects every anomaly, but it incorrectly flags 36 large but normal orders
because its limit is based on the central part of a skewed distribution. The isolation forest
considers five variables, which is helpful only when the combination of values is unusual.
The injected baskets do not test this ability, so the result does not show which detector is
better in general.

The perfect score of the z-score rule must be interpreted with caution. The anomalies are
synthetic, and there is a wide gap between the two groups. The largest ordinary order value is INR
2,738, whereas the smallest injected value is INR 14,264. Any limit between these
two values would give the same result. Real abnormal orders would probably overlap with ordinary
orders, and no detector should be expected to reach a precision and recall of 1.0 in practice.

**Recommender.** The item-based method has the lower prediction error. Although about 92%
of the matrix is empty, the ratings cover only a small number of restaurants. Each restaurant
has 246 ratings on average, whereas each user has only
6.6. Similarities between restaurants are therefore based on more
data than similarities between users would be. Item-based filtering reduces the error by
14% compared with the global mean. However, an error of about
one point on a five-point scale is too large for predicted ratings to be shown to customers.
The quality of the top-5 lists was not measured.

## 5. Limitations

The segmentation uses only four behavioral columns, and K-Means assumes approximately
spherical clusters. City and length of membership were not considered, and each segment
describes customers at a single point in time. The labeled anomalies are injected and
extreme, so the detectors would probably perform less well on subtle forms of abuse. In
practice, contamination must be set from the number of orders the team can review, because
the true anomaly rate is unknown. The recommender uses ratings only. It does not use
information about the restaurants, it relies on simple fallback values for new users, and its
popularity bias was not measured. All three analyses share the simplifications of the
synthetic data generator.
