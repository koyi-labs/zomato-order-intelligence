# Part A: Data Foundation and Statistical Audit

## 1. Cleaning log

The `clean_orders` function in `src/cleaning.py` applies the four cleaning steps in order.
After each step, the script records the number of rows and the total number of missing
cells in `distance_km`, `prep_time_min`, `rider_load` and `weather`. The raw file is loaded with `pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])`,
so the text `NA` in `weather` remains a text value until cleaning step 2.

| Step | Rows | Missing cells |
| --- | ---: | ---: |
| Raw | 12,400 | 1,245 |
| 1. Remove exact duplicates | 12,000 | 1,200 |
| 2. Standardize strings | 12,000 | 1,440 |
| 3. Correct types | 12,000 | 1,440 |
| 4. Remove impossible values | 11,960 | 1,437 |

These counts match the reference run in the assignment exactly. Step 1 removes 400
duplicate rows, which contain 45 missing cells, so the number of missing cells falls from
1,245 to 1,200. Step 2 converts the text `NA` in `weather` to a true missing value, which
adds 240 missing cells. Step 4 removes 40 rows with impossible values: 25 with
`items == 0` and 15 with a negative `distance_km`.

Missing values in `distance_km`, `prep_time_min`, `rider_load` and `weather`
are retained after cleaning. The values in `order_value_inr` and `items` are not altered,
so the abnormally large baskets remain available for the anomaly detection task in Part C.

Number of rows after cleaning: 11,960

## 2. Assertion checks

The cleaned data passes every assertion in `src/cleaning.py::assert_cleaned`. There are no
duplicate rows. The values of `city` are exactly {Bengaluru, Mumbai, Delhi,
Hyderabad, Pune}. Every recorded value satisfies
`items >= 1` and `distance_km > 0`. Every `order_ts` was parsed successfully and falls
between 2026-01-01 00:00 and 2026-04-30 23:59 inclusive. The `order_value_inr` column is
numeric.

## 3. Train/test split

The data was divided into an 80% training set and a 20% test set, using seed 42 and
stratification on `cancelled`. The split was made before any statistic, outlier limit or
imputation value was computed.

| Set | Rows | Cancellation rate |
| --- | ---: | ---: |
| Train (`data/train.csv`) | 9,568 | 0.0654 |
| Test (`data/test.csv`) | 2,392 | 0.0656 |

### Outlier flags for `order_value_inr`

The limits are Q1 − 1.5·IQR and Q3 + 1.5·IQR. They were computed from the training set only
and then applied to both sets. Flagged rows are neither removed nor capped.

| Set | Rows flagged `is_value_outlier = 1` |
| --- | ---: |
| Train | 124 |
| Test | 30 |

### Imputation using training statistics

Missing numeric values were replaced with the training set median, and missing `weather`
values with the training set mode. An assertion confirms that `data/train_imputed.csv` and
`data/test_imputed.csv` contain no missing cells. The files `data/train.csv` and
`data/test.csv` retain their missing values because the Part B pipelines perform
imputation inside cross-validation.

## 4. Merge and city/weather tables

The imputed training set was left-joined to `restaurants.csv`
(`indicator="_merge_restaurant"`) and to `customers.csv`
(`indicator="_merge_customer"`, after dropping `customers.city` to avoid a
duplicate city column). The restaurant merge left 0 unmatched rows and the customer
merge left 0, so every order was matched.

### Mean delivery time, order count and cancellation rate by city and weather

| City | Weather | Mean delivery_time_min | Orders | Cancellation rate |
| --- | --- | ---: | ---: | ---: |
| Bengaluru | clear | 51.68 | 1,332 | 0.0593 |
| Bengaluru | heavy_rain | 65.62 | 140 | 0.1643 |
| Bengaluru | rain | 57.99 | 420 | 0.0524 |
| Delhi | clear | 51.39 | 1,304 | 0.0521 |
| Delhi | heavy_rain | 64.71 | 149 | 0.1342 |
| Delhi | rain | 57.21 | 409 | 0.0465 |
| Hyderabad | clear | 51.42 | 1,249 | 0.0568 |
| Hyderabad | heavy_rain | 65.84 | 119 | 0.1176 |
| Hyderabad | rain | 56.65 | 365 | 0.0630 |
| Mumbai | clear | 51.50 | 1,502 | 0.0732 |
| Mumbai | heavy_rain | 64.61 | 186 | 0.1344 |
| Mumbai | rain | 58.15 | 431 | 0.0742 |
| Pune | clear | 51.62 | 1,372 | 0.0510 |
| Pune | heavy_rain | 67.69 | 162 | 0.1605 |
| Pune | rain | 57.22 | 428 | 0.0561 |

### Percentage of orders with delivery_time_min above 60, by city

| City | % delivery_time_min > 60 |
| --- | ---: |
| Bengaluru | 30.29 |
| Delhi | 30.72 |
| Hyderabad | 29.20 |
| Mumbai | 30.11 |
| Pune | 30.02 |

## 5. NumPy exercise

The columns `delivery_time_min`, `city` and `weather` of the imputed training set were
converted to NumPy arrays. Boolean masks and `bincount` were used to compute two results
without looping over rows: the percentage of orders above 60 minutes in each city, and the
5 × 3 matrix of mean delivery time by city and weather. Both results agree with the pandas
tables above to within 1e-6.

Maximum absolute difference between NumPy and pandas: 1.07e-13

### Mean delivery time by city and weather (NumPy, minutes)

| City | clear | heavy_rain | rain |
| --- | ---: | ---: | ---: |
| Bengaluru | 51.68 | 65.62 | 57.99 |
| Delhi | 51.39 | 64.71 | 57.21 |
| Hyderabad | 51.42 | 65.84 | 56.65 |
| Mumbai | 51.50 | 64.61 | 58.15 |
| Pune | 51.62 | 67.69 | 57.22 |

## 6. Exploratory analysis (training set only)

### Skewness before and after a log transformation

| Variable | Skewness | Skewness after log transformation |
| --- | ---: | ---: |
| delivery_time_min | 0.7173 | -0.0892 |
| order_value_inr | 10.5778 | 0.6672 |

Delivery time is moderately right-skewed, and the log transformation makes it almost
symmetric. Order value is strongly right-skewed because the injected abnormal baskets
extend the upper tail. The log transformation greatly reduces this skewness but does not
eliminate it. The abnormal baskets are retained because Part C requires them.

### Features most correlated with delivery_time_min

| Feature | Pearson correlation |
| --- | ---: |
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| rider_load | 0.1915 |

Distance has by far the strongest correlation with delivery time, followed by
preparation time and rider load. All three variables appear in the formula that the data
generator uses for delivery time. The result is therefore expected, and it confirms that
the data is consistent rather than revealing a new relationship.

### Data-quality table

All counts refer to the raw file of 12,400 rows, including the 400 duplicates. One row
can contain several defects. The column "Rows affected" therefore counts each row once within a
dimension, and the number of individual defects is given separately.

| Dimension | Defect identified | Individual defects | Rows affected | Corrective step |
| --- | --- | ---: | ---: | --- |
| Accuracy | Impossible values: `items == 0` (25 rows) and negative `distance_km` (15 rows). No row has both | 40 | 40 | Step 4 (remove impossible values) |
| Completeness | Missing cells in `distance_km` (493), `prep_time_min` (376) and `rider_load` (376), and `weather` stored as the text `NA` (246) | 1,491 cells | 1,432 | Step 2 converts the text `NA` to a missing value. Missing cells are imputed from training statistics after the split (task 4) |
| Consistency | Day-first dates in `order_ts` (2,484 rows), variations in the case, spacing and spelling of `city` (1,481 rows), and `order_value_inr` stored as text such as "INR 1,240" (1,254 rows) | 5,219 | 4,574 | Step 2 (city names) and step 3 (order values and date formats) |
| Timeliness | No timestamp falls outside the stated period of 2026-01-01 to 2026-04-30 | 0 | 0 | No correction required |
| Uniqueness | Exact duplicate rows in the raw file | 400 | 400 | Step 1 (remove exact duplicates, keep first) |
| Validity | Category values outside the documented categories after standardization: `city` not in the five expected cities (0 rows), `weather` not in clear/rain/heavy_rain/NA (0 rows) | 0 | 0 | No correction required. `assert_cleaned` raises an error if an invalid value appears |

**Overlapping defects.** In the raw file, 59 rows have at least two missing cells, so 1,491
missing cells occur in 1,432 rows. Similarly, 619 rows have at least two consistency
defects, so 5,219 defects occur in 4,574 rows.

**Relation to the cleaning log.** The log in section 1 starts with 1,245 missing cells because
the 246 text values `NA` are still counted as text at that point. After the duplicates are
removed, 1,440 missing cells remain in 1,382 rows, which is the total after cleaning step 2.

## 7. Hypothesis tests (imputed training set, alpha = 0.05)

### Test 1: Delivery time in clear weather and rain

- Normality check. H0: delivery_time_min is normally distributed within the
  weather group. H1: it is not.
- Comparison. H0: the distribution of delivery time is the same in clear weather and rain.
  H1: the distributions differ.
- Shapiro-Wilk on a random sample of 500 rows each (seed 42):
  clear W = 0.9619, p = 4.316e-10;
  rain W = 0.9763, p = 3.072e-07.
  Both p-values are far below 0.05, so normality is rejected. The nonparametric
  Mann-Whitney U test was therefore used instead of a t-test. It compares the same two samples of
  500 orders.
- Mann-Whitney U test: statistic = 91352.0000, p-value = 1.73e-13.
- Decision: Reject H0: delivery time differs between clear and rain weather. In business terms,
  deliveries take longer in rain (57.5 minutes on average, compared with 51.5 in clear weather), so
  the estimate shown to customers should account for the weather.

In this test, a Type I error would mean concluding that rain affects delivery time when it
does not. A Type II error would mean failing to detect a real difference, so customers
would receive the same estimate on rainy and clear days.

### Test 2: Delivery time across the five cities

- H0: the distribution of delivery time is the same in all five cities.
- H1: the distribution differs in at least one city.
- Test 1 showed that delivery time is not normally distributed, so the
  Kruskal-Wallis test was used instead of ANOVA.
- Kruskal-Wallis test: statistic = 2.9936, p-value = 0.5589.
- Decision: Fail to reject H0: there is no evidence that delivery time differs between the cities. In business terms, the data gives no reason to correct the estimate separately for each city. This result does not prove that the cities are identical.

### Test 3: Independence of payment_mode and cancelled

- H0: payment_mode and cancelled are independent.
- H1: payment_mode and cancelled are associated.
- Chi-square test of independence: statistic = 182.2249, degrees of
  freedom = 3, p-value = 2.917e-39.
- Decision: Reject H0: payment mode and cancellation are not independent. In business terms, the payment mode of an order is related to its likelihood of cancellation. The operations team can use payment mode as a risk indicator when prioritizing confirmation calls, but it should not be interpreted as a cause.

Observed frequencies (payment_mode × cancelled):

| payment_mode | cancelled = 0 | cancelled = 1 |
| --- | ---: | ---: |
| card | 1,841 | 96 |
| cod | 1,574 | 247 |
| upi | 4,653 | 245 |
| wallet | 874 | 38 |

Expected frequencies under independence:

| payment_mode | cancelled = 0 | cancelled = 1 |
| --- | ---: | ---: |
| card | 1810.3 | 126.7 |
| cod | 1701.9 | 119.1 |
| upi | 4577.5 | 320.5 |
| wallet | 852.3 | 59.7 |

A significant association does not prove that the payment mode causes cancellation.
Cash-on-delivery orders may differ from UPI orders in other respects, such as order value,
distance or customer segment. These differences could influence both the choice of payment
and the likelihood of cancellation. The association may therefore be confounded.

### Test 4: 95% confidence interval for mean delivery_time_min

- Mean delivery_time_min = 53.9166 minutes, standard deviation =
  14.5575, n = 9,568.
- 95% confidence interval: (53.6249, 54.2083) minutes,
  computed as x̄ ± 1.96 · s / √n.
- Interpretation: if this sampling procedure were repeated many times, about
  95% of the intervals constructed this way would contain the true mean
  delivery time. The interval does not mean that 95% of individual deliveries fall within
  these limits.

## 8. Discussion

**Purpose.** Parts B, C and E depend on these files, so an error at this stage would affect
their results. Two decisions reduce this risk. First, `NA` is loaded as text, which ensures
that missing weather values are counted and handled in the documented step. Second, the data
is split before any median, mode or outlier limit is computed, which prevents information
from the test set from influencing training.

**Interpretation.** Distance, preparation time and rider load are the numeric variables most
strongly correlated with delivery time. Orders placed in rain take about
6 minutes longer on average. The tests found no evidence of a difference between cities. The
cancellation rate is 13.6% for cash-on-delivery orders and 4.9% for the other payment modes.
These results support the use of distance, weather and payment mode as model inputs in
Part B.

**Business implications.** Delivery estimates should account for rain and distance. The tests
provide no reason to build a separate model for each city. Payment mode can help the
operations team decide which customers should receive a reminder. It should not be used to
restrict cash on delivery, for the reasons given in `docs/model_card_cancel_risk.md`.

**Limitations.** The Mann-Whitney and Kruskal-Wallis tests compare
ranks rather than means, so statements about means also rely on the averages in section 4.
Failing to reject H0 for cities indicates a lack of evidence and does not prove that the
cities are equal. The tests use imputed data, in which 193 training rows with missing weather
were labeled as clear. The clear group therefore probably contains some rainy orders.
Because the data is synthetic, these tests mainly confirm how it was generated.
