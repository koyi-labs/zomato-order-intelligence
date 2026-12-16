# Part A: Data Foundation and Statistical Audit

## 1. Cleaning log

`clean_orders` in `src/cleaning.py` applies the four cleaning steps in order.
Row count and total missing cells (across `distance_km`, `prep_time_min`,
`rider_load`, `weather`) are logged after each step. The raw file is loaded
with `pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])`,
so the text `NA` in `weather` stays as text until cleaning step 2.

| Step | Rows | Missing cells |
| --- | ---: | ---: |
| Raw | 12,400 | 1,245 |
| 1. Remove exact duplicates | 12,000 | 1,200 |
| 2. Standardise strings | 12,000 | 1,440 |
| 3. Correct types | 12,000 | 1,440 |
| 4. Remove impossible values | 11,960 | 1,437 |

Reference run: rows 12,400 → 12,000 → 12,000 → 12,000 → 11,960;
missing cells 1,245 → 1,200 → 1,440 → 1,440 → 1,437. This run matches
the reference exactly. 400 duplicate rows are removed in step 1 (45 of
their missing cells go with them, so the missing count falls from 1,245 to
1,200). The missing count rises by 240 in step 2 when the text `NA` in
`weather` becomes a true missing value. Finally, 40 impossible rows (25 with
`items == 0`, 15 with negative `distance_km`) are removed in step 4.

Missing values in `distance_km`, `prep_time_min`, `rider_load` and `weather`
are left in place after cleaning. `order_value_inr` and `items` are not
altered, so the extreme baskets stay intact for Part C.

Cleaned row count: 11,960

## 2. Assertion checks

All assertions in `src/cleaning.py::assert_cleaned` pass on the cleaned
data: no duplicate rows; `city` is exactly {Bengaluru, Mumbai, Delhi,
Hyderabad, Pune}; `items >= 1` and `distance_km > 0` wherever present;
every `order_ts` is parsed and lies between 2026-01-01 00:00 and
2026-04-30 23:59 inclusive; `order_value_inr` is numeric.

## 3. Train/test split

Split before any statistic, outlier fence or imputation value was computed:
80/20, seed 42, stratified on `cancelled`.

| Set | Rows | Cancel rate |
| --- | ---: | ---: |
| Train (`data/train.csv`) | 9,568 | 0.0654 |
| Test (`data/test.csv`) | 2,392 | 0.0656 |

### Outlier flags (IQR fences on `order_value_inr`, computed on train only)

Fences are Q1 − 1.5·IQR and Q3 + 1.5·IQR of the training set, applied to
both sets. Flagged rows are kept, not removed or capped.

| Set | Rows flagged `is_value_outlier = 1` |
| --- | ---: |
| Train | 124 |
| Test | 30 |

### Imputation (train-only medians / mode)

Numeric columns imputed with the training-set median, `weather` with the
training-set mode. After imputation, missing cells are 0 in both
`data/train_imputed.csv` and `data/test_imputed.csv` (asserted in code).
`data/train.csv` and `data/test.csv` keep their missing values. The Part B
pipelines impute inside cross-validation.

## 4. Merge and city/weather tables

The imputed training set was left-joined to `restaurants.csv`
(`indicator="_merge_restaurant"`) and to `customers.csv`
(`indicator="_merge_customer"`, after dropping `customers.city` to avoid a
duplicate city column). Left-only rows: restaurant merge 0,
customer merge 0, no unmatched rows.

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

`delivery_time_min`, `city` and `weather` of the imputed training frame were
converted to NumPy arrays. The per-city percentage above 60 minutes and the
5 × 3 matrix of mean delivery time by city and weather were computed with
boolean masks and `bincount` (no loops over rows). Both agree with the
pandas tables above to within 1e-6.

Maximum absolute difference (NumPy vs pandas): 1.07e-13

### Mean delivery time by city and weather (NumPy, minutes)

| City | clear | heavy_rain | rain |
| --- | ---: | ---: | ---: |
| Bengaluru | 51.68 | 65.62 | 57.99 |
| Delhi | 51.39 | 64.71 | 57.21 |
| Hyderabad | 51.42 | 65.84 | 56.65 |
| Mumbai | 51.50 | 64.61 | 58.15 |
| Pune | 51.62 | 67.69 | 57.22 |

## 6. Exploratory analysis (training set only)

### Skewness before and after a log transform

| Variable | Skewness | Skewness after log |
| --- | ---: | ---: |
| delivery_time_min | 0.7173 | -0.0892 |
| order_value_inr | 10.5778 | 0.6672 |

Delivery time is mildly right-skewed and the log transform brings it close
to symmetric. Order value is strongly right-skewed (the injected abnormal
baskets stretch the tail). The log transform reduces the skew sharply but
does not remove it, which is why the extreme baskets are kept for Part C
rather than trimmed here.

### Features most correlated with delivery_time_min

| Feature | Pearson correlation |
| --- | ---: |
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| rider_load | 0.1915 |

Distance is by far the strongest driver of delivery time, followed by
preparation time and rider load. All three enter the ETA formula the
generator used, so this is the expected pattern and a sanity check on the
data rather than a discovery.

### Data-quality table

| Dimension | Defect found | Rows affected | Cleaning step that fixed it |
| --- | --- | ---: | --- |
| Accuracy | Impossible values: `items == 0` (25 rows) and negative `distance_km` (15 rows) | 40 | Step 4 (remove impossible values) |
| Completeness | Missing values in `distance_km`, `prep_time_min`, `rider_load` (1,245 cells in the raw file, including duplicated rows) plus `weather` encoded as the text `NA` (246 rows) | 1,245 missing cells + 246 text-NA rows | Step 2 (text `NA` → missing); the remaining missing cells are left in place and imputed from training statistics after the split |
| Consistency | Two `order_ts` formats (2,484 rows in dd/mm/YYYY), city case/spacing/spelling variants (1,481 rows), `order_value_inr` stored as text such as "INR 1,240" (1,254 rows) | 5,219 | Step 2 (city standardisation) and step 3 (value conversion, per-format date parsing) |
| Timeliness | No timestamp outside the stated window 2026-01-01 to 2026-04-30 and none in the future | 0 | None needed, none found, 0 rows |
| Uniqueness | Exact duplicate rows in the raw file (400 rows) | 400 | Step 1 (remove exact duplicates, keep first) |
| Validity | Category values outside the documented enumerations after standardisation: `city` not in the five expected cities (0 rows), `weather` not in clear/rain/heavy_rain/NA (0 rows) | 0 | None needed; `assert_cleaned` fails loudly if any appear |

## 7. Hypothesis tests (imputed training set, alpha = 0.05)

### Test 1: Normality and mean delivery time, clear vs rain

- H0: delivery_time_min is normally distributed within each weather group,
  and the two groups have equal mean delivery time.
- H1: delivery time is not normal in at least one group, or the group means differ.
- Shapiro-Wilk on a random sample of 500 rows each (seed 42):
  clear W = 0.9619, p = 4.316e-10;
  rain W = 0.9763, p = 3.072e-07.
  Both p-values are far below 0.05, so normality is rejected and the
  non-parametric Mann-Whitney U test was used instead of a t-test.
- Mann-Whitney U test: statistic = 91352.0000, p-value = 1.73e-13.
- Decision: Reject H0: mean delivery time differs between clear and rain weather. In business language: rain slows
  deliveries down, so the ETA shown to customers should add a weather
  allowance rather than treating clear and rainy days the same.

A Type I error here would mean concluding that rain changes delivery time
when in fact it does not. A Type II error would mean missing a real
rain effect and showing customers the same ETA on rainy days as on clear days.

### Test 2: Mean delivery time across the five cities

- H0: mean delivery time is the same in all five cities.
- H1: at least one city's mean delivery time differs.
- The normality check in Test 1 argues against ANOVA, so the
  Kruskal-Wallis test was used.
- Kruskal-Wallis test: statistic = 2.9936, p-value = 0.5589.
- Decision: Fail to reject H0: no evidence that mean delivery time differs across cities. In business language: there is no evidence of city-level differences, so one ETA model can be shared across cities without a per-city correction.

### Test 3: Independence of payment_mode and cancelled

- H0: payment_mode and cancelled are independent.
- H1: payment_mode and cancelled are associated.
- Chi-square test of independence: statistic = 182.2249, degrees of
  freedom = 3, p-value = 2.917e-39.
- Decision: Reject H0: payment mode and cancellation are not independent. In business language: the payment method an order uses is related to whether it gets cancelled, so the operations team can reasonably prioritise confirmation calls by payment mode, but only as a risk signal, not as a cause.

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

A significant association here does not prove that payment mode causes
cancellation: COD orders may differ from UPI orders in other ways (order
value, distance, customer segment) that drive both the payment choice and
the cancellation, so the association is a correlation that could be
confounded.

### Test 4: 95% confidence interval of mean delivery_time_min

- Mean delivery_time_min = 53.9166 minutes, standard deviation =
  14.5575, n = 9,568.
- 95% confidence interval: (53.6249, 54.2083) minutes,
  computed as x̄ ± 1.96 · s / √n.
- Interpretation: if this sampling procedure were repeated many times, about
  95% of the intervals constructed this way would contain the true mean
  delivery time. It is not a statement that 95% of individual deliveries
  fall inside this interval.

## 8. Discussion

**Purpose.** Every later part uses these files, so an error here would affect all
results. Two choices protect them. The text `NA` is loaded as text, so that missing
weather is counted and handled in the documented step. The split comes before any
median, mode or fence is computed, so nothing about the test orders reaches training.

**What the results mean.** Distance, preparation time and rider load are the
strongest numeric drivers of delivery time, and rain adds about
6 minutes on average. Cities do not differ measurably. Cash-on-delivery
orders are cancelled at 13.6%, against 4.9% for the other payment modes. This is the
reason distance, weather and payment mode are kept as model inputs in Part B.

**What this means for the business.** Estimates should allow for rain and distance,
and one model can serve all five cities. Payment mode can decide who receives a
helpful reminder. It should not be used to restrict cash on delivery, for the
reasons given in `docs/model_card_cancel_risk.md`.

**Limitations.** The Mann-Whitney and Kruskal-Wallis tests compare distributions
through ranks, not means, so statements about means also rely on the averages in
section 4. Not rejecting H0 for cities is a lack of evidence, not proof that cities
are equal. The tests use imputed data: 193 training rows with missing weather were
labelled clear, which slightly hides the effect of rain. The data is synthetic, so
these tests mainly confirm how it was generated.
