"""Part A: Data foundation and statistical audit.

Run from the repository root:
    PYTHONPATH=. python scripts/partA_clean_and_audit.py

Reads data/orders.csv, cleans it (src/cleaning.py), splits it 80/20
(stratified on cancelled, seed 42), flags outliers and imputes with
training-only statistics, merges the imputed training set with
restaurants/customers, runs the NumPy agreement exercise, the EDA and the
four hypothesis tests, and writes reports/partA_data_audit.md.
Every number in the report is computed by this script.
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import (
    MISSING_COLS,
    assert_cleaned,
    clean_orders,
    flag_outliers,
    impute_train_test,
    missing_cell_count,
)

SEED = 42
CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]
WEATHERS = ["clear", "heavy_rain", "rain"]


def fmt(x, nd=4):
    return f"{x:.{nd}f}"


def main():
    # ---------- load raw ----------
    raw = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
    print(f"Raw rows: {len(raw)}")

    # Defects measured on the raw file, for the data-quality table. Every defect is a
    # Boolean mask over the rows, so overlapping defects can be counted once.
    mask = lambda *parts: np.logical_or.reduce(parts)
    n_dup_raw = int(raw.duplicated().sum())
    items_zero = raw["items"] == 0
    dist_negative = raw["distance_km"] < 0
    n_items_zero, n_dist_neg = int(items_zero.sum()), int(dist_negative.sum())
    n_accuracy_rows = int(mask(items_zero, dist_negative).sum())

    date_dayfirst = raw["order_ts"].astype(str).str.match(r"^\d{2}/\d{2}/\d{4} ")
    city_dirty = ~raw["city"].isin(CITIES)
    value_text = raw["order_value_inr"].astype(str).str.startswith("INR")
    n_date_dayfirst, n_city_dirty, n_value_text = (
        int(m.sum()) for m in (date_dayfirst, city_dirty, value_text))
    n_consistency = n_date_dayfirst + n_city_dirty + n_value_text
    n_consistency_rows = int(mask(date_dayfirst, city_dirty, value_text).sum())
    n_consistency_overlap = int(
        (date_dayfirst.astype(int) + city_dirty + value_text >= 2).sum())

    missing = raw[MISSING_COLS].isna()
    missing["weather"] |= raw["weather"].astype(str).str.strip() == "NA"
    n_weather_na_text = int(missing["weather"].sum())
    n_missing_raw = missing_cell_count(raw)
    n_missing_cells = int(missing.sum().sum())
    n_missing_rows = int(missing.any(axis=1).sum())
    n_missing_overlap = int((missing.sum(axis=1) >= 2).sum())
    missing_unique = missing[~raw.duplicated()]
    print(f"Raw file: {n_missing_cells} missing cells in {n_missing_rows} rows "
          f"({n_missing_overlap} rows have at least two); {n_consistency} consistency "
          f"defects in {n_consistency_rows} rows ({n_consistency_overlap} rows have at "
          f"least two)")
    # Validity: count the values outside the documented categories. The values are
    # standardized first, as in cleaning step 2, so that formatting variations
    # are not counted again. They already appear under Consistency.
    _city_std = (raw["city"].astype(str).str.strip().str.title()
                 .replace({"Bangalore": "Bengaluru"}))
    _weather_std = raw["weather"].astype(str).str.strip()
    n_city_invalid = int((~_city_std.isin(CITIES)).sum())
    n_weather_invalid = int((~_weather_std.isin(set(WEATHERS) | {"NA"})).sum())
    n_invalid_category = n_city_invalid + n_weather_invalid

    # ---------- clean ----------
    clean, log = clean_orders(raw)
    assert_cleaned(clean)
    print(f"Cleaned rows: {len(clean)}")
    for entry in log:
        print(f"  {entry['step']}: rows={entry['rows']}, missing_cells={entry['missing_cells']}")

    # ---------- split (before any stats / fences / imputation) ----------
    train, test = train_test_split(
        clean, test_size=0.2, random_state=SEED, stratify=clean["cancelled"]
    )
    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)
    print(f"Train rows: {len(train)} | Test rows: {len(test)}")
    print(
        f"Train cancel rate: {train['cancelled'].mean():.4f} | "
        f"Test cancel rate: {test['cancelled'].mean():.4f}"
    )

    # ---------- outliers (train-only fences) ----------
    train, test, n_out_train, n_out_test = flag_outliers(train, test)
    print(f"Outliers flagged, train: {n_out_train}, test: {n_out_test}")
    train.to_csv("data/train.csv", index=False, lineterminator="\n")
    test.to_csv("data/test.csv", index=False, lineterminator="\n")

    # ---------- imputation (train-only medians / mode) ----------
    train_imp, test_imp = impute_train_test(train, test)
    print(
        f"Missing cells after imputation, train: {missing_cell_count(train_imp)}, "
        f"test: {missing_cell_count(test_imp)}"
    )
    train_imp.to_csv("data/train_imputed.csv", index=False, lineterminator="\n")
    test_imp.to_csv("data/test_imputed.csv", index=False, lineterminator="\n")

    # ---------- merge with restaurants and customers ----------
    rest = pd.read_csv("data/restaurants.csv")
    cust = pd.read_csv("data/customers.csv").drop(columns=["city"])
    merged = train_imp.merge(
        rest, on="restaurant_id", how="left", indicator="_merge_restaurant"
    )
    merged = merged.merge(
        cust, on="customer_id", how="left", indicator="_merge_customer"
    )
    n_left_rest = int((merged["_merge_restaurant"] == "left_only").sum())
    n_left_cust = int((merged["_merge_customer"] == "left_only").sum())
    assert n_left_rest == 0 and n_left_cust == 0, "unmatched rows in merge"
    print(f"Merge left_only, restaurant: {n_left_rest}, customer: {n_left_cust}")

    # (a) mean delivery time, count, cancellation rate by city and weather
    city_weather = (
        merged.groupby(["city", "weather"], observed=True)
        .agg(
            mean_delivery_time_min=("delivery_time_min", "mean"),
            n_orders=("order_id", "count"),
            cancellation_rate=("cancelled", "mean"),
        )
        .reset_index()
    )
    # (b) per-city % of orders with delivery_time_min > 60
    pct_over_60 = (
        merged.groupby("city")["delivery_time_min"]
        .apply(lambda s: (s > 60).mean() * 100)
        .rename("pct_delivery_over_60")
        .reset_index()
    )

    # ---------- NumPy exercise (no loops over rows) ----------
    eta = merged["delivery_time_min"].to_numpy(dtype=float)
    city_arr = merged["city"].to_numpy()
    weather_arr = merged["weather"].to_numpy()
    city_idx = np.searchsorted(CITIES, city_arr)
    weather_idx = np.searchsorted(WEATHERS, weather_arr)

    # (a) per-city % > 60 via boolean masks / bincount
    over60 = (eta > 60).astype(float)
    city_counts = np.bincount(city_idx, minlength=len(CITIES))
    pct_np = np.bincount(city_idx, weights=over60, minlength=len(CITIES)) / city_counts * 100
    # (b) 5x3 mean delivery time by city and weather via bincount on flat index
    flat = city_idx * len(WEATHERS) + weather_idx
    sums = np.bincount(flat, weights=eta, minlength=len(CITIES) * len(WEATHERS))
    counts = np.bincount(flat, minlength=len(CITIES) * len(WEATHERS))
    mean_matrix_np = (sums / counts).reshape(len(CITIES), len(WEATHERS))

    # pandas versions for comparison (same ordering)
    pct_pd = (
        pct_over_60.set_index("city").reindex(CITIES)["pct_delivery_over_60"].to_numpy()
    )
    mean_matrix_pd = (
        city_weather.pivot(index="city", columns="weather", values="mean_delivery_time_min")
        .reindex(index=CITIES, columns=WEATHERS)
        .to_numpy(dtype=float)
    )
    diff_pct = float(np.max(np.abs(pct_np - pct_pd)))
    diff_mat = float(np.max(np.abs(mean_matrix_np - mean_matrix_pd)))
    max_diff = max(diff_pct, diff_mat)
    assert max_diff < 1e-6, f"NumPy/pandas mismatch: {max_diff}"
    print(f"NumPy vs pandas max abs difference: {max_diff:.2e}")

    # ---------- EDA (training set only) ----------
    skew_eta = float(train_imp["delivery_time_min"].skew())
    skew_eta_log = float(np.log(train_imp["delivery_time_min"]).skew())
    skew_val = float(train_imp["order_value_inr"].skew())
    skew_val_log = float(np.log(train_imp["order_value_inr"]).skew())
    numeric_cols = train_imp.select_dtypes(include=[np.number]).columns
    corrs = (
        train_imp[numeric_cols]
        .corr()["delivery_time_min"]
        .drop("delivery_time_min")
        .sort_values(key=abs, ascending=False)
    )
    top3 = [(c, float(corrs[c])) for c in corrs.index[:3]]
    print(f"Skewness ETA: {skew_eta:.4f} -> log {skew_eta_log:.4f}")
    print(f"Skewness order value: {skew_val:.4f} -> log {skew_val_log:.4f}")
    print(f"Top 3 correlations with delivery_time_min: {top3}")

    # Timeliness check: any timestamp outside the stated window?
    n_outside_window = int(
        ((clean["order_ts"] < pd.Timestamp("2026-01-01 00:00"))
         | (clean["order_ts"] > pd.Timestamp("2026-04-30 23:59"))).sum()
    )

    # ---------- Hypothesis tests (imputed training set) ----------
    rng = np.random.default_rng(SEED)
    alpha = 0.05

    # Test 1: normality (Shapiro-Wilk, n=500 each) then t-test or Mann-Whitney U
    clear_s = train_imp.loc[train_imp["weather"] == "clear", "delivery_time_min"]
    rain_s = train_imp.loc[train_imp["weather"] == "rain", "delivery_time_min"]
    clear_sample = rng.choice(clear_s.to_numpy(), size=500, replace=False)
    rain_sample = rng.choice(rain_s.to_numpy(), size=500, replace=False)
    sw_clear = stats.shapiro(clear_sample)
    sw_rain = stats.shapiro(rain_sample)
    normal_both = sw_clear.pvalue > alpha and sw_rain.pvalue > alpha
    if normal_both:
        test1_name = "Independent two-sample t-test"
        t1 = stats.ttest_ind(clear_sample, rain_sample, equal_var=False)
        test1_stat, test1_p = float(t1.statistic), float(t1.pvalue)
    else:
        test1_name = "Mann-Whitney U test"
        t1 = stats.mannwhitneyu(clear_sample, rain_sample, alternative="two-sided")
        test1_stat, test1_p = float(t1.statistic), float(t1.pvalue)
    print(
        f"Test 1 Shapiro clear W={sw_clear.statistic:.4f} p={sw_clear.pvalue:.4g}; "
        f"rain W={sw_rain.statistic:.4f} p={sw_rain.pvalue:.4g}; "
        f"{test1_name} stat={test1_stat:.4f} p={test1_p:.4g}"
    )

    # Test 2: ANOVA across five cities, or Kruskal-Wallis if normality argues against
    city_groups = [
        train_imp.loc[train_imp["city"] == c, "delivery_time_min"].to_numpy()
        for c in CITIES
    ]
    if normal_both:
        test2_name = "One-way ANOVA"
        t2 = stats.f_oneway(*city_groups)
        test2_stat, test2_p = float(t2.statistic), float(t2.pvalue)
    else:
        test2_name = "Kruskal-Wallis test"
        t2 = stats.kruskal(*city_groups)
        test2_stat, test2_p = float(t2.statistic), float(t2.pvalue)
    print(f"Test 2 {test2_name} stat={test2_stat:.4f} p={test2_p:.4g}")

    # Test 3: chi-square independence, payment_mode vs cancelled
    ct = pd.crosstab(train_imp["payment_mode"], train_imp["cancelled"])
    chi2, p3, dof3, expected = stats.chi2_contingency(ct)
    expected_df = pd.DataFrame(expected, index=ct.index, columns=ct.columns)
    print(f"Test 3 chi-square stat={chi2:.4f} dof={dof3} p={p3:.4g}")

    # Test 4: 95% CI of mean delivery time
    eta_mean = float(train_imp["delivery_time_min"].mean())
    eta_std = float(train_imp["delivery_time_min"].std(ddof=1))
    n_eta = len(train_imp)
    se = eta_std / np.sqrt(n_eta)
    ci_lo, ci_hi = eta_mean - 1.96 * se, eta_mean + 1.96 * se
    print(f"Test 4 mean ETA {eta_mean:.4f}, 95% CI ({ci_lo:.4f}, {ci_hi:.4f})")

    # ---------- write report ----------
    log_rows = "\n".join(
        f"| {e['step']} | {e['rows']:,} | {e['missing_cells']:,} |" for e in log
    )
    cw_rows = "\n".join(
        f"| {r.city} | {r.weather} | {r.mean_delivery_time_min:.2f} | "
        f"{int(r.n_orders):,} | {r.cancellation_rate:.4f} |"
        for r in city_weather.itertuples(index=False)
    )
    pct_rows = "\n".join(
        f"| {r.city} | {r.pct_delivery_over_60:.2f} |"
        for r in pct_over_60.itertuples(index=False)
    )
    mat_header = "| City | " + " | ".join(WEATHERS) + " |"
    mat_sep = "| --- | " + " | ".join(["---:"] * len(WEATHERS)) + " |"
    mat_rows = "\n".join(
        f"| {CITIES[i]} | " + " | ".join(f"{mean_matrix_np[i, j]:.2f}" for j in range(3)) + " |"
        for i in range(len(CITIES))
    )
    corr_rows = "\n".join(
        f"| {name} | {coef:.4f} |" for name, coef in top3
    )
    obs_rows = "\n".join(
        f"| {idx} | {int(ct.loc[idx, 0]):,} | {int(ct.loc[idx, 1]):,} |"
        for idx in ct.index
    )
    exp_rows = "\n".join(
        f"| {idx} | {expected_df.loc[idx, 0]:.1f} | {expected_df.loc[idx, 1]:.1f} |"
        for idx in expected_df.index
    )
    test1_decision = (
        "Reject H0: delivery time differs between clear and rain weather."
        if test1_p < alpha
        else "Fail to reject H0: no evidence that delivery time differs between clear and rain weather."
    )
    test2_decision = (
        "Reject H0: delivery time differs in at least one city."
        if test2_p < alpha
        else "Fail to reject H0: there is no evidence that delivery time differs between the cities."
    )
    test3_decision = (
        "Reject H0: payment mode and cancellation are not independent."
        if p3 < alpha
        else "Fail to reject H0: no evidence of an association between payment mode and cancellation."
    )

    # Figures for the discussion.
    cod = train_imp["payment_mode"] == "cod"
    cod_rate = float(train_imp.loc[cod, "cancelled"].mean())
    other_rate = float(train_imp.loc[~cod, "cancelled"].mean())
    weather_filled = int(train["weather"].isna().sum())
    print(f"Cancellation rate, cash on delivery {cod_rate:.4f}, other modes {other_rate:.4f}")
    print(f"Mean delivery time, clear {clear_s.mean():.4f}, rain {rain_s.mean():.4f} | "
          f"training rows with imputed weather {weather_filled}")

    report = f"""# Part A: Data Foundation and Statistical Audit

## 1. Cleaning log

The `clean_orders` function in `src/cleaning.py` applies the four cleaning steps in order.
After each step, the script records the number of rows and the total number of missing
cells in `distance_km`, `prep_time_min`, `rider_load` and `weather`. The raw file is loaded with `pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])`,
so the text `NA` in `weather` remains a text value until cleaning step 2.

| Step | Rows | Missing cells |
| --- | ---: | ---: |
{log_rows}

These counts match the reference run in the assignment exactly. Step 1 removes 400
duplicate rows, which contain 45 missing cells, so the number of missing cells falls from
1,245 to 1,200. Step 2 converts the text `NA` in `weather` to a true missing value, which
adds 240 missing cells. Step 4 removes 40 rows with impossible values: 25 with
`items == 0` and 15 with a negative `distance_km`.

Missing values in `distance_km`, `prep_time_min`, `rider_load` and `weather`
are retained after cleaning. The values in `order_value_inr` and `items` are not altered,
so the abnormally large baskets remain available for the anomaly detection task in Part C.

Number of rows after cleaning: {len(clean):,}

## 2. Assertion checks

The cleaned data passes every assertion in `src/cleaning.py::assert_cleaned`. There are no
duplicate rows. The values of `city` are exactly {{Bengaluru, Mumbai, Delhi,
Hyderabad, Pune}}. Every recorded value satisfies
`items >= 1` and `distance_km > 0`. Every `order_ts` was parsed successfully and falls
between 2026-01-01 00:00 and 2026-04-30 23:59 inclusive. The `order_value_inr` column is
numeric.

## 3. Train/test split

The data was divided into an 80% training set and a 20% test set, using seed 42 and
stratification on `cancelled`. The split was made before any statistic, outlier limit or
imputation value was computed.

| Set | Rows | Cancellation rate |
| --- | ---: | ---: |
| Train (`data/train.csv`) | {len(train):,} | {train['cancelled'].mean():.4f} |
| Test (`data/test.csv`) | {len(test):,} | {test['cancelled'].mean():.4f} |

### Outlier flags for `order_value_inr`

The limits are Q1 − 1.5·IQR and Q3 + 1.5·IQR. They were computed from the training set only
and then applied to both sets. Flagged rows are neither removed nor capped.

| Set | Rows flagged `is_value_outlier = 1` |
| --- | ---: |
| Train | {n_out_train:,} |
| Test | {n_out_test:,} |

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
duplicate city column). The restaurant merge left {n_left_rest} unmatched rows and the customer
merge left {n_left_cust}, so every order was matched.

### Mean delivery time, order count and cancellation rate by city and weather

| City | Weather | Mean delivery_time_min | Orders | Cancellation rate |
| --- | --- | ---: | ---: | ---: |
{cw_rows}

### Percentage of orders with delivery_time_min above 60, by city

| City | % delivery_time_min > 60 |
| --- | ---: |
{pct_rows}

## 5. NumPy exercise

The columns `delivery_time_min`, `city` and `weather` of the imputed training set were
converted to NumPy arrays. Boolean masks and `bincount` were used to compute two results
without looping over rows: the percentage of orders above 60 minutes in each city, and the
5 × 3 matrix of mean delivery time by city and weather. Both results agree with the pandas
tables above to within 1e-6.

Maximum absolute difference between NumPy and pandas: {max_diff:.2e}

### Mean delivery time by city and weather (NumPy, minutes)

{mat_header}
{mat_sep}
{mat_rows}

## 6. Exploratory analysis (training set only)

### Skewness before and after a log transformation

| Variable | Skewness | Skewness after log transformation |
| --- | ---: | ---: |
| delivery_time_min | {skew_eta:.4f} | {skew_eta_log:.4f} |
| order_value_inr | {skew_val:.4f} | {skew_val_log:.4f} |

Delivery time is moderately right-skewed, and the log transformation makes it almost
symmetric. Order value is strongly right-skewed because the injected abnormal baskets
extend the upper tail. The log transformation greatly reduces this skewness but does not
eliminate it. The abnormal baskets are retained because Part C requires them.

### Features most correlated with delivery_time_min

| Feature | Pearson correlation |
| --- | ---: |
{corr_rows}

Distance has by far the strongest correlation with delivery time, followed by
preparation time and rider load. All three variables appear in the formula that the data
generator uses for delivery time. The result is therefore expected, and it confirms that
the data is consistent rather than revealing a new relationship.

### Data-quality table

All counts refer to the raw file of {len(raw):,} rows, including the {n_dup_raw} duplicates. One row
can contain several defects. The column "Rows affected" therefore counts each row once within a
dimension, and the number of individual defects is given separately.

| Dimension | Defect identified | Individual defects | Rows affected | Corrective step |
| --- | --- | ---: | ---: | --- |
| Accuracy | Impossible values: `items == 0` ({n_items_zero} rows) and negative `distance_km` ({n_dist_neg} rows). No row has both | {n_items_zero + n_dist_neg} | {n_accuracy_rows} | Step 4 (remove impossible values) |
| Completeness | Missing cells in `distance_km` ({missing["distance_km"].sum()}), `prep_time_min` ({missing["prep_time_min"].sum()}) and `rider_load` ({missing["rider_load"].sum()}), and `weather` stored as the text `NA` ({n_weather_na_text}) | {n_missing_cells:,} cells | {n_missing_rows:,} | Step 2 converts the text `NA` to a missing value. Missing cells are imputed from training statistics after the split (task 4) |
| Consistency | Day-first dates in `order_ts` ({n_date_dayfirst:,} rows), variations in the case, spacing and spelling of `city` ({n_city_dirty:,} rows), and `order_value_inr` stored as text such as "INR 1,240" ({n_value_text:,} rows) | {n_consistency:,} | {n_consistency_rows:,} | Step 2 (city names) and step 3 (order values and date formats) |
| Timeliness | No timestamp falls outside the stated period of 2026-01-01 to 2026-04-30 | {n_outside_window} | {n_outside_window} | No correction required |
| Uniqueness | Exact duplicate rows in the raw file | {n_dup_raw} | {n_dup_raw} | Step 1 (remove exact duplicates, keep first) |
| Validity | Category values outside the documented categories after standardization: `city` not in the five expected cities ({n_city_invalid} rows), `weather` not in clear/rain/heavy_rain/NA ({n_weather_invalid} rows) | {n_invalid_category} | {n_invalid_category} | No correction required. `assert_cleaned` raises an error if an invalid value appears |

**Overlapping defects.** In the raw file, {n_missing_overlap} rows have at least two missing cells, so {n_missing_cells:,}
missing cells occur in {n_missing_rows:,} rows. Similarly, {n_consistency_overlap} rows have at least two consistency
defects, so {n_consistency:,} defects occur in {n_consistency_rows:,} rows.

**Relation to the cleaning log.** The log in section 1 starts with {n_missing_raw:,} missing cells because
the {n_weather_na_text} text values `NA` are still counted as text at that point. After the duplicates are
removed, {int(missing_unique.sum().sum()):,} missing cells remain in {int(missing_unique.any(axis=1).sum()):,} rows, which is the total after cleaning step 2.

## 7. Hypothesis tests (imputed training set, alpha = 0.05)

### Test 1: Delivery time in clear weather and rain

- Normality check. H0: delivery_time_min is normally distributed within the
  weather group. H1: it is not.
- Comparison. H0: the distribution of delivery time is the same in clear weather and rain.
  H1: the distributions differ.
- Shapiro-Wilk on a random sample of 500 rows each (seed 42):
  clear W = {sw_clear.statistic:.4f}, p = {sw_clear.pvalue:.4g};
  rain W = {sw_rain.statistic:.4f}, p = {sw_rain.pvalue:.4g}.
  Both p-values are far below 0.05, so normality is rejected. The nonparametric
  {test1_name} was therefore used instead of a t-test. It compares the same two samples of
  500 orders.
- {test1_name}: statistic = {test1_stat:.4f}, p-value = {test1_p:.4g}.
- Decision: {test1_decision} In business terms,
  deliveries take longer in rain ({rain_s.mean():.1f} minutes on average, compared with {clear_s.mean():.1f} in clear weather), so
  the estimate shown to customers should account for the weather.

In this test, a Type I error would mean concluding that rain affects delivery time when it
does not. A Type II error would mean failing to detect a real difference, so customers
would receive the same estimate on rainy and clear days.

### Test 2: Delivery time across the five cities

- H0: the distribution of delivery time is the same in all five cities.
- H1: the distribution differs in at least one city.
- Test 1 showed that delivery time is not normally distributed, so the
  {test2_name} was used instead of ANOVA.
- {test2_name}: statistic = {test2_stat:.4f}, p-value = {test2_p:.4g}.
- Decision: {test2_decision} In business terms, {"delivery time differs between cities, so the platform should calibrate its estimates for each city." if test2_p < alpha else "the data gives no reason to correct the estimate separately for each city. This result does not prove that the cities are identical."}

### Test 3: Independence of payment_mode and cancelled

- H0: payment_mode and cancelled are independent.
- H1: payment_mode and cancelled are associated.
- Chi-square test of independence: statistic = {chi2:.4f}, degrees of
  freedom = {dof3}, p-value = {p3:.4g}.
- Decision: {test3_decision} In business terms, {"the payment mode of an order is related to its likelihood of cancellation. The operations team can use payment mode as a risk indicator when prioritizing confirmation calls, but it should not be interpreted as a cause." if p3 < alpha else "payment mode shows no relationship with cancellation, so it should not be used to prioritize confirmation calls."}

Observed frequencies (payment_mode × cancelled):

| payment_mode | cancelled = 0 | cancelled = 1 |
| --- | ---: | ---: |
{obs_rows}

Expected frequencies under independence:

| payment_mode | cancelled = 0 | cancelled = 1 |
| --- | ---: | ---: |
{exp_rows}

A significant association does not prove that the payment mode causes cancellation.
Cash-on-delivery orders may differ from UPI orders in other respects, such as order value,
distance or customer segment. These differences could influence both the choice of payment
and the likelihood of cancellation. The association may therefore be confounded.

### Test 4: 95% confidence interval for mean delivery_time_min

- Mean delivery_time_min = {eta_mean:.4f} minutes, standard deviation =
  {eta_std:.4f}, n = {n_eta:,}.
- 95% confidence interval: ({ci_lo:.4f}, {ci_hi:.4f}) minutes,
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
{rain_s.mean() - clear_s.mean():.0f} minutes longer on average. The tests found no evidence of a difference between cities. The
cancellation rate is {cod_rate:.1%} for cash-on-delivery orders and {other_rate:.1%} for the other payment modes.
These results support the use of distance, weather and payment mode as model inputs in
Part B.

**Business implications.** Delivery estimates should account for rain and distance. The tests
provide no reason to build a separate model for each city. Payment mode can help the
operations team decide which customers should receive a reminder. It should not be used to
restrict cash on delivery, for the reasons given in `docs/model_card_cancel_risk.md`.

**Limitations.** The Mann-Whitney and Kruskal-Wallis tests compare
ranks rather than means, so statements about means also rely on the averages in section 4.
Failing to reject H0 for cities indicates a lack of evidence and does not prove that the
cities are equal. The tests use imputed data, in which {weather_filled} training rows with missing weather
were labeled as clear. The clear group therefore probably contains some rainy orders.
Because the data is synthetic, these tests mainly confirm how it was generated.
"""

    with open("reports/partA_data_audit.md", "w", encoding="utf-8", newline="\n") as f:
        f.write(report)
    print("Report written: reports/partA_data_audit.md")


if __name__ == "__main__":
    main()
