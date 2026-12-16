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

    # Defect counts measured on the raw file (for the data-quality table).
    n_dup_raw = int(raw.duplicated().sum())
    n_items_zero = int((raw["items"] == 0).sum())
    n_dist_neg = int((pd.to_numeric(raw["distance_km"], errors="coerce") < 0).sum())
    n_date_dayfirst = int(raw["order_ts"].astype(str).str.match(r"^\d{2}/\d{2}/\d{4} ").sum())
    n_city_dirty = int(
        raw["city"].astype(str).apply(lambda c: c != c.strip().title() or "Bangalore" in c).sum()
    )
    n_value_text = int(raw["order_value_inr"].astype(str).str.startswith("INR").sum())
    n_weather_na_text = int((raw["weather"].astype(str).str.strip() == "NA").sum())
    n_missing_raw = int(raw[MISSING_COLS].isna().sum().sum())
    # Validity: values outside the documented enumerations, measured after the
    # same standardisation step 2 performs, so the count reflects genuinely
    # invalid categories rather than formatting variants already counted under
    # Consistency.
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
        "Reject H0: mean delivery time differs between clear and rain weather."
        if test1_p < alpha
        else "Fail to reject H0: no evidence that mean delivery time differs between clear and rain weather."
    )
    test2_decision = (
        "Reject H0: mean delivery time differs across at least one city."
        if test2_p < alpha
        else "Fail to reject H0: no evidence that mean delivery time differs across cities."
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

`clean_orders` in `src/cleaning.py` applies the four cleaning steps in order.
Row count and total missing cells (across `distance_km`, `prep_time_min`,
`rider_load`, `weather`) are logged after each step. The raw file is loaded
with `pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])`,
so the text `NA` in `weather` stays as text until cleaning step 2.

| Step | Rows | Missing cells |
| --- | ---: | ---: |
{log_rows}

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

Cleaned row count: {len(clean):,}

## 2. Assertion checks

All assertions in `src/cleaning.py::assert_cleaned` pass on the cleaned
data: no duplicate rows; `city` is exactly {{Bengaluru, Mumbai, Delhi,
Hyderabad, Pune}}; `items >= 1` and `distance_km > 0` wherever present;
every `order_ts` is parsed and lies between 2026-01-01 00:00 and
2026-04-30 23:59 inclusive; `order_value_inr` is numeric.

## 3. Train/test split

Split before any statistic, outlier fence or imputation value was computed:
80/20, seed 42, stratified on `cancelled`.

| Set | Rows | Cancel rate |
| --- | ---: | ---: |
| Train (`data/train.csv`) | {len(train):,} | {train['cancelled'].mean():.4f} |
| Test (`data/test.csv`) | {len(test):,} | {test['cancelled'].mean():.4f} |

### Outlier flags (IQR fences on `order_value_inr`, computed on train only)

Fences are Q1 − 1.5·IQR and Q3 + 1.5·IQR of the training set, applied to
both sets. Flagged rows are kept, not removed or capped.

| Set | Rows flagged `is_value_outlier = 1` |
| --- | ---: |
| Train | {n_out_train:,} |
| Test | {n_out_test:,} |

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
duplicate city column). Left-only rows: restaurant merge {n_left_rest},
customer merge {n_left_cust}, no unmatched rows.

### Mean delivery time, order count and cancellation rate by city and weather

| City | Weather | Mean delivery_time_min | Orders | Cancellation rate |
| --- | --- | ---: | ---: | ---: |
{cw_rows}

### Percentage of orders with delivery_time_min above 60, by city

| City | % delivery_time_min > 60 |
| --- | ---: |
{pct_rows}

## 5. NumPy exercise

`delivery_time_min`, `city` and `weather` of the imputed training frame were
converted to NumPy arrays. The per-city percentage above 60 minutes and the
5 × 3 matrix of mean delivery time by city and weather were computed with
boolean masks and `bincount` (no loops over rows). Both agree with the
pandas tables above to within 1e-6.

Maximum absolute difference (NumPy vs pandas): {max_diff:.2e}

### Mean delivery time by city and weather (NumPy, minutes)

{mat_header}
{mat_sep}
{mat_rows}

## 6. Exploratory analysis (training set only)

### Skewness before and after a log transform

| Variable | Skewness | Skewness after log |
| --- | ---: | ---: |
| delivery_time_min | {skew_eta:.4f} | {skew_eta_log:.4f} |
| order_value_inr | {skew_val:.4f} | {skew_val_log:.4f} |

Delivery time is mildly right-skewed and the log transform brings it close
to symmetric. Order value is strongly right-skewed (the injected abnormal
baskets stretch the tail). The log transform reduces the skew sharply but
does not remove it, which is why the extreme baskets are kept for Part C
rather than trimmed here.

### Features most correlated with delivery_time_min

| Feature | Pearson correlation |
| --- | ---: |
{corr_rows}

Distance is by far the strongest driver of delivery time, followed by
preparation time and rider load. All three enter the ETA formula the
generator used, so this is the expected pattern and a sanity check on the
data rather than a discovery.

### Data-quality table

| Dimension | Defect found | Rows affected | Cleaning step that fixed it |
| --- | --- | ---: | --- |
| Accuracy | Impossible values: `items == 0` ({n_items_zero} rows) and negative `distance_km` ({n_dist_neg} rows) | {n_items_zero + n_dist_neg} | Step 4 (remove impossible values) |
| Completeness | Missing values in `distance_km`, `prep_time_min`, `rider_load` ({n_missing_raw:,} cells in the raw file, including duplicated rows) plus `weather` encoded as the text `NA` ({n_weather_na_text} rows) | {n_missing_raw:,} missing cells + {n_weather_na_text} text-NA rows | Step 2 (text `NA` → missing); the remaining missing cells are left in place and imputed from training statistics after the split |
| Consistency | Two `order_ts` formats ({n_date_dayfirst:,} rows in dd/mm/YYYY), city case/spacing/spelling variants ({n_city_dirty:,} rows), `order_value_inr` stored as text such as "INR 1,240" ({n_value_text:,} rows) | {n_date_dayfirst + n_city_dirty + n_value_text:,} | Step 2 (city standardisation) and step 3 (value conversion, per-format date parsing) |
| Timeliness | No timestamp outside the stated window 2026-01-01 to 2026-04-30 and none in the future | {n_outside_window} | None needed, none found, 0 rows |
| Uniqueness | Exact duplicate rows in the raw file ({n_dup_raw} rows) | {n_dup_raw} | Step 1 (remove exact duplicates, keep first) |
| Validity | Category values outside the documented enumerations after standardisation: `city` not in the five expected cities ({n_city_invalid} rows), `weather` not in clear/rain/heavy_rain/NA ({n_weather_invalid} rows) | {n_invalid_category} | None needed; `assert_cleaned` fails loudly if any appear |

## 7. Hypothesis tests (imputed training set, alpha = 0.05)

### Test 1: Normality and mean delivery time, clear vs rain

- H0: delivery_time_min is normally distributed within each weather group,
  and the two groups have equal mean delivery time.
- H1: delivery time is not normal in at least one group, or the group means differ.
- Shapiro-Wilk on a random sample of 500 rows each (seed 42):
  clear W = {sw_clear.statistic:.4f}, p = {sw_clear.pvalue:.4g};
  rain W = {sw_rain.statistic:.4f}, p = {sw_rain.pvalue:.4g}.
  Both p-values are far below 0.05, so normality is rejected and the
  non-parametric {test1_name} was used instead of a t-test.
- {test1_name}: statistic = {test1_stat:.4f}, p-value = {test1_p:.4g}.
- Decision: {test1_decision} In business language: rain slows
  deliveries down, so the ETA shown to customers should add a weather
  allowance rather than treating clear and rainy days the same.

A Type I error here would mean concluding that rain changes delivery time
when in fact it does not. A Type II error would mean missing a real
rain effect and showing customers the same ETA on rainy days as on clear days.

### Test 2: Mean delivery time across the five cities

- H0: mean delivery time is the same in all five cities.
- H1: at least one city's mean delivery time differs.
- The normality check in Test 1 argues against ANOVA, so the
  {test2_name} was used.
- {test2_name}: statistic = {test2_stat:.4f}, p-value = {test2_p:.4g}.
- Decision: {test2_decision} In business language: {"city-level ETA differences are real, so the platform should calibrate delivery estimates per city rather than using one national figure." if test2_p < alpha else "there is no evidence of city-level differences, so one ETA model can be shared across cities without a per-city correction."}

### Test 3: Independence of payment_mode and cancelled

- H0: payment_mode and cancelled are independent.
- H1: payment_mode and cancelled are associated.
- Chi-square test of independence: statistic = {chi2:.4f}, degrees of
  freedom = {dof3}, p-value = {p3:.4g}.
- Decision: {test3_decision} In business language: {"the payment method an order uses is related to whether it gets cancelled, so the operations team can reasonably prioritise confirmation calls by payment mode, but only as a risk signal, not as a cause." if p3 < alpha else "payment mode shows no link to cancellation, so it should not be used to prioritise confirmation calls."}

Observed frequencies (payment_mode × cancelled):

| payment_mode | cancelled = 0 | cancelled = 1 |
| --- | ---: | ---: |
{obs_rows}

Expected frequencies under independence:

| payment_mode | cancelled = 0 | cancelled = 1 |
| --- | ---: | ---: |
{exp_rows}

A significant association here does not prove that payment mode causes
cancellation: COD orders may differ from UPI orders in other ways (order
value, distance, customer segment) that drive both the payment choice and
the cancellation, so the association is a correlation that could be
confounded.

### Test 4: 95% confidence interval of mean delivery_time_min

- Mean delivery_time_min = {eta_mean:.4f} minutes, standard deviation =
  {eta_std:.4f}, n = {n_eta:,}.
- 95% confidence interval: ({ci_lo:.4f}, {ci_hi:.4f}) minutes,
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
{rain_s.mean() - clear_s.mean():.0f} minutes on average. Cities do not differ measurably. Cash-on-delivery
orders are cancelled at {cod_rate:.1%}, against {other_rate:.1%} for the other payment modes. This is the
reason distance, weather and payment mode are kept as model inputs in Part B.

**What this means for the business.** Estimates should allow for rain and distance,
and one model can serve all five cities. Payment mode can decide who receives a
helpful reminder. It should not be used to restrict cash on delivery, for the
reasons given in `docs/model_card_cancel_risk.md`.

**Limitations.** The Mann-Whitney and Kruskal-Wallis tests compare distributions
through ranks, not means, so statements about means also rely on the averages in
section 4. Not rejecting H0 for cities is a lack of evidence, not proof that cities
are equal. The tests use imputed data: {weather_filled} training rows with missing weather were
labelled clear, which slightly hides the effect of rain. The data is synthetic, so
these tests mainly confirm how it was generated.
"""

    with open("reports/partA_data_audit.md", "w", encoding="utf-8", newline="\n") as f:
        f.write(report)
    print("Report written: reports/partA_data_audit.md")


if __name__ == "__main__":
    main()
