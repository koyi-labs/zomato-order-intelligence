# Verification log

Actual commands and actual output. Nothing in this file is transcribed from a
report; every figure was produced by the run described next to it.

Environment for all runs: `.venv` (CPython 3.12.16), repository root as the
working directory, `PYTHONPATH=.`.

## Phase 2 - Part A reproduction (13 December 2026)

### Method

Part A writes `data/train.csv`, `data/test.csv`, `data/train_imputed.csv`,
`data/test_imputed.csv` and `reports/partA_data_audit.md` to paths relative to
the working directory. Re-running it in the repository would overwrite the
canonical split that every Part B and Part C result depends on. It was therefore
run in an isolated workspace containing only the three raw inputs it consumes
(`orders.csv`, `restaurants.csv`, `customers.csv`) plus `src/` and the script,
so the train/test files had to be regenerated rather than read:

```
scratchpad/repro_partA/
  data/{orders,restaurants,customers}.csv
  src/*.py
  scripts/partA_clean_and_audit.py
cd scratchpad/repro_partA && PYTHONPATH=. python scripts/partA_clean_and_audit.py
```

### Defects found and corrected

**Defect A-1: the Part A report could not be written on Windows.** The first run
aborted at the final step:

```
File "scripts/partA_clean_and_audit.py", line 480, in main
    f.write(report)
UnicodeEncodeError: 'charmap' codec can't encode character '→'
    in position 747: character maps to <undefined>
```

Cause: `open(path, "w")` uses the platform default encoding, which is cp1252 on
this machine, and the report contains `->` arrows written as U+2192. The project
was developed on Linux (`requirements.txt` line 1), where the default is UTF-8,
so the defect never surfaced there. All data files had already been written, so
only the report was lost. Fix: every text write now passes `encoding="utf-8"`.

**Defect A-2: regenerated data did not match the recorded `data_version`.** After
A-1 was fixed, the four CSVs were content-identical to the canonical files but
not byte-identical:

```
train.csv  regenerated 6562cc15...  canonical 00e17bb4...
content identical once CRLF is normalised: yes (all four files)
regenerated CR count 9569, canonical CR count 0
```

Cause: `to_csv` writes through Python text mode, which translates `\n` to `\r\n`
on Windows. The regenerated hash `6562cc15...` is exactly the hash the clone
produced before the Phase 0 line-ending fix, which independently confirms the
cause. This matters because `scripts/partB_eta.py` records
`sha256(data/train.csv)` as the `data_version` in every experiment-log row; a
Windows re-run would log `6562cc15...` against 14 existing rows that record
`00e17bb4...`, silently breaking experiment tracking. Fix: `to_csv` calls pass
`lineterminator="\n"` and text writes pass `newline="\n"`, so output is
byte-identical on every platform.

Neither fix changes a single computed value. 24 call sites were corrected across
`data/generate_data.py` and five scripts.

### Result after the fixes

```
exit 0 - no crash

data/train.csv                     IDENTICAL
data/test.csv                      IDENTICAL
data/train_imputed.csv             IDENTICAL
data/test_imputed.csv              IDENTICAL
reports/partA_data_audit.md        IDENTICAL

==> PART A REPRODUCES BIT-FOR-BIT ON WINDOWS

data_version regenerated: 00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d
data_version logged     : 00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d
```

Audit figures from this run, matching the committed report exactly:

```
Raw rows: 12400
Cleaned rows: 11960
  Raw: rows=12400, missing_cells=1245
  1. Remove exact duplicates: rows=12000, missing_cells=1200
  2. Standardise strings: rows=12000, missing_cells=1440
  3. Correct types: rows=12000, missing_cells=1440
  4. Remove impossible values: rows=11960, missing_cells=1437
Train rows: 9568 | Test rows: 2392
Train cancel rate: 0.0654 | Test cancel rate: 0.0656
Outliers flagged, train: 124, test: 30
Missing cells after imputation, train: 0, test: 0
Merge left_only, restaurant: 0, customer: 0
NumPy vs pandas max abs difference: 1.07e-13
Test 1 Mann-Whitney U stat=91352.0000 p=1.73e-13
Test 2 Kruskal-Wallis stat=2.9936 p=0.5589
Test 3 chi-square stat=182.2249 dof=3 p=2.917e-39
Test 4 mean ETA 53.9166, 95% CI (53.6249, 54.2083)
```

### Required cleaning operations, verified in code and by execution

| Operation | Implementation | Verified |
| --- | --- | --- |
| Duplicate removal | `cleaning.py:71` `drop_duplicates(keep="first")` | 12,400 -> 12,000 |
| String normalisation | `cleaning.py:75-78` strip, title case | `assert_cleaned` city set |
| Bangalore -> Bengaluru | `cleaning.py:76` explicit replace | city set == 5 expected |
| Literal `NA` weather | `cleaning.py:79` text `NA` -> `np.nan` | missing cells 1200 -> 1440 |
| Date parsing, two formats | `cleaning.py:32` `_parse_order_ts`, explicit format per layout | all `order_ts` parsed, range asserted |
| Currency conversion | `cleaning.py:82-89` strips `INR` and thousands commas, casts float | dtype asserted numeric |
| Impossible values | `cleaning.py:94` `items != 0`, `distance_km >= 0` | 12,000 -> 11,960 |
| Data-type validation | `cleaning.py:100` `assert_cleaned`, 8 assertions | run passes |
| Merge validation | `partA:89-95` indicator counts | `left_only` 0 and 0 |
| Train-only outlier fences | `cleaning.py:122` IQR from train only | train 124, test 30 |
| Train-only imputation | `cleaning.py:146` medians and mode from train only | 0 missing after |
| Reproducible split | `partA:70` stratified on `cancelled`, seed 42 | 9,568 / 2,392 |
| NumPy vs pandas check | `partA` manual moments against pandas | 1.07e-13 |
| Missing-value audit per stage | `cleaning.py:59` `record()` per step | 5-row audit table |

**No preprocessing leakage:** outlier fences and imputation statistics are
computed inside `flag_outliers(train, test)` and `impute_train_test(train, test)`
from the training frame only, and applied to both. Confirmed by reading the
implementation and by the run's `Missing cells after imputation` line.

**Outstanding for Part A:** whether the four hypothesis tests chosen are the
tests the brief requires is BLOCKED pending the assignment document.
