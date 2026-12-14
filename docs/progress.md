# Project progress log

Persistent state for the capstone implementation. Written so that work can
resume correctly in a new session without restarting anything.

- Working repository: `D:/zomato-order-intelligence` (git clone of origin/main)
- Development branch: `capstone/claude-implementation` (never develop on `main`)
- Read-only reference copy: `D:/zomato-order-intelligence-main/zomato-order-intelligence-main`
  (extracted GitHub ZIP, kept unchanged as a backup; confirmed a strict subset
  of the clone, so nothing needs to be copied out of it)
- Deadline: 20 December 2026. Marks: A 10, B 42, C 12, D 20, E 16.

## Phase status

| Phase | Scope | Status |
| --- | --- | --- |
| 0 | Repository recovery and protection | DONE |
| 1 | Python 3.12 environment and dependencies | DONE (3.12.16 via uv, no admin needed) |
| 2 | Part A verification | DONE - reproduces bit-for-bit; 2 defects fixed |
| 3 | Part B verification | DONE - serving contract, neural challenger, narrative defect fixed |
| 4 | Part C verification | DONE - report reproduces byte-identical |
| 5 | Part D completion (D1-D9) | not started (D1-D3 partially exist) |
| 6 | Part E FastAPI | not started |
| 7 | Docker | not started |
| 8 | MLOps gates and monitoring | not started |
| 9 | Drift, fairness, privacy, model cards | not started |
| 10 | Documentation | not started |
| 11 | Automated tests and clean reproduction | not started |
| 12 | GitHub submission compliance | not started |
| 13 | Final requirements audit | not started |

## Phase 0 record (complete)

1. Cloned `https://github.com/koyi-labs/zomato-order-intelligence.git` into
   `D:/zomato-order-intelligence`. Destination did not previously exist.
2. Verified: remote `origin`, branch `main`, clean working tree, 13 commits,
   3 distinct author days (2026-12-07, 2026-12-08, 2026-12-13).
3. **Defect found and fixed:** the machine has global `core.autocrlf=true`, so
   the clone checked out every text file with CRLF. `data/train.csv` hashed to
   `6562cc15...` instead of the `data_version` `00e17bb4...` recorded in all 14
   experiment-log rows, which would have corrupted experiment tracking on the
   next Part B run. Fixed with repo-local `core.autocrlf=false`, `core.eol=lf`
   and a renormalising `git reset --hard HEAD`. No history was changed.
   `data/train.csv` now hashes to `00e17bb4...` as recorded.
4. Compared the ZIP archive against the clone by SHA-256: 37 identical,
   2 differ (`README.md`, `reports/partD_support_assistant.md` - both updated by
   the two newest commits), 8 clone-only (Part D blocks 2 and 3), and
   **0 archive-only**. The archive adds nothing the clone lacks.
5. Created branch `capstone/claude-implementation` from `7505851`.
6. Wrote `docs/baseline_inventory.md` (paths, sizes, SHA-256 for all data,
   models, reports, prompts, experiment log).
7. Set repo-local commit identity to `Srinath Koyi <srinathkoyi5@gmail.com>` to
   match the existing 13 commits (global config is a different identity,
   `Sree201 <sreesirinath4@gmail.com>`, which would have introduced a third
   author into the history). Override this if the submission expects otherwise.

## Open blockers

1. **Assignment brief not provided.** Cannot finalise the requirements matrix or
   verify mandatory techniques, exact endpoint contracts, exact refusal strings
   or free-path permissions. Requested from the user.
2. **Python 3.12 not installed** (only 3.13.0 present). numpy 1.26.4,
   pandas 2.1.4, scipy 1.11.4 and scikit-learn 1.3.2 have no cp313 wheels, so
   nothing in the repo can execute yet. Installing Python 3.12 is a system-wide
   software install; approval requested.
3. **Commit-day requirement.** 3 distinct days exist; the rule discussed is at
   least 8 distinct days within 1-20 December 2026. Only 14-20 December remain
   (7 days), so the maximum legitimately reachable total is 10. Work must be
   committed across at least 5 of the remaining 7 days. Nothing can be
   backdated; this constrains scheduling, not scope.

## Phase 1 record (complete)

CPython 3.12.16 installed with `uv` into the user profile; no administrator
access needed and the existing 3.13 install is untouched. `.venv` created in the
repository root. Nine pinned libraries installed exactly as pinned;
`shap==0.54.1` installed with `--no-deps` to avoid pulling numpy 2.x, which
would invalidate the saved scikit-learn 1.3.2 pickles. SHAP TreeExplainer
additivity verified at 2.79e-07 against the project's 1e-4 tolerance. All three
saved artifacts load and reproduce their reported metrics from live predictions
(ETA RMSE 4.9176 / MAE 3.5317 / R2 0.8888; cancellation cost INR 5280.10 per
1,000 at threshold 0.10). See `docs/environment.md`.

**Still open from Phase 1:** the `--no-deps` install is a development workaround.
A reproducible single-command install is required and is tracked as Stage 2.

## Phase 2 record (complete)

Part A executed in an isolated workspace and now reproduces **bit-for-bit**,
including the report. Two genuine Windows portability defects were found by
running the code and corrected (UnicodeEncodeError on report write; CRLF in
`to_csv` output changing the `data_version` hash). Neither changes any computed
value. Full evidence in `docs/verification_log.md`.

## Phase 3 record (complete)

Part B verified by execution, not inspection. Serving contract confirmed sound
(training-derived frequency counts frozen in the artifact; single-row equals
batch to 7.11e-15; unseen ids degrade safely). The section 15 narrative defect
was corrected and the corrected text regenerated from a real isolated run, which
also proved the improvement script does not touch the log or model on a STAY
outcome. Neural challenger reproduced (best epoch 13, reload check exactly 0.0,
MLP genuinely loses at 2.4x the cost). Full evidence in
`docs/verification_log.md`.

**Known non-blocking variances, recorded not hidden:** tuned XGBoost challenger
val RMSE 4.9125 here against 4.9094 committed; neural validation PR-AUC 0.3070
here against 0.3071 committed. Both are cross-platform float reduction-order
effects and neither changes any conclusion. Committed figures were not
overwritten.

## Open blockers (updated)

1. **Assignment brief** still not provided. Items now explicitly BLOCKED:
   whether the four Part A hypothesis tests are the required ones; whether every
   sampled hyperparameter configuration must be an experiment-log row; exact
   Part D refusal string; exact Part E endpoint contracts; whether the few-shot
   prompt must carry exactly 6 examples (current code has 12).
2. **GitHub push authentication.** The stored credential authenticates GitHub
   account `sree201`, which has no write access to `koyi-labs/zomato-order-intelligence`:
   `remote: Permission to koyi-labs/zomato-order-intelligence.git denied to sree201`
   (HTTP 403 on a dry-run push). Local commits are unaffected; pushing needs the
   user to either grant `sree201` write access or authenticate the account that
   has it. No credentials were printed or requested.
3. **Commit-day requirement** unchanged: 3 distinct days so far, 14-20 December
   remain, so work must be committed across at least 5 of the 7 remaining days.
