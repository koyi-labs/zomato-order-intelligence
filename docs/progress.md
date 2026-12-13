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
| 1 | Python 3.12 environment and dependencies | BLOCKED (needs Python 3.12 install approval) |
| 2 | Part A verification | not started |
| 3 | Part B verification | not started |
| 4 | Part C verification | not started |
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
