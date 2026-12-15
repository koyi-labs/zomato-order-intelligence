# Project progress

Current checkpoint and remaining work. Evidence is in `docs/verification_log.md`;
working rules are in `CLAUDE.md`.

- Deadline: 20 December 2026, 11:59 PM IST. Submission target: 18 December.
- Marks: A 10, B 42, C 12, D 20, E 16.
- Commit days so far: 7, 8, 13, 14 and 15 December (5 of the 8 required).

## Status at 15 December 2026

| Area | Status |
| --- | --- |
| Parts A, B and C | done |
| Part D code: triage, retrieval, guardrails, out-of-scope check | done |
| Part D judge, guardrail tests and report | done |
| Part E API, gates, monitoring, drift | done |
| Part E fairness, privacy, oversight, model cards, decisions | done |
| Dockerfile and .dockerignore | written, image not built |
| Rubric matrix and README | done |

## Remaining, in order

1. Human accuracy ratings for the 8 answers in `docs/human_eval_pack.json`
   (owner), then run `scripts/partD_judge.py` and add the agreement figures to the
   Part D report.
2. Docker build, run and `/health` call (owner's approval needed to start Ubuntu).
3. Fresh-clone reproduction.
4. Scientific experiments and operational scenarios.
5. Independent review, then merge to `main` with the owner's approval.

Commits are still needed on three more days between 16 and 20 December.

## Decisions waiting for the owner

- Whether to replace the cancellation model with the version without `city`
  (selection ratio 0.9209 instead of 0.6959; see the Part E report).
