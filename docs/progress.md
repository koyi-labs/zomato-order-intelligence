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
| Part D judge prompt `prompts/judge_rubric.txt` | open |
| Part D report, still showing the older stub results | open |
| Part E API, gates, monitoring, drift | done |
| Part E fairness, privacy, oversight, model cards, decisions | done |
| Dockerfile and .dockerignore | written, image not built |

## Remaining, in order

1. Judge rubric prompt and regenerated Part D report.
2. Human accuracy ratings for the 8 answers in `docs/human_eval_pack.json`
   (owner), then the agreement figures against the judge.
3. Rubric compliance matrix, `docs/rubric_compliance.md`.
4. Docker build, run and `/health` call (owner's approval needed to start Ubuntu).
5. README with current results and reproduction commands.
6. Fresh-clone reproduction.
7. Scientific experiments and operational scenarios.
8. Independent review, then merge to `main` with the owner's approval.

## Decisions waiting for the owner

- Whether to replace the cancellation model with the version without `city`
  (selection ratio 0.9209 instead of 0.6959; see the Part E report).
