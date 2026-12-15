# Project guide for Claude sessions

Zomato Order Intelligence: an academic capstone, 100 marks, all data synthetic.
Deadline: 20 December 2026, 11:59 PM IST. Submission target: 18 December.

## Where things are

- Work only in `D:\zomato-order-intelligence`, using its `.venv` (Python 3.12).
- Do not use `D:\zomato-order-intelligence-main`; it is an old ZIP extraction.
- Remote: `koyi-labs/zomato-order-intelligence` (public).
- Development branch: `capstone/claude-implementation`. Graded branch: `main`.
- The official assignment, `official_capstone_assignment.md`, is in the owner's
  Downloads folder. It is the authority on every requirement and is never
  committed.

## Resuming

1. Run `git status -sb` and `git log --oneline -10`.
2. Read `docs/progress.md` for the checkpoint and the remaining tasks.
3. Read the latest sections of `docs/verification_log.md` for evidence.
4. Continue from the first open task. Do not repeat verified work.

Run scripts from the root: `PYTHONPATH=. .venv/Scripts/python.exe scripts/<name>.py`.

## Rules

- Ask before merging to `main`, replacing a saved model, or starting Docker, WSL
  or Ubuntu. Starting Ubuntu also starts the owner's lab containers.
- Do not modify `data/generate_data.py`, the committed datasets, the saved
  pipelines or past rows of the experiment log.
- Never invent results, human ratings or commit dates. Never rewrite history.
- Do not tune on the test set or the 16 golden questions.
- Load ChromaDB before scikit-learn (`src/runtime.py`), or the process crashes.
- Put temporary output in `logs/`, which is ignored by Git.
- Keep the repository text-only: no images, diagrams, badges or notebooks.
- Keep each document short, in plain language, with no duplicated content.
