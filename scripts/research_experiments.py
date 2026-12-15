"""Supplementary experiments. None of them changes a served model or setting.

Run from the repository root (the policy index must exist):
    PYTHONPATH=. python scripts/research_experiments.py

Each experiment states its decision rule in RULES. The rules for E2 to E4 were
written before their results were seen. E1 follows up the Part E fairness finding,
so its main result was already known. Choices use training or development data;
the test set and the golden questions only report. One row per result goes to experiments/research_log.csv,
which is rewritten on every run.
"""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.runtime import preload                               # noqa: E402

preload(with_model=True)

import joblib                                                 # noqa: E402
import numpy as np                                            # noqa: E402
import pandas as pd                                           # noqa: E402
from sklearn.base import clone                                # noqa: E402
from sklearn.metrics import average_precision_score           # noqa: E402
from sklearn.model_selection import (                         # noqa: E402
    KFold, StratifiedKFold, cross_val_predict,
)

from src.relevance import find_doc_id, rerank                 # noqa: E402
from src.retrieval import load_corpus, retrieve               # noqa: E402

SEED, THRESHOLD = 42, 0.10
CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]
GRID = [round(0.05 + 0.01 * i, 2) for i in range(91)]
RULES = {
    "E1": "Recommend removing city if the selection ratio on out-of-fold "
          "training predictions reaches 0.80 and mean PR-AUC over 25 folds "
          "falls by no more than 0.005.",
    "E2": "Prefer the band-specific interval if its worst band covers closer to "
          "90 percent than the single-width interval does.",
    "E3": "Call the 0.10 threshold robust if keeping it costs under 5 percent "
          "more than re-tuning, for every cost pair tried.",
    "E4": "Recommend the ordering with the most correct first documents on the "
          "development questions; keep the current one on a tie.",
}
LOG = []


def record(exp, variant, metric, value):
    LOG.append([exp, variant, metric, round(float(value), 4)])


def cost(y, flag, miss=120, false_flag=15):
    return (miss * (~flag & (y == 1)).sum()
            + false_flag * (flag & (y == 0)).sum()) / len(y) * 1000


def ratio(flag, city):
    rates = [flag[city == c].mean() for c in CITIES]
    return min(rates) / max(rates)


def city_exclusion(train, test, model):
    print(f"## E1. Remove city from the cancellation model\nRule: {RULES['E1']}\n")
    y, yt = train["cancelled"].to_numpy(), test["cancelled"].to_numpy()
    sets = {"with city (served)": (train, test),
            "without city": (train.assign(city="Bengaluru"),
                             test.assign(city="Bengaluru"))}
    city, tcity = train["city"].to_numpy(), test["city"].to_numpy()
    ap, out, flags = {}, {}, {}
    for name, (tr, te) in sets.items():
        scores = []
        for repeat in range(5):
            folds = StratifiedKFold(5, shuffle=True, random_state=SEED + repeat)
            oof = cross_val_predict(clone(model), tr, y, cv=folds,
                                    method="predict_proba")[:, 1]
            if repeat == 0:
                first = oof
            scores += [average_precision_score(y[i], oof[i])
                       for _, i in folds.split(tr, y)]
        p = clone(model).fit(tr, y).predict_proba(te)[:, 1]
        ap[name], flags[name] = np.array(scores), p >= THRESHOLD
        out[name] = {
            "mean PR-AUC, 25 folds": ap[name].mean(),
            "training selection ratio": ratio(first >= THRESHOLD, city),
            "training cost per 1,000": cost(y, first >= THRESHOLD),
            "test PR-AUC": average_precision_score(yt, p),
            "test recall": flags[name][yt == 1].mean(),
            "test precision": yt[flags[name]].mean(),
            "test cost per 1,000": cost(yt, flags[name]),
            "test selection ratio": ratio(flags[name], tcity),
        }
    a, b = sets
    print(f"| measure | {a} | {b} |\n| --- | ---: | ---: |")
    for m in out[a]:
        print(f"| {m} | {out[a][m]:.4f} | {out[b][m]:.4f} |")
        record("E1", a, m, out[a][m])
        record("E1", b, m, out[b][m])
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(2000):
        i = rng.integers(0, len(yt), len(yt))
        boot.append([ratio(flags[a][i], tcity[i]), ratio(flags[b][i], tcity[i]),
                     cost(yt[i], flags[b][i]) - cost(yt[i], flags[a][i])])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    print("\n95 percent bootstrap intervals on the test set (2,000 resamples)")
    for j, name in enumerate((f"selection ratio, {a}", f"selection ratio, {b}",
                              "cost change per 1,000")):
        print(f"- {name}: {lo[j]:.4f} to {hi[j]:.4f}")
        record("E1", name, "ci low", lo[j])
        record("E1", name, "ci high", hi[j])
    diff = ap[b] - ap[a]
    print(f"- PR-AUC change over folds: mean {diff.mean():+.4f}, "
          f"better in {(diff > 0).sum()} of {len(diff)} folds")
    ok = out[b]["training selection ratio"] >= 0.80 and diff.mean() >= -0.005
    print(f"\nRule met: {'yes' if ok else 'no'}. The served model is unchanged.\n")


def eta_intervals(train, test, model):
    print(f"## E2. Delivery windows with 90 percent coverage\nRule: {RULES['E2']}\n")
    y = train["delivery_time_min"].to_numpy()
    oof = cross_val_predict(clone(model), train, y,
                            cv=KFold(5, shuffle=True, random_state=SEED))
    err = np.abs(y - oof)
    terr = np.abs(test["delivery_time_min"].to_numpy() - model.predict(test))

    def bands(df):
        b = pd.cut(df["distance_km"], [-np.inf, 3, 7, np.inf],
                   labels=["short", "medium", "long"]).astype(object)
        return b.fillna("missing").to_numpy()

    def width(e):              # conformal quantile with the finite-sample step
        k = min(len(e), int(np.ceil(0.9 * (len(e) + 1))))
        return np.sort(e)[k - 1]

    trb, teb = bands(train), bands(test)
    single = width(err)
    worst = [0, 0]
    print("| distance | test orders | single window | coverage | own window | "
          "coverage |\n| --- | ---: | ---: | ---: | ---: | ---: |")
    hit = []
    for b in ("short", "medium", "long", "missing"):
        own, e = width(err[trb == b]), terr[teb == b]
        c1, c2 = (e <= single).mean(), (e <= own).mean()
        worst = [max(worst[0], abs(c1 - 0.9)), max(worst[1], abs(c2 - 0.9))]
        hit += list(e <= own)
        print(f"| {b} | {len(e)} | +/- {single:.1f} min | {c1:.4f} | "
              f"+/- {own:.1f} min | {c2:.4f} |")
        record("E2", f"single, {b}", "coverage", c1)
        record("E2", f"own, {b}", "coverage", c2)
        record("E2", f"own, {b}", "half width min", own)
    print(f"| all | {len(terr)} | | {(terr <= single).mean():.4f} | | "
          f"{np.mean(hit):.4f} |")
    print(f"\nRule met: {'yes' if worst[1] < worst[0] else 'no'}. Largest gap "
          f"from 90 percent: single {worst[0]:.4f}, own {worst[1]:.4f}.\n")


def cost_sensitivity(train, test, model):
    print(f"## E3. What if the business costs are wrong?\nRule: {RULES['E3']}\n")
    y, yt = train["cancelled"].to_numpy(), test["cancelled"].to_numpy()
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(clone(model), train, y, cv=folds,
                            method="predict_proba")[:, 1]
    p = model.predict_proba(test)[:, 1]
    print("| missed INR | false flag INR | re-tuned threshold | test cost at 0.10 "
          "| test cost re-tuned | extra cost of keeping 0.10 |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: |")
    worst = -1.0
    for miss in (60, 120, 240):
        for false_flag in (10, 15, 30):
            t = min(GRID, key=lambda g: cost(y, oof >= g, miss, false_flag))
            keep = cost(yt, p >= THRESHOLD, miss, false_flag)
            tuned = cost(yt, p >= t, miss, false_flag)
            extra = keep / tuned - 1
            worst = max(worst, extra)
            print(f"| {miss} | {false_flag} | {t:.2f} | {keep:.0f} | {tuned:.0f} "
                  f"| {extra:+.1%} |")
            record("E3", f"miss {miss}, flag {false_flag}", "threshold", t)
            record("E3", f"miss {miss}, flag {false_flag}", "extra share", extra)
    print(f"\nRule met: {'yes' if worst < 0.05 else 'no'}. "
          f"Largest extra cost {worst:+.1%}.\n")


def first_document():
    print(f"## E4. Choosing the first policy\nRule: {RULES['E4']}\n")
    docs = load_corpus()
    read = lambda f: json.loads((ROOT / "data" / f).read_text(encoding="utf-8"))
    sets = {"development": read("dev_questions.json")["in_domain"],
            "golden": read("golden_set.json")}

    def orders(q):
        pool = retrieve(q, k=10, docs=docs)
        ids = [d["doc_id"] for d in pool]
        cross = [d["doc_id"] for d in rerank(q, pool)[0]]
        fused = sorted(ids, key=lambda i: -(1 / (60 + ids.index(i) + 1)
                                            + 1 / (60 + cross.index(i) + 1)))
        return {"cross-encoder order (served)": cross, "hybrid order": ids,
                "both, fused": fused}

    names = ["cross-encoder order (served)", "hybrid order", "both, fused"]
    right = {n: {} for n in names}
    for s, items in sets.items():
        for n in names:
            right[n][s] = 0
        for it in items:
            quoted = find_doc_id(it["question"])
            ranked = orders(it["question"])
            for n in names:
                first = quoted or ranked[n][0]
                right[n][s] += first == it["expected_doc_id"]
    sizes = {s: len(v) for s, v in sets.items()}
    print(f"| ordering | development ({sizes['development']}) | golden "
          f"({sizes['golden']}) |\n| --- | ---: | ---: |")
    for n in names:
        print(f"| {n} | {right[n]['development']} | {right[n]['golden']} |")
        for s in sets:
            record("E4", n, f"{s} correct first", right[n][s])
    best = max(names, key=lambda n: right[n]["development"])
    print(f"\nChosen on development questions: {best}.")


def main():
    train, test = (pd.read_csv(ROOT / "data" / f"{n}.csv",
                               parse_dates=["order_ts"]) for n in ("train", "test"))
    cancel = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
    eta = joblib.load(ROOT / "models" / "eta_pipeline.joblib")
    city_exclusion(train, test, cancel)
    eta_intervals(train, test, eta)
    cost_sensitivity(train, test, cancel)
    first_document()
    with open(ROOT / "experiments" / "research_log.csv", "w", newline="",
              encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["experiment", "variant", "metric", "value"])
        writer.writerows(LOG)


if __name__ == "__main__":
    main()
