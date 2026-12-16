"""Supplementary experiments. None of them changes a deployed model or setting.

Run from the repository root (the policy index must exist):
    PYTHONPATH=. python scripts/research_experiments.py

The decision rule of each experiment is stored in RULES. The rules for E2 to E6 were written
before their results were known. E1 follows the fairness analysis in Part E, so its main result
was already known. For E8, the coefficients were known when the rule was written, but no
performance result was. All decisions use training or development data. The test set and the
golden questions are used only to report results. Each result is written as one row to
experiments/betterment_experiments.csv. Every run replaces the rows for E1 to E6 and E8. The rows
for E7 belong to scripts/research_generation.py and are kept.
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
from sklearn.calibration import CalibratedClassifierCV        # noqa: E402
from sklearn.metrics import (                                 # noqa: E402
    average_precision_score, brier_score_loss, log_loss,
)
from sklearn.model_selection import (                         # noqa: E402
    KFold, StratifiedKFold, cross_val_predict, train_test_split,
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
    "E5": "Recommend a calibrated variant only if it lowers both Brier score and "
          "log loss on out-of-fold training predictions and does not raise "
          "out-of-fold cost at its own tuned threshold.",
    "E6": "Call the windows valid if test coverage is within 2 points of nominal "
          "at 80, 90 and 95 percent.",
    "E8": "Recommend training without the abnormal baskets only if mean PR-AUC over "
          "25 folds rises and out-of-fold cost at its own tuned threshold falls.",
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


def bands(df):
    b = pd.cut(df["distance_km"], [-np.inf, 3, 7, np.inf],
               labels=["short", "medium", "long"]).astype(object)
    return b.fillna("missing").to_numpy()


def width(err, level=0.9):    # conformal quantile with the finite-sample correction
    k = min(len(err), int(np.ceil(level * (len(err) + 1))))
    return np.sort(err)[k - 1]


def eta_intervals(train, test, model):
    print(f"## E2. Delivery windows with 90 percent coverage\nRule: {RULES['E2']}\n")
    y = train["delivery_time_min"].to_numpy()
    oof = cross_val_predict(clone(model), train, y,
                            cv=KFold(5, shuffle=True, random_state=SEED))
    err = np.abs(y - oof)
    terr = np.abs(test["delivery_time_min"].to_numpy() - model.predict(test))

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
        dense = [d["doc_id"] for d in retrieve(q, k=10, method="dense", docs=docs)]
        pool = retrieve(q, k=10, method="hybrid", docs=docs)
        ids = [d["doc_id"] for d in pool]
        cross = [d["doc_id"] for d in rerank(q, pool)[0]]
        fused = sorted(ids, key=lambda i: -(1 / (60 + ids.index(i) + 1)
                                            + 1 / (60 + cross.index(i) + 1)))
        return {"dense order (served)": dense, "cross-encoder order": cross,
                "hybrid order": ids, "hybrid and cross-encoder, fused": fused}

    names = ["dense order (served)", "cross-encoder order", "hybrid order",
             "hybrid and cross-encoder, fused"]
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
    print(f"\nBest on the development questions: {best}. The served order is unchanged.")


def calibration(train, test, model):
    print(f"\n## E5. Calibrating the cancellation probability\nRule: {RULES['E5']}\n")
    y, yt = train["cancelled"].to_numpy(), test["cancelled"].to_numpy()
    inner = StratifiedKFold(5, shuffle=True, random_state=SEED + 1)
    outer = StratifiedKFold(5, shuffle=True, random_state=SEED)
    weighted = clone(model).set_params(model__class_weight="balanced")
    wrap = lambda m, how: CalibratedClassifierCV(clone(m), method=how, cv=inner)
    variants = {"served": clone(model), "served, sigmoid": wrap(model, "sigmoid"),
                "served, isotonic": wrap(model, "isotonic"),
                "class-weighted": weighted,
                "class-weighted, sigmoid": wrap(weighted, "sigmoid")}

    def gap(truth, p):        # mean |observed - predicted| over ten equal-count bins
        parts = np.array_split(np.argsort(p, kind="stable"), 10)
        return sum(len(i) * abs(truth[i].mean() - p[i].mean()) for i in parts) / len(p)

    out, proba = {}, {}
    for name, m in variants.items():
        oof = cross_val_predict(m, train, y, cv=outer, method="predict_proba")[:, 1]
        p = proba[name] = clone(m).fit(train, y).predict_proba(test)[:, 1]
        t = min(GRID, key=lambda g: cost(y, oof >= g))
        out[name] = {
            "training Brier score": brier_score_loss(y, oof),
            "training log loss": log_loss(y, oof),
            "training calibration gap": gap(y, oof),
            "training PR-AUC": average_precision_score(y, oof),
            "tuned threshold": t, "training cost per 1,000": cost(y, oof >= t),
            "test Brier score": brier_score_loss(yt, p),
            "test log loss": log_loss(yt, p), "test calibration gap": gap(yt, p),
            "test PR-AUC": average_precision_score(yt, p),
            "test mean prediction": p.mean(),
            "test cost, tuned threshold": cost(yt, p >= t),
            "test cost, threshold 0.10": cost(yt, p >= THRESHOLD)}
    print("| measure | " + " | ".join(out) + " |\n| --- |" + " ---: |" * len(out))
    for m in out["served"]:
        print(f"| {m} | " + " | ".join(f"{out[v][m]:.4f}" for v in out) + " |")
        for v in out:
            record("E5", v, m, out[v][m])
    base, met = out["served"], []
    for v in ("served, sigmoid", "served, isotonic", "class-weighted, sigmoid"):
        if (out[v]["training Brier score"] < base["training Brier score"]
                and out[v]["training log loss"] < base["training log loss"]
                and out[v]["training cost per 1,000"]
                <= base["training cost per 1,000"]):
            met.append(v)
    rng, d = np.random.default_rng(SEED), []
    loss = {v: (proba[v] - yt) ** 2 for v in ("served", "served, sigmoid")}
    for _ in range(2000):
        i = rng.integers(0, len(yt), len(yt))
        d.append((loss["served, sigmoid"][i] - loss["served"][i]).mean())
    lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"\nRule met by: {', '.join(met) or 'none'}. Test Brier change from sigmoid "
          f"calibration, 95 percent interval: {lo:+.6f} to {hi:+.6f}.")


def split_conformal(train, test, model):
    print(f"\n## E6. Windows from a separate calibration set\nRule: {RULES['E6']}\n")

    def errors(seed):
        proper, cal = train_test_split(train, test_size=0.25, random_state=seed)
        # The restaurant counts are also recalculated without the calibration rows.
        m = clone(model).set_params(features__kw_args={
            "freq_counts": proper["restaurant_id"].value_counts().to_dict()})
        m.fit(proper, proper["delivery_time_min"])
        return proper, cal, *(np.abs(d["delivery_time_min"].to_numpy() - m.predict(d))
                              for d in (cal, test))

    proper, cal, err, terr = errors(SEED)
    print(f"Fitted on {len(proper)} orders, calibrated on {len(cal)}, "
          f"tested on {len(terr)}.\n")
    cb, tb, ok = bands(cal), bands(test), True
    print("| nominal | single window | coverage | band windows, mean | coverage |\n"
          "| ---: | ---: | ---: | ---: | ---: |")
    for level in (0.80, 0.90, 0.95):
        one = width(err, level)
        own = {b: width(err[cb == b], level) for b in set(cb)}
        each = np.array([own[b] for b in tb])
        c1, c2 = (terr <= one).mean(), (terr <= each).mean()
        ok &= abs(c1 - level) <= 0.02 and abs(c2 - level) <= 0.02
        print(f"| {level:.0%} | +/- {one:.2f} min | {c1:.4f} | "
              f"+/- {each.mean():.2f} min | {c2:.4f} |")
        for v, w, c in (("single", one, c1), ("by band", each.mean(), c2)):
            record("E6", f"{v}, {level:.0%}", "half width min", w)
            record("E6", f"{v}, {level:.0%}", "coverage", c)
    cover = []
    for seed in range(20):
        _, _, e, te = errors(seed)
        cover.append((te <= width(e)).mean())
    record("E6", "single, 90%, 20 splits", "mean coverage", np.mean(cover))
    print(f"\nOver 20 random splits the 90 percent window covers "
          f"{np.mean(cover):.4f} on average ({min(cover):.4f} to {max(cover):.4f}).")
    print(f"Rule met: {'yes' if ok else 'no'}.")


def abnormal_baskets(train, test, model):
    print(f"\n## E8. Training without the abnormal baskets\nRule: {RULES['E8']}\n")
    y, yt = train["cancelled"].to_numpy(), test["cancelled"].to_numpy()
    value = train["order_value_inr"].to_numpy()

    def normal(v):                    # the z-score rule from Part C, calculated from the fitted rows only
        return v <= v.mean() + 3 * v.std(ddof=1)

    def fit(rows, drop):
        rows = rows[normal(value[rows])] if drop else rows
        return clone(model).fit(train.iloc[rows], y[rows])

    everything = np.arange(len(y))
    names = ("served", "without abnormal baskets")
    quote = pd.DataFrame([dict(
        restaurant_id=42, city="Pune", items=3, order_value_inr=v, distance_km=8.0,
        prep_time_min=18.0, rider_load=4.0, weather="clear", payment_mode="cod",
        promo_used=0, order_ts=pd.Timestamp("2026-02-14 19:30"))
        for v in (300.0, 1500.0)])
    out, after, ap = {}, {}, {}
    limit = value.mean() + 3 * value.std(ddof=1)
    for name, drop in zip(names, (False, True)):
        scores = []
        for repeat in range(5):
            folds = StratifiedKFold(5, shuffle=True, random_state=SEED + repeat)
            oof = np.zeros(len(y))
            for tr, va in folds.split(train, y):
                oof[va] = fit(tr, drop).predict_proba(train.iloc[va])[:, 1]
                scores.append(average_precision_score(y[va], oof[va]))
            if repeat == 0:
                first = oof
        ap[name] = np.array(scores)
        t = min(GRID, key=lambda g: cost(y, first >= g))
        m = fit(everything, drop)
        p = m.predict_proba(test)[:, 1]
        scale = m[1].named_transformers_["num"].named_steps["scaler"].scale_
        slope = dict(zip(m[1].transformers_[0][2],
                         m[-1].coef_.ravel()[:len(scale)] / scale))
        low, high = m.predict_proba(quote)[:, 1]
        out[name] = {
            "mean PR-AUC, 25 folds": ap[name].mean(), "tuned threshold": t,
            "training cost per 1,000": cost(y, first >= t),
            "log-odds per INR 1,000 of order value": slope["order_value_inr"] * 1000,
            "log-odds per item": slope["items"],
            "risk, example order at INR 300": low,
            "risk, example order at INR 1,500": high,
            "test PR-AUC": average_precision_score(yt, p),
            "test recall": (p >= t)[yt == 1].mean(),
            "test cost per 1,000": cost(yt, p >= t)}
        # Additional analysis to explain the result. It is not part of the rule.
        ok_tr, big = normal(value), test["order_value_inr"].to_numpy() > limit
        after[name] = {
            "training PR-AUC, normal orders only":
                average_precision_score(y[ok_tr], first[ok_tr]),
            "test PR-AUC, normal orders only":
                average_precision_score(yt[~big], p[~big]),
            "test cost per 1,000, normal orders only": cost(yt[~big], p[~big] >= t),
            "mean risk given to abnormal test baskets": p[big].mean()}
    dropped = ~normal(value)
    print(f"Abnormal baskets in training: {dropped.sum()} of {len(y)}, cancellation "
          f"rate {y[dropped].mean():.4f} against {y[~dropped].mean():.4f} for the rest.\n")
    print("| measure | " + " | ".join(names) + " |\n| --- | ---: | ---: |")
    for k in out["served"]:
        print(f"| {k} | " + " | ".join(f"{out[n][k]:.4f}" for n in names) + " |")
        for n in names:
            record("E8", n, k, out[n][k])
    a, b = (out[n] for n in names)
    diff = ap[names[1]] - ap[names[0]]
    ok = diff.mean() > 0 and b["training cost per 1,000"] < a["training cost per 1,000"]
    print(f"\nPR-AUC change over folds: mean {diff.mean():+.4f}, better in "
          f"{(diff > 0).sum()} of {len(diff)} folds.")
    print(f"Rule met: {'yes' if ok else 'no'}. The served model is unchanged.")
    print("\nWhy the result came out this way (added after it was seen)")
    print("| measure | " + " | ".join(names) + " |\n| --- | ---: | ---: |")
    for k in after["served"]:
        print(f"| {k} | " + " | ".join(f"{after[n][k]:.4f}" for n in names) + " |")
        for n in names:
            record("E8", n, k, after[n][k])
    big = test["order_value_inr"].to_numpy() > limit
    print(f"Abnormal test baskets: {big.sum()}, of which {yt[big].sum()} were cancelled.")


def main():
    train, test = (pd.read_csv(ROOT / "data" / f"{n}.csv",
                               parse_dates=["order_ts"]) for n in ("train", "test"))
    cancel = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
    eta = joblib.load(ROOT / "models" / "eta_pipeline.joblib")
    city_exclusion(train, test, cancel)
    eta_intervals(train, test, eta)
    cost_sensitivity(train, test, cancel)
    first_document()
    calibration(train, test, cancel)
    split_conformal(train, test, eta)
    abnormal_baskets(train, test, cancel)
    path = ROOT / "experiments" / "betterment_experiments.csv"
    if path.exists():
        with open(path, newline="", encoding="utf-8") as fh:
            LOG.extend(r for r in csv.reader(fh) if r and r[0] == "E7")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["experiment", "variant", "metric", "value"])
        writer.writerows(LOG)


if __name__ == "__main__":
    main()
