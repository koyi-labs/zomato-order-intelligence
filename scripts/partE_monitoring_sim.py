"""Part E task 4: 200-request monitoring simulation.

Run from the repository root:
    PYTHONPATH=. python scripts/partE_monitoring_sim.py

Sends 200 requests through FastAPI's test client using real rows from
data/test.csv, then reports the counters, the flagged-order gauge over the last
100 cancel-risk predictions, and the P50, P95 and P99 latency measured from the
actual calls. Also prints 20 sample log lines for the verification log.

The mix is deliberately uneven rather than round-robin: 90 ETA, 90 cancel-risk
and 20 support requests, because the support path loads an embedding model and a
cross-encoder and is two orders of magnitude slower, so a 50/50 mix would
dominate the percentiles and hide the prediction latency the gates care about.
The mix is stated here so the numbers are interpretable.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from mlops.monitoring import LOG_PATH, monitor, nearest_rank  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
N_ETA = 90
N_CANCEL = 90
N_SUPPORT = 20
SUPPORT_QUESTIONS = [
    "How long does a refund take?",
    "Can I pay cash for a large order?",
    "My order is late, do I get compensation?",
    "How do I delete my account?",
    "What is the capital of France?",          # out of scope, should refuse
]


def payload_from_row(row):
    return {
        "restaurant_id": int(row["restaurant_id"]),
        "city": row["city"],
        "items": int(row["items"]),
        "order_value_inr": float(row["order_value_inr"]),
        "distance_km": float(row["distance_km"]),
        "prep_time_min": float(row["prep_time_min"]),
        "rider_load": float(row["rider_load"]),
        "weather": row["weather"],
        "payment_mode": row["payment_mode"],
        "promo_used": int(row["promo_used"]),
        "order_ts": row["order_ts"].strftime("%Y-%m-%d %H:%M"),
    }


def main():
    # Start from a clean log so the sample lines below belong to this run.
    if LOG_PATH.exists():
        LOG_PATH.unlink()

    test = pd.read_csv(ROOT / "data" / "test.csv", parse_dates=["order_ts"])
    used = ["items", "order_value_inr", "distance_km", "prep_time_min",
            "rider_load", "weather", "payment_mode", "promo_used", "city",
            "restaurant_id", "order_ts"]
    complete = test.dropna(subset=used).reset_index(drop=True)
    print(f"test rows with no missing model input: {len(complete)} of {len(test)}")
    print(f"request mix: {N_ETA} ETA + {N_CANCEL} cancel-risk + "
          f"{N_SUPPORT} support = {N_ETA + N_CANCEL + N_SUPPORT}\n")

    with TestClient(app) as client:
        codes = {"eta": [], "cancel": [], "support": []}
        for i in range(N_ETA):
            row = complete.iloc[i % len(complete)]
            r = client.post("/predict/eta", json=payload_from_row(row))
            codes["eta"].append(r.status_code)
        for i in range(N_CANCEL):
            row = complete.iloc[(i + 500) % len(complete)]
            r = client.post("/predict/cancel-risk", json=payload_from_row(row))
            codes["cancel"].append(r.status_code)
        for i in range(N_SUPPORT):
            q = SUPPORT_QUESTIONS[i % len(SUPPORT_QUESTIONS)]
            r = client.post("/support/ask", json={"question": q})
            codes["support"].append(r.status_code)

    for name, values in codes.items():
        bad = [c for c in values if c != 200]
        print(f"  {name:<8} {len(values)} requests, "
              f"{'all 200' if not bad else f'non-200: {bad}'}")

    summary = monitor.summary()
    print("\n### Counters")
    print(f"  total predictions : {summary['total_predictions']}")
    print(f"  total errors      : {summary['total_errors']}")
    print(f"  by endpoint       : {summary['by_endpoint']}")

    gauge = summary["flagged_rate_last_100"]
    print("\n### Gauge")
    filled, size = summary["gauge_window_filled"], summary["gauge_window_size"]
    if gauge is None:
        print("  no cancel-risk predictions")
    else:
        print(f"  flagged share of recent cancel-risk predictions: {gauge:.4f} "
              f"({summary['flagged_in_window']} of {filled})")
        print(f"  window: up to the last {size} cancel-risk predictions; "
              f"{filled} seen, so the denominator is {filled}")

    lat = summary["latency_ms"]
    print("\n### Latency (milliseconds, measured from the actual calls)")
    print(f"| metric | value |")
    print(f"| --- | ---: |")
    for key in ("count", "p50", "p95", "p99", "min", "max"):
        value = lat[key]
        print(f"| {key} | {value:.3f} |" if isinstance(value, float)
              else f"| {key} | {value} |")

    # Percentiles per endpoint, since the support path is far slower.
    lines = [json.loads(line) for line in
             LOG_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    print("\n### Latency by endpoint")
    print("| endpoint | n | p50 | p95 | p99 |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for endpoint in ("/predict/eta", "/predict/cancel-risk", "/support/ask"):
        values = sorted(r["latency_ms"] for r in lines if r["endpoint"] == endpoint)
        if not values:
            continue
        p50, p95, p99 = (nearest_rank(values, p) for p in (50, 95, 99))
        print(f"| {endpoint} | {len(values)} | {p50:.3f} | {p95:.3f} | "
              f"{p99:.3f} |")

    print("\nWhy P99 matters more than the average: the average is dominated by "
          "the many fast requests and hides the tail, but every customer in that "
          "tail experiences the slow request. At 200 requests per minute a P99 of "
          "a few hundred milliseconds means two customers a minute wait that "
          "long, and a timeout set from the average would fire on all of them.")

    print(f"\n### 20 sample log lines from logs/predictions.jsonl "
          f"({len(lines)} written)")
    # 8 ETA, 8 cancel-risk and 4 support lines, so every endpoint is visible.
    for endpoint, count in (("/predict/eta", 8), ("/predict/cancel-risk", 8),
                            ("/support/ask", 4)):
        for record in [r for r in lines if r["endpoint"] == endpoint][:count]:
            print(json.dumps(record))
    assert all(r.get("confidence") is not None for r in lines
               if r["endpoint"].startswith("/predict/")), "missing confidence"

    forbidden = {"customer_id", "restaurant_id", "order_id", "city", "question",
                 "answer", "body", "payload"}
    present = set().union(*(set(r) for r in lines)) & forbidden
    print(f"\nprivacy check: forbidden fields present in any log line: "
          f"{sorted(present) if present else 'none'}")
    assert not present, "prediction log leaked an identifier or raw content"
    print(f"log fields actually used: {sorted(set().union(*(set(r) for r in lines)))}")
    return summary


if __name__ == "__main__":
    main()
