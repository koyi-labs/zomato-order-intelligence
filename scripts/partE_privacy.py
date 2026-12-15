"""Part E task 6(ii): privacy classification of every generated data field.

Run from the repository root:
    PYTHONPATH=. python scripts/partE_privacy.py

Prints the table used in the Part E report. It fails if a column or key exists
in a generated file but is not classified, or is classified but absent, so the
table cannot silently fall out of date.
"""

import json
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
D, Q, N = "direct identifier", "quasi-identifier", "non-identifying"

FIELDS = {
    "orders.csv": {
        "order_id": (D, "unique to one order and so to one customer event"),
        "customer_id": (D, "stable key for one person across all their orders"),
        "restaurant_id": (Q, "narrows location; a frequent pairing can single out a customer"),
        "order_ts": (Q, "minute-level time singles out an order when joined to other records"),
        "city": (Q, "coarse location, identifying in combination"),
        "items": (N, "basket size shared by many orders"),
        "order_value_inr": (Q, "an exact amount can be matched to a payment record"),
        "distance_km": (Q, "with the restaurant it draws a ring around a home address"),
        "prep_time_min": (N, "describes the kitchen"),
        "rider_load": (N, "describes the rider's queue, with no rider key"),
        "weather": (N, "shared by everyone nearby"),
        "payment_mode": (N, "four broad values, no account detail"),
        "promo_used": (N, "binary flag"),
        "delivery_time_min": (N, "operational outcome"),
        "cancelled": (N, "binary outcome; sensitive only once linked to a customer"),
        "refund_issued": (N, "binary outcome; sensitive only once linked to a customer"),
    },
    "customers.csv": {
        "customer_id": (D, "primary key for one person"),
        "city": (Q, "coarse location"),
        "monthly_orders": (Q, "behavioural value, distinctive with the others"),
        "avg_order_value_inr": (Q, "near-unique spending value per customer"),
        "promo_share": (Q, "precise behavioural ratio"),
        "late_night_share": (Q, "precise ratio that also reveals a personal routine"),
    },
    "restaurants.csv": {
        "restaurant_id": (N, "identifies a business, not a person, in this file"),
        "cuisine": (N, "business attribute"),
        "rating": (N, "business attribute"),
        "avg_prep_min": (N, "business attribute"),
        "price_tier": (N, "business attribute"),
    },
    "interactions.csv": {
        "user_id": (D, "stable key for one rater; separate from customer_id"),
        "restaurant_id": (Q, "a set of rated restaurants can single out a person"),
        "rating": (Q, "rating patterns can be matched to public reviews"),
    },
    "tickets.csv": {
        "ticket_id": (D, "unique key for one person's complaint"),
        "text": (Q, "free text; real tickets often contain names and numbers"),
        "category": (N, "six broad labels"),
    },
    "anomaly_truth.csv": {
        "order_id": (D, "joins directly to one order"),
    },
    "help_center.json": {
        "doc_id": (N, "policy reference"),
        "text": (N, "published policy text"),
    },
    "golden_set.json": {
        "question": (N, "written for evaluation, not collected from a customer"),
        "expected_doc_id": (N, "policy reference"),
    },
}


def actual_fields(name):
    if name.endswith(".csv"):
        return list(pd.read_csv(DATA / name, nrows=0).columns)
    rows = json.loads((DATA / name).read_text(encoding="utf-8"))
    return sorted({k for row in rows for k in row})


def main():
    print("| file | field | class | reason |")
    print("| --- | --- | --- | --- |")
    counts = {D: 0, Q: 0, N: 0}
    for name, fields in FIELDS.items():
        assert set(fields) == set(actual_fields(name)), (
            f"{name}: classification and file disagree on "
            f"{set(fields) ^ set(actual_fields(name))}")
        for field, (kind, reason) in fields.items():
            counts[kind] += 1
            print(f"| `{name}` | `{field}` | {kind} | {reason} |")
    # The Part A split files repeat orders.csv and add one derived flag.
    for name in ("train.csv", "test.csv", "train_imputed.csv", "test_imputed.csv"):
        extra = set(actual_fields(name)) - set(FIELDS["orders.csv"])
        assert extra == {"is_value_outlier"}, f"{name}: unexpected {extra}"
    print(f"\n{sum(counts.values())} fields in {len(FIELDS)} files: "
          + ", ".join(f"{n} {k}" for k, n in counts.items()))
    print("train/test files: orders.csv columns plus is_value_outlier "
          "(non-identifying)")


if __name__ == "__main__":
    main()
