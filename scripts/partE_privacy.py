"""Part E task 6(ii): privacy classification of every generated data field.

Run from the repository root:
    PYTHONPATH=. python scripts/partE_privacy.py

The script prints the table that is used in the Part E report. It fails if a field in a generated
file is not classified or if a classified field does not exist. The table therefore always matches
the data files.
"""

import json
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
D, Q, N = "direct identifier", "quasi-identifier", "non-identifying"

FIELDS = {
    "orders.csv": {
        "order_id": (D, "unique to one order of one customer"),
        "customer_id": (D, "permanent key for one person across all orders"),
        "restaurant_id": (Q, "limits the location, and a repeated combination can identify a customer"),
        "order_ts": (Q, "exact time that can identify an order in combination with other records"),
        "city": (Q, "approximate location, identifying in combination"),
        "items": (N, "basket size shared by many orders"),
        "order_value_inr": (Q, "exact amount that can be matched to a payment record"),
        "distance_km": (Q, "together with the restaurant, it limits the possible home addresses"),
        "prep_time_min": (N, "describes the restaurant"),
        "rider_load": (N, "describes the rider's workload without identifying the rider"),
        "weather": (N, "the same for all customers in the area"),
        "payment_mode": (N, "four broad values, no account detail"),
        "promo_used": (N, "binary flag"),
        "delivery_time_min": (N, "operational outcome"),
        "cancelled": (N, "binary outcome, sensitive only if linked to a customer"),
        "refund_issued": (N, "binary outcome, sensitive only if linked to a customer"),
    },
    "customers.csv": {
        "customer_id": (D, "primary key for one person"),
        "city": (Q, "coarse location"),
        "monthly_orders": (Q, "behavioral value that is distinctive in combination"),
        "avg_order_value_inr": (Q, "near-unique spending value per customer"),
        "promo_share": (Q, "precise behavioral ratio"),
        "late_night_share": (Q, "precise ratio that also shows a personal habit"),
    },
    "restaurants.csv": {
        "restaurant_id": (N, "identifies a business, not a person, in this file"),
        "cuisine": (N, "business attribute"),
        "rating": (N, "business attribute"),
        "avg_prep_min": (N, "business attribute"),
        "price_tier": (N, "business attribute"),
    },
    "interactions.csv": {
        "user_id": (D, "permanent key for one reviewer, separate from customer_id"),
        "restaurant_id": (Q, "a set of rated restaurants can identify a person"),
        "rating": (Q, "rating patterns can be matched to public reviews"),
    },
    "tickets.csv": {
        "ticket_id": (D, "unique key for one person's complaint"),
        "text": (Q, "free text, and real tickets may contain names and numbers"),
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
    # The Part A split files contain the columns of orders.csv and one derived flag.
    for name in ("train.csv", "test.csv", "train_imputed.csv", "test_imputed.csv"):
        extra = set(actual_fields(name)) - set(FIELDS["orders.csv"])
        assert extra == {"is_value_outlier"}, f"{name}: unexpected {extra}"
    print(f"\n{sum(counts.values())} fields in {len(FIELDS)} files: "
          + ", ".join(f"{n} {k}" for k, n in counts.items()))
    print("train/test files: orders.csv columns plus is_value_outlier "
          "(non-identifying)")


if __name__ == "__main__":
    main()
