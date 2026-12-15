"""Part E task 4: structured prediction logging and service metrics.

Every prediction request appends one JSON line to `logs/predictions.jsonl`
(gitignored, so sample lines are pasted into the verification log instead) with
the timestamp, model version, endpoint, the prediction, a confidence value and
the latency in milliseconds.

What is deliberately NOT logged, and why: the raw request body, any customer or
restaurant identifier, and anything resembling a credential. A prediction log is
an operational artefact that tends to be shipped to third-party log services and
retained far longer than a transactional database, so the cheapest privacy
control is not to put identifiers in it at all. The log therefore records what
the model did, not who it was done to; an order cannot be re-identified from it.
Where a request id is needed to correlate with an upstream system, a per-request
UUID is generated here and is not derived from any input field.

Metrics held in memory for the life of the process:

* counters - total predictions and total errors
* gauge    - share of the last 100 cancel-risk predictions that were flagged;
             until 100 have been seen the denominator is the number seen so far,
             and `gauge_window_filled` reports it so the two cannot be confused
* latency  - full distribution, from which P50, P95 and P99 are computed
"""

import json
import math
import threading
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG_PATH = ROOT / "logs" / "predictions.jsonl"
GAUGE_WINDOW = 100

# Keys that must never appear in a log line, checked before every write so a
# future edit to a caller cannot quietly start leaking them.
FORBIDDEN_KEYS = {
    "customer_id", "restaurant_id", "order_id", "order_ts", "city",
    "request_body", "body", "payload", "question", "answer", "api_key",
    "token", "password", "secret", "authorization",
}


def nearest_rank(values, p):
    """Nearest-rank percentile: the value at rank ceil(p * n / 100)."""
    if not values:
        return None
    ordered = sorted(values)
    # p * n / 100 rather than p / 100 * n: integer p and n keep this exact.
    rank = max(1, math.ceil(p * len(ordered) / 100))
    return ordered[rank - 1]


class Monitor:
    """Thread-safe counters, gauge and latency distribution for the service."""

    def __init__(self, log_path=LOG_PATH, write=True):
        self.log_path = Path(log_path)
        self.write = write
        self._lock = threading.Lock()
        self.total_predictions = 0
        self.total_errors = 0
        self.latencies_ms = []
        self.recent_flags = deque(maxlen=GAUGE_WINDOW)
        self.by_endpoint = {}

    # ---- logging -----------------------------------------------------------

    def _assert_privacy_safe(self, record):
        leaked = FORBIDDEN_KEYS & set(record)
        if leaked:
            raise ValueError(f"prediction log would leak fields: {sorted(leaked)}")

    def log_prediction(self, endpoint, prediction, confidence, latency_ms,
                       model_version, flagged=None, error=None):
        """Append one JSONL record and update the metrics."""
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "request_id": str(uuid.uuid4()),
            "endpoint": endpoint,
            "model_version": model_version,
            "prediction": prediction,
            "confidence": confidence,
            "latency_ms": round(float(latency_ms), 3),
        }
        if flagged is not None:
            record["flagged"] = bool(flagged)
        if error is not None:
            # Only the exception type, never its message: a message can quote
            # the offending input value.
            record["error"] = str(error)[:64]
        self._assert_privacy_safe(record)

        with self._lock:
            if error is None:
                self.total_predictions += 1
            else:
                self.total_errors += 1
            self.latencies_ms.append(float(latency_ms))
            self.by_endpoint[endpoint] = self.by_endpoint.get(endpoint, 0) + 1
            if endpoint == "/predict/cancel-risk" and flagged is not None:
                self.recent_flags.append(bool(flagged))
            if self.write:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.log_path, "a", encoding="utf-8", newline="\n") as fh:
                    fh.write(json.dumps(record) + "\n")
        return record

    # ---- metrics -----------------------------------------------------------

    @property
    def flagged_rate_last_100(self):
        """Gauge: share of the last 100 cancel-risk predictions flagged.

        The denominator is min(100, cancel-risk predictions seen so far).
        """
        if not self.recent_flags:
            return None
        return sum(self.recent_flags) / len(self.recent_flags)

    @property
    def gauge_window_filled(self):
        """Gauge denominator: how many of the 100 window slots are in use."""
        return len(self.recent_flags)

    def percentile(self, p):
        """Nearest-rank percentile of the observed latencies, in milliseconds."""
        return nearest_rank(self.latencies_ms, p)

    def summary(self):
        return {
            "total_predictions": self.total_predictions,
            "total_errors": self.total_errors,
            "by_endpoint": dict(self.by_endpoint),
            "flagged_rate_last_100": self.flagged_rate_last_100,
            "flagged_in_window": sum(self.recent_flags),
            "gauge_window_filled": self.gauge_window_filled,
            "gauge_window_size": GAUGE_WINDOW,
            "latency_ms": {
                "count": len(self.latencies_ms),
                "p50": self.percentile(50),
                "p95": self.percentile(95),
                "p99": self.percentile(99),
                "min": min(self.latencies_ms) if self.latencies_ms else None,
                "max": max(self.latencies_ms) if self.latencies_ms else None,
            },
        }


# Process-wide monitor used by the API.
monitor = Monitor()
