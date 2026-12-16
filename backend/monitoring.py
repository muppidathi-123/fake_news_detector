"""Process-local inference telemetry for development and small deployments."""

from collections import Counter
from threading import Lock
from time import perf_counter
from typing import Any


_lock = Lock()
_started = perf_counter()
_predictions = 0
_latencies: list[float] = []
_labels: Counter[str] = Counter()


def record_prediction(label: str, latency_ms: float) -> None:
    global _predictions
    with _lock:
        _predictions += 1
        _latencies.append(round(latency_ms, 3))
        _labels[label] += 1
        del _latencies[:-500]


def snapshot(model_loaded: bool) -> dict[str, Any]:
    with _lock:
        latencies = list(_latencies)
        count = _predictions
        labels = dict(_labels)
    return {
        "model_loaded": model_loaded,
        "uptime_seconds": round(perf_counter() - _started, 2),
        "predictions_total": count,
        "label_distribution": labels,
        "latency_ms": {
            "recent_count": len(latencies),
            "average": round(sum(latencies) / len(latencies), 2) if latencies else None,
            "max": max(latencies) if latencies else None,
        },
        "note": "Process-local telemetry; use Prometheus or a managed metrics backend for multi-worker production deployments.",
    }
