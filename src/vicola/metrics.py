"""Small reviewer-facing metric helpers."""
from __future__ import annotations

from typing import Any, Dict, Iterable, Sequence, Set, Tuple


def ranked_metrics(
    predicted: Sequence[Tuple[str, int]],
    expected: Iterable[Tuple[str, int]],
    *,
    k: int = 10,
) -> Dict[str, float]:
    truth: Set[Tuple[str, int]] = set(expected)
    top = list(predicted[:k])
    true_positive = sum(item in truth for item in top)
    precision = true_positive / max(1, k)
    recall = true_positive / max(1, len(truth))
    return {"precision@10": round(precision, 4), "recall@10": round(recall, 4)}


def count_metrics(predicted: int, expected: int) -> Dict[str, float]:
    error = abs(int(predicted) - int(expected))
    mape = error / max(1, abs(int(expected)))
    precision = min(int(predicted), int(expected)) / max(1, int(predicted))
    recall = min(int(predicted), int(expected)) / max(1, int(expected))
    f1 = 2 * precision * recall / max(1e-8, precision + recall)
    return {"f1": round(f1, 4), "1-mape": round(max(0.0, 1.0 - mape), 4)}
