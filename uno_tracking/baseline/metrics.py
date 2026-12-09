"""Pooled instance metrics from summed TP / FP / FN counts.

Vendored verbatim from ``experiment1_instances/exp1/metrics.py``.

Zero-denominator conventions
---------------------------
* precision = TP / (TP + FP)      -> null (None/NA) when TP + FP == 0
* recall    = TP / (TP + FN)      -> null when TP + FN == 0
* F1        = 2TP / (2TP + FP + FN) -> null when the denominator == 0
  (an empty clip - no predictions and no GT - gets null F1, never 1.0)
"""
from __future__ import annotations

from typing import Optional


def _safe_div(num: float, den: float) -> Optional[float]:
    return float(num) / float(den) if den else None


def pooled_metrics(tp: int, fp: int, fn: int) -> dict:
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": _safe_div(tp, tp + fp),
        "recall": _safe_div(tp, tp + fn),
        "f1": _safe_div(2 * tp, 2 * tp + fp + fn),
    }
