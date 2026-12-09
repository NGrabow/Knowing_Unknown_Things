"""Recall @ a mask-IoU threshold stratified by GT visible-mask pixel area.

Vendored verbatim from ``experiment1_instances/exp1/size_recall.py``. Uses
the full-frame matching result (per-GT-instance ``matched`` flag) already
computed by the evaluator - never a second, independent matching pass -
then groups GT instances by size using frozen bin edges.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np


def resolve_bin_edges(
    areas: List[int],
    explicit_edges: Optional[List[float]],
    quantiles: List[float],
) -> Dict:
    a = np.asarray(sorted(areas), dtype=np.float64)
    if explicit_edges is not None:
        edges = [float(x) for x in explicit_edges]
        source = "config.area_bin_edges"
    else:
        qs = np.quantile(a, quantiles)
        edges = [0.0]
        for q in qs[1:-1]:
            edges.append(float(np.floor(q)))
        edges.append(float("inf"))
        edges = _dedupe_increasing(edges)
        source = f"validation quantiles {quantiles} (frozen)"
    return {"edges": edges, "source": source, "quantiles": quantiles}


def _dedupe_increasing(edges):
    out = [edges[0]]
    for e in edges[1:]:
        if e > out[-1]:
            out.append(e)
    if len(out) < 2:
        out = [0.0, float("inf")]
    return out


def _bin_label(lo, hi):
    hi_s = "inf" if hi == float("inf") else f"{int(hi)}"
    return f"[{int(lo)}, {hi_s})"


def size_stratified_recall(
    gt_instances: List[dict], edges: List[float], selected_tau: float, primary_iou: float
) -> Dict:
    areas = np.array([g["area_px"] for g in gt_instances], dtype=np.float64)
    matched = np.array([1 if g["matched"] else 0 for g in gt_instances], dtype=np.int64)

    rows = []
    for k in range(len(edges) - 1):
        lo, hi = edges[k], edges[k + 1]
        sel = (areas >= lo) & (areas < hi)
        n = int(sel.sum())
        n_match = int(matched[sel].sum())
        rows.append(
            {
                "bin": _bin_label(lo, hi),
                "area_lo": lo,
                "area_hi": None if hi == float("inf") else hi,
                "n_gt_instances": n,
                "n_matched": n_match,
                "recall": (n_match / n) if n else None,
            }
        )
    return {
        "selected_tau": selected_tau,
        "iou_threshold": primary_iou,
        "bin_edges_px": [None if e == float("inf") else e for e in edges],
        "rows": rows,
        "total_gt_instances": int(len(gt_instances)),
        "overall_recall": float(matched.mean()) if len(matched) else None,
    }
