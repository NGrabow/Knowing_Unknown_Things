"""Established detection diagnostics (Experiment 1/2 conventions), reused -
not a new tracking-metric family: instance F1 @ IoU>=0.50, FP per evaluated
frame, FP per normal-only frame, recall by frozen visible-area bins, recall
in multiple-GT frames. All derived from the SAME per-frame matching the
corrected evaluator already computed (``frame_rows`` / ``per_gt_rows``) -
never a second, independent matching pass; size bins never rematch
independently.

Vendored, unchanged in logic, from
``experiment4_tracking/exp4/detection_diagnostics.py``.
"""
from __future__ import annotations

from typing import Dict, List

from .metrics import pooled_metrics
from .size_recall import size_stratified_recall


def instance_f1(agg: Dict) -> Dict:
    m = pooled_metrics(agg["TP"], agg["FP"], agg["FN"])
    return {"precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
           "tp": m["tp"], "fp": m["fp"], "fn": m["fn"]}


def fp_per_normal_frame(frame_rows: List[dict], records: List[dict]) -> Dict:
    normal_keys = {(r["clip"], r["frame_index"]) for r in records if r["is_normal_only"]}
    n_normal = len(normal_keys)
    fp_on_normal = sum(r["fp"] for r in frame_rows if (r["clip"], r["frame_index"]) in normal_keys)
    return {"n_normal_frames": n_normal, "fp_on_normal_frames": fp_on_normal,
           "fp_per_normal_frame": (fp_on_normal / n_normal) if n_normal else None}


def size_bin_recall(per_gt_rows: List[dict], edges: List[float], tag: str, iou: float) -> Dict:
    return size_stratified_recall(per_gt_rows, edges, tag, iou)


def multi_gt_frame_recall(per_gt_rows: List[dict]) -> Dict:
    rows = [r for r in per_gt_rows if r["n_gt_in_frame"] >= 2]
    n = len(rows)
    matched = sum(1 for r in rows if r["matched"])
    return {"n_gt_appearances_in_multi_gt_frames": n, "n_matched": matched,
           "recall": (matched / n) if n else None}


def build_diagnostics(agg: Dict, frame_rows: List[dict], per_gt_rows: List[dict],
                      records: List[dict], area_bin_edges: List[float], eval_iou: float) -> Dict:
    return {
        "instance_f1": instance_f1(agg),
        "fp_per_frame": (agg["FP"] / len(records)) if records else None,
        "fp_per_normal_frame": fp_per_normal_frame(frame_rows, records),
        "size_bin_recall": size_bin_recall(per_gt_rows, area_bin_edges, "size", eval_iou),
        "multi_gt_frame_recall": multi_gt_frame_recall(per_gt_rows),
    }
