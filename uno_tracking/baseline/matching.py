"""Cardinality-first one-to-one IoU matching between predicted components and
ground-truth instances (or between predicted/track boxes - reused for both
roles, with box IoU vs. mask IoU always kept separate at the call site).

Vendored verbatim from ``experiment1_instances/exp1/matching.py``.

Objective, in strict priority order:
  1. maximum number of matched pairs with IoU >= matching_threshold;
  2. among all matchings achieving that maximum cardinality, maximum summed IoU.

This is NOT "unconstrained max-IoU assignment then drop invalid pairs". We
build a profit matrix profit[i, j] = BIG + IoU[i, j] for valid edges
(IoU >= thr) and 0 for invalid edges, with BIG larger than any achievable IoU
sum. A max-profit assignment then uses as many valid edges as possible (each
worth BIG) and breaks ties by IoU sum; invalid edges contribute 0 and are
discarded afterwards.

Why this yields the true max valid cardinality: any matching M' of the valid
subgraph (size k) extends to a full assignment of size min(P, G) by adding
arbitrary invalid edges, so max-k over full assignments >= max valid
matching; and a full assignment can contain at most (max valid matching)
valid edges. Hence the two are equal.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrix(
    pred_labels: np.ndarray,
    n_pred: int,
    gt_id_map: np.ndarray,
    gt_ids: list,
) -> np.ndarray:
    """Dense (n_pred, n_gt) IoU. GT instance j = all pixels equal to gt_ids[j]
    (disconnected pixels included)."""
    n_gt = len(gt_ids)
    if n_pred == 0 or n_gt == 0:
        return np.zeros((n_pred, n_gt), dtype=np.float64)

    gt_index = np.zeros(int(gt_id_map.max()) + 1, dtype=np.int64) - 1
    for j, gid in enumerate(gt_ids):
        gt_index[gid] = j
    gt_lab = np.where(gt_id_map > 0, gt_index[gt_id_map.clip(min=0)], -1)  # HxW in [-1, n_gt)

    pred_area = np.bincount(pred_labels.ravel(), minlength=n_pred + 1)[1:].astype(np.float64)
    gt_area = np.array(
        [float((gt_id_map == gid).sum()) for gid in gt_ids], dtype=np.float64
    )

    fg = (pred_labels > 0) & (gt_lab >= 0)
    inter = np.zeros((n_pred, n_gt), dtype=np.float64)
    if fg.any():
        pi = pred_labels[fg] - 1
        gj = gt_lab[fg]
        flat = np.bincount(pi * n_gt + gj, minlength=n_pred * n_gt).astype(np.float64)
        inter = flat.reshape(n_pred, n_gt)

    union = pred_area[:, None] + gt_area[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, inter / union, 0.0)
    return iou


def match(iou: np.ndarray, matching_threshold: float):
    """Return (pairs, matched_iou_sum).

    pairs: list of (pred_idx, gt_idx) with IoU >= matching_threshold, one-to-one,
    of maximum possible cardinality and then maximum summed IoU.
    """
    n_pred, n_gt = iou.shape
    if n_pred == 0 or n_gt == 0:
        return [], 0.0

    valid = iou >= matching_threshold
    if not valid.any():
        return [], 0.0

    big = float(min(n_pred, n_gt) + 1)  # > any achievable IoU sum (each IoU <= 1)
    profit = np.where(valid, big + iou, 0.0)

    row, col = linear_sum_assignment(profit, maximize=True)
    pairs = []
    s = 0.0
    for i, j in zip(row, col):
        if valid[i, j]:
            pairs.append((int(i), int(j)))
            s += float(iou[i, j])
    return pairs, s


def frame_counts(iou: np.ndarray, matching_threshold: float):
    """TP / FP / FN for one frame at one IoU threshold.

    Empty predictions, empty GT and both-empty are all handled: TP counts
    matched pairs, FP = unmatched predictions, FN = unmatched GT.
    """
    n_pred, n_gt = iou.shape
    pairs, iou_sum = match(iou, matching_threshold)
    tp = len(pairs)
    return {
        "tp": tp,
        "fp": n_pred - tp,
        "fn": n_gt - tp,
        "n_pred": n_pred,
        "n_gt": n_gt,
        "matched_iou_sum": iou_sum,
        "pairs": pairs,
    }
