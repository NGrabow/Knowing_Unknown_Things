"""Tight bounding boxes for connected components + box IoU.

Vendored verbatim from ``experiment4_tracking/exp4/boxes.py`` (unchanged -
Experiment 4's exact box-coordinate convention and conversion equations are
preserved, per the task's freeze).

Box convention: ``[x1, y1, x2, y2]`` in pixel coordinates (x right, y down,
origin top-left), both endpoints INCLUSIVE of the component's foreground
pixels - so width = x2 - x1 + 1, height = y2 - y1 + 1.
"""
from __future__ import annotations

import numpy as np


def component_boxes(labels: np.ndarray, n: int) -> np.ndarray:
    """Return an (n, 4) array of [x1, y1, x2, y2] boxes for labels 1..n."""
    boxes = np.zeros((n, 4), dtype=np.float64)
    for i in range(1, n + 1):
        ys, xs = np.where(labels == i)
        boxes[i - 1] = [xs.min(), ys.min(), xs.max(), ys.max()]
    return boxes


def box_to_czwh(box) -> np.ndarray:
    x1, y1, x2, y2 = box
    return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1 + 1.0, y2 - y1 + 1.0])


def czwh_to_box(czwh) -> np.ndarray:
    cx, cy, w, h = czwh
    return np.array([cx - (w - 1) / 2.0, cy - (h - 1) / 2.0,
                     cx + (w - 1) / 2.0, cy + (h - 1) / 2.0])


def box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """(len(a), len(b)) IoU matrix for inclusive-pixel boxes."""
    na, nb = len(boxes_a), len(boxes_b)
    if na == 0 or nb == 0:
        return np.zeros((na, nb), dtype=np.float64)
    a = np.asarray(boxes_a, dtype=np.float64)
    b = np.asarray(boxes_b, dtype=np.float64)
    ax1, ay1, ax2, ay2 = a[:, 0:1], a[:, 1:2], a[:, 2:3], a[:, 3:4]
    bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    ix1 = np.maximum(ax1, bx1); iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2); iy2 = np.minimum(ay2, by2)
    iw = np.clip(ix2 - ix1 + 1.0, 0, None)
    ih = np.clip(iy2 - iy1 + 1.0, 0, None)
    inter = iw * ih
    area_a = (ax2 - ax1 + 1.0) * (ay2 - ay1 + 1.0)
    area_b = (bx2 - bx1 + 1.0) * (by2 - by1 + 1.0)
    union = area_a + area_b - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, inter / union, 0.0)
    return iou
