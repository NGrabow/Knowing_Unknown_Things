"""Loading + validating a single frame's score map and GT instance id map.

Vendored verbatim from ``experiment1_instances/exp1/io_utils.py`` (unchanged
logic, re-pointed at this package's own ``manifest`` module instead of a
sibling `exp1` package). No per-image normalization, sigmoid, clipping or any
other score transform is applied - only a float16 -> float32 widening
(lossless) for numeric stability. Higher score = more anomalous throughout;
this file only validates that, it never rescales for that reason.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from .manifest import _read_gt_instance_mask


class ScoreValidationError(RuntimeError):
    pass


def load_gt_id_map(gt_path: str) -> np.ndarray:
    id_map, _ = _read_gt_instance_mask(gt_path)
    return id_map.astype(np.int32)


def load_score_map(
    score_path: str,
    expected_shape,
    on_shape_mismatch: str = "error",
) -> np.ndarray:
    """Return a float32 (H, W) anomaly score map, higher = more anomalous.

    Raises on non-finite values. Shape handling per ``on_shape_mismatch``:
    ``"error"`` (default) refuses; ``"nearest"`` does an order-0 (nearest
    neighbour) resize of the *score* map to ``expected_shape`` - it never
    touches an ID mask and never uses bilinear interpolation.
    """
    arr = np.load(score_path)
    if arr.ndim != 2:
        raise ScoreValidationError(f"{score_path}: expected 2-D score map, got shape {arr.shape}")
    arr = np.asarray(arr, dtype=np.float32)

    if not np.isfinite(arr).all():
        n_bad = int((~np.isfinite(arr)).sum())
        raise ScoreValidationError(f"{score_path}: {n_bad} non-finite score values")

    if tuple(arr.shape) != tuple(expected_shape):
        if on_shape_mismatch == "error":
            raise ScoreValidationError(
                f"{score_path}: score shape {arr.shape} != GT/expected {tuple(expected_shape)}. "
                "UNO runs at native 768x480 so shapes should match exactly; set "
                "on_shape_mismatch='nearest' to force an order-0 resize (documented)."
            )
        elif on_shape_mismatch == "nearest":
            arr = _nearest_resize(arr, expected_shape)
        else:
            raise ScoreValidationError(f"unknown on_shape_mismatch={on_shape_mismatch!r}")
    return arr


def _nearest_resize(arr: np.ndarray, shape) -> np.ndarray:
    h_out, w_out = shape
    h_in, w_in = arr.shape
    ys = np.floor(np.arange(h_out) * (h_in / h_out)).astype(int).clip(0, h_in - 1)
    xs = np.floor(np.arange(w_out) * (w_in / w_out)).astype(int).clip(0, w_in - 1)
    return arr[np.ix_(ys, xs)]


def score_map_stats(arr: np.ndarray) -> dict:
    return {
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "constant": bool(arr.min() == arr.max()),
    }
