"""score >= tau  ->  8-connected components  ->  one candidate instance each.

Vendored verbatim from ``experiment1_instances/exp1/instances.py``. No
morphology, no hole filling, no minimum-area / semantic / temporal filtering.
One-pixel components are kept.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

_EIGHT = np.ones((3, 3), dtype=np.int32)  # 8-connectivity structuring element


def binarize(score: np.ndarray, tau: float) -> np.ndarray:
    return score >= tau


def connected_components(binary: np.ndarray):
    """Return (labels int32 HxW, n_components). Background is 0."""
    labels, n = ndimage.label(binary, structure=_EIGHT)
    return labels.astype(np.int32), int(n)


def component_areas(labels: np.ndarray, n: int) -> np.ndarray:
    """Pixel area per component id 1..n (index 0 == background, unused)."""
    if n == 0:
        return np.zeros(1, dtype=np.int64)
    return np.bincount(labels.ravel(), minlength=n + 1).astype(np.int64)
