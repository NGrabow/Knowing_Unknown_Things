"""Representative RGB | GT | prediction overlays with predicted track ids
labelled. Adapted from ``experiment4_tracking/exp4/overlays4.py``, reduced
from an A/B comparison panel to a single-condition panel (this baseline has
only one condition).
"""
from __future__ import annotations

import csv
import os
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage  # noqa: E402

from .io_utils import load_gt_id_map
from .predictions_io import load_prediction

_PALETTE = np.array([
    [255, 99, 71], [30, 144, 255], [60, 179, 113], [255, 193, 7],
    [156, 89, 209], [0, 206, 209], [255, 105, 180], [140, 86, 75],
    [127, 255, 0], [255, 140, 0], [70, 130, 180], [220, 20, 60],
], dtype=np.uint8)


def _colorize(label_map: np.ndarray) -> np.ndarray:
    out = np.zeros((*label_map.shape, 3), dtype=np.uint8)
    for i in [v for v in np.unique(label_map) if v != 0]:
        out[label_map == i] = _PALETTE[(int(i) - 1) % len(_PALETTE)]
    return out


def _blend(rgb, color_mask, alpha=0.55):
    m = (color_mask.sum(axis=2) > 0)[..., None]
    out = np.where(m, (1 - alpha) * rgb.astype(np.float32) + alpha * color_mask.astype(np.float32),
                  rgb.astype(np.float32))
    return out.astype(np.uint8)


def _contours(label_map):
    edge = np.zeros(label_map.shape, dtype=bool)
    for i in [v for v in np.unique(label_map) if v != 0]:
        m = label_map == i
        edge |= m & ~ndimage.binary_erosion(m, iterations=1, border_value=0)
    return edge


def _panel(ax, img, title):
    ax.imshow(img); ax.set_title(title, fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])


def load_meta_lookup(preds_root: str) -> Dict:
    """(clip, frame, track_id) -> match_source"""
    path = os.path.join(preds_root, "metadata.csv")
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            out[(r["clip_id"], r["frame_id"], int(r["track_id"]))] = r["match_source"]
    return out


def _label_text(meta_by_key: Dict, clip: str, frame: str, label_map: np.ndarray) -> str:
    ids = [int(v) for v in np.unique(label_map) if v != 0]
    parts = [f"id{tid}:{meta_by_key.get((clip, frame, tid), '?')}" for tid in ids]
    return ", ".join(parts) if parts else "(empty)"


def render_frame(clip: str, frame: str, rgb_path: str, gt_path: str,
                 preds_root: str, meta: Dict, out_path: str, note: str = ""):
    rgb = np.array(Image.open(rgb_path).convert("RGB"))
    gt = load_gt_id_map(gt_path)
    pred = load_prediction(preds_root, clip, frame)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    _panel(axes[0], rgb, "RGB")
    gtp = _blend(rgb, _colorize(gt)); gtp[_contours(gt)] = [255, 255, 255]
    _panel(axes[1], gtp, f"GT (n={len([v for v in np.unique(gt) if v])})")
    pp = _blend(rgb, _colorize(pred)); pp[_contours(pred)] = [255, 255, 255]
    _panel(axes[2], pp, f"prediction\n{_label_text(meta, clip, frame, pred)}")

    fig.suptitle(f"{clip} / {frame}   {note}", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=105)
    plt.close(fig)
