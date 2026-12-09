"""Candidate extraction: component-level hysteresis on cached raw UNO scores.

For every frame:
  1. foreground = raw_scores >= low_threshold   (8-connected components)
  2. confidence(component) = max raw score inside it
  3. accept iff confidence >= strong_threshold
  4. the ENTIRE low-threshold mask of an accepted component is preserved
     (multiple high-scoring islands within one low-threshold component still
     form a single instance - no mask splitting)
  5. tight bounding box of the accepted component, in the existing
     ``[x1, y1, x2, y2]`` inclusive convention

No morphology, hole filling, minimum-area filtering, semantic filtering, or
learned confidence model. Rejected ("weak") components are not associated or
emitted by this baseline at all - see ``baseline.config.WEAK_CONTINUATION``
and ``baseline.tracker``.

Optional post-filter (``max_instances_per_frame``, NOT part of the frozen
baseline - see ``baseline.config.Config.max_instances_per_frame``, default
``None`` = unlimited): if a frame has more accepted components than the cap,
keep only the ``max_instances_per_frame`` highest-confidence ones and drop
the rest before boxes/tracking ever see them. This is a precision/FP lever
for VARIANT runs only - it trades away true positives on genuinely
multi-object frames (e.g. clip_ood_106/clip_ood_123/clip_ood_7, which have
multiple simultaneous GT trajectories) to suppress over-segmentation FPs.
"""
from __future__ import annotations

from typing import NamedTuple, Optional

import numpy as np

from .boxes import component_boxes
from .instances import connected_components


class Candidates(NamedTuple):
    labels: np.ndarray          # full-frame label map (all low-threshold components)
    n_components: int           # total components at low_threshold (accepted + rejected)
    accepted_labels: np.ndarray  # original component label ids (1..n) that were accepted
    boxes: np.ndarray           # (n_accepted, 4) tight [x1,y1,x2,y2] boxes
    confidence: np.ndarray      # (n_accepted,) max raw score per accepted component


def extract_candidates(score: np.ndarray, low_threshold: float, strong_threshold: float,
                        max_instances_per_frame: Optional[int] = None) -> Candidates:
    labels, n = connected_components(score >= low_threshold)
    if n == 0:
        return Candidates(labels, 0, np.zeros((0,), dtype=np.int32),
                          np.zeros((0, 4)), np.zeros((0,)))
    conf_all = np.array([float(score[labels == k].max()) for k in range(1, n + 1)])
    accept = conf_all >= strong_threshold
    accepted_labels = (np.nonzero(accept)[0] + 1).astype(np.int32)
    if len(accepted_labels) == 0:
        return Candidates(labels, n, accepted_labels, np.zeros((0, 4)), np.zeros((0,)))
    all_boxes = component_boxes(labels, n)
    boxes = all_boxes[accept]
    confidence = conf_all[accept]
    if max_instances_per_frame is not None and len(accepted_labels) > max_instances_per_frame:
        # keep the `max_instances_per_frame` highest-confidence components;
        # break ties by original label id for determinism.
        order = np.lexsort((accepted_labels, -confidence))[:max_instances_per_frame]
        order.sort()  # restore ascending label order (cosmetic only)
        accepted_labels = accepted_labels[order]
        boxes = boxes[order]
        confidence = confidence[order]
    return Candidates(labels, n, accepted_labels, boxes, confidence)
