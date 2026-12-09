"""Causal SORT-style (not standard SORT) box tracker - strong-only.

Adapted from ``experiment4_tracking/exp4/tracker.py`` / condition A
("strong-only"), with the weak-candidate association pass removed entirely
rather than merely disabled - the frozen baseline never associates or emits
weak candidates, and this module has no branch that could do so. Kalman
filter, box conversions, and the assignment routine are reused unchanged
(``kalman.py``, ``boxes.py``, ``matching.py``).

One ``MultiTracker`` instance per clip; reset between clips; ids assigned
without any GT information and never reused after termination within a clip.
Per frame, in strict order:

  1. Terminate tracks whose gap since last observation already exceeds
     ``max_age_frames`` (BEFORE association).
  2. Kalman-predict every remaining active track's box to the current frame
     (dt = elapsed frame-index steps).
  3. One-to-one cardinality-first box-IoU association (>= association gate)
     between predicted track boxes and accepted (strong) candidate boxes.
  4. Initialise a new track for every unmatched accepted candidate; emit its
     mask immediately.
  5. Unmatched existing tracks are kept internally until retention expires,
     but emit no mask for them this frame.

A track/candidate can appear in at most one match per frame. Emitted masks
always come from the CURRENT observation (never a synthetic/propagated
mask); the Kalman state only steers association. Tracker association uses
box IoU; evaluation (elsewhere) uses mask IoU - the two roles/thresholds are
never conflated.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from .boxes import box_iou_matrix, box_to_czwh
from .kalman import BoxKalmanFilter
from .matching import match


class Track:
    """``box0`` is [x1, y1, x2, y2] (the public box convention); the Kalman
    filter is initialised/updated in its own [cx, cy, w, h] measurement space
    via ``box_to_czwh`` - callers never need to know that conversion happens."""
    __slots__ = ("id", "kf", "last_update_frame_index", "last_state_frame_index")

    def __init__(self, track_id: int, box0: np.ndarray, frame_index: int, kcfg):
        self.id = track_id
        self.kf = BoxKalmanFilter(box_to_czwh(box0), kcfg)
        self.last_update_frame_index = frame_index
        self.last_state_frame_index = frame_index


class MultiTracker:
    def __init__(self, cfg):
        if cfg.weak_continuation:
            raise ValueError(
                "final_baseline.tracker.MultiTracker only implements the strong-only "
                "path; weak_continuation=True is not supported here (see config.py "
                "docstring - use experiment4_tracking/experiment5_bounded_continuation "
                "if a weak-continuation variant is genuinely wanted)."
            )
        self.cfg = cfg
        self.tracks: Dict[int, Track] = {}
        self._next_id = 1

    def reset(self) -> None:
        self.tracks = {}
        self._next_id = 1

    def _terminate_expired(self, frame_index: int) -> List[int]:
        """gap = frame_index - last_update_frame_index; terminate iff
        gap > max_age_frames. (gap in 1..max_age survives; gap == max_age + 1
        terminates.)"""
        dead = [tid for tid, t in self.tracks.items()
                if frame_index - t.last_update_frame_index > self.cfg.max_age_frames]
        for tid in dead:
            del self.tracks[tid]
        return dead

    def step(self, frame_index: int, strong_boxes: np.ndarray
              ) -> Tuple[Dict[int, Tuple[int, str]], List[int]]:
        """Returns (assignments, terminated_track_ids).

        assignments[i] = (track_id, "associated_strong"|"new_track") - present
        for EVERY strong candidate index i (never dropped).
        """
        terminated = self._terminate_expired(frame_index)

        track_ids = list(self.tracks.keys())
        for tid in track_ids:
            t = self.tracks[tid]
            dt = frame_index - t.last_state_frame_index
            if dt > 0:
                t.kf.predict(dt)
                t.last_state_frame_index = frame_index
        pred_boxes = {tid: self.tracks[tid].kf.box() for tid in track_ids}

        assignments: Dict[int, Tuple[int, str]] = {}

        n_strong = len(strong_boxes)
        if track_ids and n_strong:
            iou = box_iou_matrix(np.array([pred_boxes[t] for t in track_ids]), strong_boxes)
            pairs, _ = match(iou, self.cfg.association_iou_gate)
        else:
            pairs = []
        matched_cand = set()
        for ti, ci in pairs:
            tid = track_ids[ti]
            self.tracks[tid].kf.update(box_to_czwh(strong_boxes[ci]))
            self.tracks[tid].last_update_frame_index = frame_index
            assignments[ci] = (tid, "associated_strong")
            matched_cand.add(ci)

        for ci in range(n_strong):
            if ci in matched_cand:
                continue
            tid = self._next_id
            self._next_id += 1
            self.tracks[tid] = Track(tid, strong_boxes[ci], frame_index, self.cfg.kalman)
            assignments[ci] = (tid, "new_track")

        return assignments, terminated
