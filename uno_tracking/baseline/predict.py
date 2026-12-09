"""Prediction generation: drive the strong-only tracker over cached UNO score
maps and materialise its emitted track-id masks + metadata.

GT-independent by construction: this module never imports ``io_utils.load_gt_id_map``
and the per-record dicts it consumes need only ``clip``, ``frame``,
``frame_index`` and ``score_path`` (``gt_path`` may be present on the input
records - e.g. because they came from the shared manifest - but is never
read here). RGB is not needed at all for prediction generation; it is only
used later for optional overlay visualisation in ``overlays.py``.
"""
from __future__ import annotations

import sys
import time
from typing import Dict, List

import numpy as np

from .extraction import extract_candidates
from .io_utils import load_score_map
from .predictions_io import PredictionWriter
from .tracker import MultiTracker


def run_predict(records: List[dict], cfg, out_dir: str, log=sys.stderr) -> Dict:
    """``cfg`` is a ``baseline.config.Config``. ``records`` need only
    ``clip``, ``frame``, ``frame_index``, ``score_path`` per entry (extra
    keys, e.g. gt_path, are ignored - never read)."""
    low = float(cfg.low_threshold)
    strong = float(cfg.strong_threshold)
    max_per_frame = cfg.max_instances_per_frame

    by_clip: Dict[str, List[dict]] = {}
    for r in records:
        by_clip.setdefault(r["clip"], []).append(r)

    writer = PredictionWriter(out_dir)
    timing = {"extract_s": 0.0, "track_s": 0.0, "write_s": 0.0, "n_frames": 0}
    n_new_tracks = 0
    n_associated = 0
    n_terminated = 0
    t_start = time.time()

    for clip, recs in sorted(by_clip.items()):
        recs = sorted(recs, key=lambda r: r["frame_index"])
        mt = MultiTracker(cfg.tracker)  # reset per clip; ids never reused within a clip
        for r in recs:
            t0 = time.time()
            score = load_score_map(r["score_path"], cfg.expected_shape, cfg.on_shape_mismatch)
            cand = extract_candidates(score, low, strong, max_instances_per_frame=max_per_frame)
            t1 = time.time()
            timing["extract_s"] += t1 - t0

            assignments, terminated = mt.step(r["frame_index"], cand.boxes)
            t2 = time.time()
            timing["track_s"] += t2 - t1
            n_terminated += len(terminated)

            out = np.zeros(cand.labels.shape, dtype=np.int64)
            rows = []
            for local_i, comp_label in enumerate(cand.accepted_labels):
                tid, src = assignments[local_i]
                comp_mask = cand.labels == comp_label
                out[comp_mask] = tid
                if src == "new_track":
                    n_new_tracks += 1
                else:
                    n_associated += 1
                rows.append({
                    "track_id": int(tid),
                    "match_source": src,
                    "candidate_confidence": round(float(cand.confidence[local_i]), 6),
                    "bounding_box": cand.boxes[local_i].tolist(),
                    "mask_area": int(comp_mask.sum()),
                })

            writer.write_frame(r["clip"], r["frame"], r["frame_index"], out, rows)
            timing["write_s"] += time.time() - t2
            timing["n_frames"] += 1

        if log:
            print(f"    [predict] {clip} done "
                  f"({len(mt.tracks)} tracks still active at clip end - expected, "
                  "the clip simply ended)", file=log, flush=True)

    writer.close()
    timing["total_s"] = round(time.time() - t_start, 2)
    return {
        "n_frames": timing["n_frames"],
        "n_associated_strong": n_associated,
        "n_new_tracks": n_new_tracks,
        "n_terminations": n_terminated,
        "timing": timing,
    }
