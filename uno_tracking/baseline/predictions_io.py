"""Persist tracker output: an integer track-id label map per evaluated frame
(including an explicit all-zero map for frames with no emitted instances)
plus companion metadata - never encoding identity in pixel values beyond the
label map itself, never as uint8 (adapted from
``experiment4_tracking/exp4/predictions_io.py``, with the metadata schema
widened to the final baseline's required field names).

Predictions are stored separately from every historical experiment's
outputs (default: ``scratch/final_baseline_predictions/`` next to this
package, never under ``experiment{1..5}_*/``). Evaluation always reads back
these saved files (never the in-memory tracker state), so serialization is
exercised by every real-data run, not just the synthetic tests.
"""
from __future__ import annotations

import csv
import json
import os
from typing import Dict, List

import numpy as np

# Folder name the KnUT evaluation protocol expects: <prediction_path>/tracking_<model_name>/
PRED_SUBDIR = "tracking_uno"

_ID_DTYPE = np.uint32  # never uint8 - persistent per-clip track ids must survive > 255

_META_FIELDS = [
    "clip_id", "frame_id", "frame_index", "track_id",
    "candidate_confidence", "bounding_box", "mask_area", "match_source",
]


class PredictionWriter:
    def __init__(self, out_dir: str):
        self.out_dir = out_dir
        self.pred_dir = os.path.join(out_dir, PRED_SUBDIR)
        os.makedirs(self.pred_dir, exist_ok=True)
        self._meta_path = os.path.join(out_dir, "metadata.csv")
        self._f = open(self._meta_path, "w", newline="")
        self._w = csv.DictWriter(self._f, fieldnames=_META_FIELDS)
        self._w.writeheader()

    def write_frame(self, clip_id: str, frame_id: str, frame_index: int,
                    label_map: np.ndarray, rows: List[dict]) -> None:
        max_id = int(label_map.max(initial=0))
        if max_id > np.iinfo(_ID_DTYPE).max:
            raise OverflowError(
                f"{clip_id}/{frame_id}: track id {max_id} exceeds "
                f"{_ID_DTYPE.__name__} range ({np.iinfo(_ID_DTYPE).max}) - "
                "would silently wrap if written; refusing instead."
            )
        cdir = os.path.join(self.pred_dir, clip_id)
        os.makedirs(cdir, exist_ok=True)
        np.save(os.path.join(cdir, f"{frame_id}.npy"), label_map.astype(_ID_DTYPE))
        for r in rows:
            row = {"clip_id": clip_id, "frame_id": frame_id, "frame_index": frame_index, **r}
            row["bounding_box"] = json.dumps([round(float(v), 3) for v in row["bounding_box"]])
            self._w.writerow(row)

    def close(self) -> None:
        self._f.close()


def load_prediction(preds_root: str, clip_id: str, frame_id: str) -> np.ndarray:
    """Load one frame's saved track-id map. Fails loudly on a missing file -
    an explicitly-written all-zero array is a valid, distinct prediction and
    is never confused with "file absent"."""
    p = os.path.join(preds_root, PRED_SUBDIR, clip_id, f"{frame_id}.npy")
    if not os.path.isfile(p):
        raise FileNotFoundError(
            f"missing prediction file: {p} (an explicit empty prediction must still "
            "be written as an all-zero array - this is a real gap, not treated as empty)")
    return np.load(p).astype(np.int64)


def load_metadata(preds_root: str) -> List[dict]:
    path = os.path.join(preds_root, "metadata.csv")
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["bounding_box"] = json.loads(r["bounding_box"])
    return rows
