"""Post-hoc non-causal track filter: delete short-lived instances.

Promoted into the frozen method (as of the min_track_length=10/max_gap=0
configuration) from an exploratory diagnostic - see
knut-variant-drop-untracked / knut-variant-require-consecutive /
knut-variant-min5 / knut-variant-sweep-track-filter in project memory for
the full derivation (a 50-point sweep over min_track_length x max_gap,
optimizing pooled MOTA on KNUT val).

A track's detections (sorted frame_index values) are split into maximal
CONTIGUOUS SEGMENTS: two consecutive detections stay in the same segment iff
the number of frames skipped between them ("gap size" = frame_index
difference - 1) is <= ``max_gap``. A segment is kept iff its length (number
of detections in it) is >= ``min_track_length``; frames in dropped segments
are deleted (mask pixels zeroed to background, metadata row dropped) even if
OTHER segments of the same track_id survive.

This is explicitly NON-CAUSAL: a track's eventual length/segment structure
is only known after ``baseline.tracker.MultiTracker`` has processed the
WHOLE clip. ``baseline/tracker.py`` itself is untouched and still emits
every strong candidate immediately with no confirmation delay - this module
is a separate post-processing stage applied to ALREADY-SAVED predictions
(between ``run_predict.py`` and ``run_evaluate.py`` / inside
``run_pipeline.py``), never inside the tracker's own per-frame loop.

At the frozen configuration (min_track_length=10, max_gap=0 - i.e. keep only
frames that are part of a run of >=10 LITERALLY back-to-back detections)
this is a substantial, deliberate precision/recall trade: see
knut-variant-sweep-track-filter for the full accounting (recall drops from
0.441 to ~0.30, three clips lose all their true positives entirely, MT
drops from 3 to 1) in exchange for pooled MOTA moving from -0.261 to
+0.121. That trade was made deliberately, not blindly - it is the frozen
choice, and the caveats remain fully documented (see report.md section on
this filter and the memory notes above), not silently accepted.
"""
from __future__ import annotations

import csv
import os
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np

from .predictions_io import _ID_DTYPE, _META_FIELDS, PRED_SUBDIR


def build_segments(frame_indices: List[int], max_gap: int) -> List[List[int]]:
    fi = sorted(frame_indices)
    segments = [[fi[0]]]
    for prev, nxt in zip(fi, fi[1:]):
        if nxt - prev - 1 <= max_gap:
            segments[-1].append(nxt)
        else:
            segments.append([nxt])
    return segments


def dropped_frames_for_track(frame_indices: List[int], min_track_length: int,
                             max_gap: int) -> List[int]:
    dropped = []
    for seg in build_segments(frame_indices, max_gap):
        if len(seg) < min_track_length:
            dropped.extend(seg)
    return dropped


def build_drop_set(track_frame_indices: Dict[Tuple[str, str], List[int]],
                    min_track_length: int, max_gap: int) -> set:
    """Returns a set of (clip_id, track_id, frame_index) triples to delete."""
    drop = set()
    for (clip_id, track_id), fis in track_frame_indices.items():
        for fi in dropped_frames_for_track(fis, min_track_length, max_gap):
            drop.add((clip_id, track_id, fi))
    return drop


def filter_predictions_in_place(preds_root: str, min_track_length: int, max_gap: int,
                                log=None) -> Dict:
    """Rewrite ``preds_root``'s tracking_uno/*.npy + metadata.csv IN PLACE,
    deleting every instance that fails the segment-length test above. Returns
    a summary dict (also useful for the report / run_config.json).

    ``min_track_length<=1`` is a no-op (every segment of length>=1 is kept
    trivially) - this is what makes the frozen default (before this
    configuration existed) and any ``min_track_length=1`` override
    byte-identical to the unfiltered tracker output.
    """
    meta_path = os.path.join(preds_root, "metadata.csv")
    with open(meta_path) as f:
        rows = list(csv.DictReader(f))

    track_frame_indices = defaultdict(list)
    for r in rows:
        track_frame_indices[(r["clip_id"], r["track_id"])].append(int(r["frame_index"]))
    n_total_tracks = len(track_frame_indices)

    if min_track_length <= 1:
        drop_set = set()
    else:
        drop_set = build_drop_set(track_frame_indices, min_track_length, max_gap)

    dropped_rows_by_clip = defaultdict(int)
    kept_rows = []
    for r in rows:
        key = (r["clip_id"], r["track_id"], int(r["frame_index"]))
        if key in drop_set:
            dropped_rows_by_clip[r["clip_id"]] += 1
        else:
            kept_rows.append(r)

    drop_ids_by_frame = defaultdict(set)
    for clip_id, track_id, fi in drop_set:
        drop_ids_by_frame[(clip_id, fi)].add(int(track_id))

    n_kept_tracks_frames = defaultdict(int)
    for r in kept_rows:
        n_kept_tracks_frames[(r["clip_id"], r["track_id"])] += 1
    n_kept_tracks = len(n_kept_tracks_frames)

    pred_dir = os.path.join(preds_root, PRED_SUBDIR)
    n_pixels_zeroed = 0
    if drop_set:
        # metadata.csv's (clip_id, frame_id) <-> frame_index correspondence is 1:1
        # per clip (established when the file was written) - use it to look up which
        # frame_index each saved .npy corresponds to, without re-deriving it from
        # the filename. Frames with zero predicted instances never appear in
        # metadata.csv at all (no rows written for them), but their .npy is already
        # all-zero, so skipping them is correct, not a gap.
        frame_id_to_index = {}
        for r in rows:
            frame_id_to_index[(r["clip_id"], r["frame_id"])] = int(r["frame_index"])
        for clip_id in sorted(os.listdir(pred_dir)):
            clip_dir = os.path.join(pred_dir, clip_id)
            for fname in sorted(os.listdir(clip_dir)):
                if not fname.endswith(".npy"):
                    continue
                frame_id = fname[:-4]
                fi = frame_id_to_index.get((clip_id, frame_id))
                if fi is None:
                    continue  # no instances were ever emitted for this frame
                drop_ids = drop_ids_by_frame.get((clip_id, fi))
                if not drop_ids:
                    continue
                p = os.path.join(clip_dir, fname)
                arr = np.load(p)
                mask = np.isin(arr, list(drop_ids))
                if mask.any():
                    n_pixels_zeroed += int(mask.sum())
                    arr = arr.copy()
                    arr[mask] = 0
                    np.save(p, arr.astype(_ID_DTYPE))

    with open(meta_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_META_FIELDS)
        w.writeheader()
        for r in kept_rows:
            w.writerow(dict(r))

    summary = {
        "min_track_length": min_track_length, "max_gap": max_gap,
        "n_total_tracks": n_total_tracks, "n_kept_tracks": n_kept_tracks,
        "n_dropped_tracks": n_total_tracks - n_kept_tracks,
        "n_total_rows": len(rows), "n_kept_rows": len(kept_rows),
        "n_dropped_rows": len(rows) - len(kept_rows),
        "n_mask_pixels_zeroed": n_pixels_zeroed,
        "dropped_rows_by_clip": dict(dropped_rows_by_clip),
    }
    if log:
        print(f"    [filter] min_track_length={min_track_length} max_gap={max_gap}: "
              f"{summary['n_dropped_tracks']}/{n_total_tracks} tracks dropped, "
              f"{summary['n_dropped_rows']}/{len(rows)} mask-rows dropped", file=log, flush=True)
    return summary
