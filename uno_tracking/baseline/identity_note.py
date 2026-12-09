"""Annotation identity caveat for clip_ood_108/GT2 and clip_ood_40/GT1.

Vendored as static data (not a live re-read of another experiment's output
directory, to avoid this package depending on
``experiment3_temporal_audit``/``experiment4_tracking`` being mounted at
runtime). The audit numbers below are copied verbatim from Experiment 3's
identity audit as re-confirmed by Experiment 4 and Experiment 5
(``experiment3_temporal_audit/outputs/knut_val/input_temporal_validation.json``
-> ``gt_identity_audit`` -> trajectories for these two ids; also reproduced
in ``experiment5_bounded_continuation/outputs/knut_val/identity_note.json``).
No KNUT annotation documentation, class map, or per-id provenance exists to
confirm persistent identity for either trajectory - this note is NOT
silently resolved here; it is carried through unchanged and flagged in every
table that includes one of these two trajectories.
"""
from __future__ import annotations

from typing import Dict

FLAGGED = [("clip_ood_108", 2), ("clip_ood_40", 1)]

# Verbatim provenance: experiment3_temporal_audit/outputs/knut_val/
#   input_temporal_validation.json -> gt_identity_audit -> trajectories
_AUDIT: Dict[str, dict] = {
    "clip_ood_108/2": {
        "clip": "clip_ood_108", "gt_id": 2, "first_frame": 0, "last_frame": 255,
        "n_visible_frames": 245, "span_frames": 256, "occluded_gap_frames": 11,
        "max_centroid_jump_px": 50.7, "frac_frames_fragmented": 0.016,
        "area_min": 1, "area_median": 61, "area_max": 21209,
        "identity_flag": "ambiguous",
    },
    "clip_ood_40/1": {
        "clip": "clip_ood_40", "gt_id": 1, "first_frame": 0, "last_frame": 131,
        "n_visible_frames": 132, "span_frames": 132, "occluded_gap_frames": 0,
        "max_centroid_jump_px": 75.2, "frac_frames_fragmented": 0.0,
        "area_min": 631, "area_median": 1964, "area_max": 29265,
        "identity_flag": "ambiguous",
    },
}


def build_identity_note() -> Dict:
    note_lines = []
    for clip, gid in FLAGGED:
        t = _AUDIT[f"{clip}/{gid}"]
        note_lines.append(
            f"{clip}/GT{gid}: {t['n_visible_frames']} visible frames over a "
            f"{t['span_frames']}-frame span, {t['occluded_gap_frames']} gap frame(s), "
            f"max centroid jump {t['max_centroid_jump_px']} px, "
            f"{t['frac_frames_fragmented']*100:.1f}% frames with fragmented annotation "
            f"(>3 connected regions for one id). No KNUT annotation documentation, class "
            f"map, or per-id provenance exists to confirm these are the SAME physical "
            f"object throughout (vs. e.g. re-used id after the original object left frame). "
            f"Smooth motion alone is NOT treated as proof. Verdict: **UNVERIFIED / "
            f"PROVISIONAL** - carried through as-is (no relabelling), flagged in every "
            f"table that includes this trajectory."
        )
    return {
        "flagged": [f"{c}/{g}" for c, g in FLAGGED],
        "note": " ".join(note_lines),
        "detail": dict(_AUDIT),
        "conclusion": (
            "Persistent identity for clip_ood_108/GT2 and clip_ood_40/GT1 could not be "
            "formally verified (no annotation documentation ships with KNUT). Framewise "
            "detection metrics (instance F1, size-bin recall, FP/normal-frame) remain fully "
            "valid regardless, since they do not depend on GT identity continuity. Tracking "
            "metrics that DO depend on it (MOTA, MOTP, ID-switches, MT/PT/ML, FV) are reported "
            "for these two trajectories but labelled PROVISIONAL."
        ),
    }
