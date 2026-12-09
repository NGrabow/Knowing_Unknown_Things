"""Final UNO anomaly tracking-and-segmentation baseline.

Method name: **UNO with component-level hysteresis, strong-only box
association** (tracker is SORT-style, not standard SORT), **and a
non-causal minimum-track-length post-filter**.

    cached raw UNO anomaly scores
        -> 8-connected components of score >= 0
        -> accept components whose maximum raw score >= strong threshold
        -> Kalman box prediction and one-to-one box-IoU association
        -> observed instance masks with persistent predicted IDs
        -> [NON-CAUSAL] delete instances not part of a run of
           >= min_track_length frames with gaps <= max_gap

The tracker (through the fourth arrow) consolidates the validated
implementation from Experiments 1-5 into one frozen, reproducible module -
a finalisation of a selected method, no algorithmic change made there to
improve validation results. Every tracker-side module is either vendored
verbatim from an experiment's source (provenance noted in its own
docstring) or newly written to remove the fragile-sibling-directory import
pattern (`_deps.py` + `sys.path` splicing) those experiments used - this
package needs no other experiment directory on `sys.path` to run. The
historical experiment directories (`experiment1_instances/` ..
`experiment5_bounded_continuation/`) are left untouched.

The post-filter (`track_filter.py`, the fifth arrow) was added later, as a
deliberate MOTA-optimizing choice made by the project owner from a 50-point
`min_track_length x max_gap` sweep (see `knut-variant-sweep-track-filter` in
project memory) - `min_track_length=1` disables it and exactly reproduces
the pre-filter Experiments 1-5 tracker output.

Frozen configuration (see ``config.py``):
    low_threshold=0.0, strong_threshold=0.6113146551724131
    min_track_length=10, max_gap=0   (non-causal post-filter)
    tracker: assoc_iou_gate=0.30, max_age_frames=5, weak_continuation=False
    kalman: q_pos=1.0 q_size=1.0 q_vel=5.0 r_pos=5.0 r_size=10.0
            p0_pos=10.0 p0_size=10.0 p0_vel=1000.0
    evaluation: mask_iou_threshold=0.50, fv_primary_iou=0.75 (>),
                fv_diagnostic_iou=0.50 (>=)
"""
from __future__ import annotations

__version__ = "2.0.0"  # 1.0.0 = pre-filter tracker only; 2.0.0 adds the
                        # frozen min_track_length=10/max_gap=0 post-filter
