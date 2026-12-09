"""Frozen final-baseline configuration.

This is the selected method's configuration, finalised from Experiments 1-5
- not a parameter search. The defaults below MUST NOT be changed to chase a
better validation number; an explicit ``--config`` override is supported for
one-off variants, but any run using it is a *variant*, not "the final
baseline" (see ``run_pipeline.py`` / ``run_predict.py`` printing a WARNING
banner whenever the loaded config differs from these frozen defaults).

Ported into ``Open-set-M2F/tracking/`` from the standalone ``final_baseline/``
package unchanged except for one generalisation: ``score_maps_dir``/
``out_dir``/``preds_root`` are no longer hardcoded to the val split - they
default to ``None`` and are resolved per ``split`` by
``resolve_split_defaults()`` below, so the exact same frozen method (and this
same code) now also runs on ``split="test"``. ``EXPECTED_MANIFEST_TOTALS``
and ``EXPECTED_REFERENCE`` remain val-only reference numbers (test has no
established reference yet); the CLIs only gate on them when ``split=="val"``.

Provenance of each constant:
  - low_threshold, strong_threshold: Experiment 2's selected two-threshold
    hysteresis operating point ("component-level hysteresis" - the low
    threshold delineates the full candidate mask; a component is only
    accepted if its own max score clears the strong threshold), carried
    unchanged through Experiments 4-5.
  - tracker.* / kalman.*: Experiment 4's frozen SORT-style tracker defaults
    (documented initial values, never tuned), reused unchanged by
    Experiment 5 and here. weak_continuation is fixed False - Experiment 4's
    "condition A" / Experiment 5's "strong-only" branch, which both
    experiments' own comparisons kept as the recommended reference over
    weak-candidate continuation (MOTA regressed in every tested variant).
  - evaluation.*: Experiment 3/4's corrected ZIP evaluation + FV conventions.
  - min_track_length, max_gap: a later, deliberate addition (NOT part of the
    original Experiments 1-5 selection) - a non-causal post-filter over the
    tracker's saved output (``baseline.track_filter``) that deletes any
    instance not part of a run of >= min_track_length frames with gaps
    <= max_gap between them. Selected via a 50-point sweep over both
    parameters optimizing pooled MOTA (see knut-variant-sweep-track-filter
    in project memory); min_track_length=10, max_gap=0 (require 10 literally
    back-to-back detections) was explicitly chosen by the project owner from
    that sweep - not the sweep's own single best-MOTA point (min_length=20,
    max_gap=1) - after being shown the full recall/MT-PT-ML trade-off table.
    min_track_length=1 (any max_gap) is a no-op and exactly reproduces the
    pre-filter tracker output - this is what the ORIGINAL Experiments 1-5
    baseline is equivalent to.
"""
from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

# ---- frozen selected-method constants (do not tune) ----------------------
LOW_THRESHOLD = 0.0
STRONG_THRESHOLD = 0.6113146551724131
MAX_INSTANCES_PER_FRAME = None  # unlimited - NOT part of the frozen method; see Config docstring
MIN_TRACK_LENGTH = 10  # frozen post-filter: delete instances not part of a >=10-frame run
MAX_GAP = 0             # ...where "run" means gaps <=0, i.e. literally back-to-back detections
ASSOCIATION_IOU_GATE = 0.30
MAX_AGE_FRAMES = 5
WEAK_CONTINUATION = False

EVAL_MASK_IOU_THRESHOLD = 0.50
FV_PRIMARY_IOU = 0.75
FV_PRIMARY_OPERATOR = ">"
FV_DIAGNOSTIC_IOU = 0.50
FV_DIAGNOSTIC_OPERATOR = ">="
FV_SIZE_SMALL_MAX = 42.0     # exclusive upper bound of "small"
FV_SIZE_HUGE_MIN = 85.0      # inclusive upper bound of "middle" / exclusive lower bound of "huge"
AREA_BIN_EDGES = [0.0, 68.0, 550.0, 1268.0, float("inf")]  # Experiment 1 frozen size bins

EXPECTED_MANIFEST_TOTALS = {
    "n_clips": 14,
    "n_frames": 1798,
    "total_gt_instances": 1870,
    "n_normal_only_frames": 156,
    "n_trajectories": 18,
}

# Reference for the frozen configuration (strong-only tracking @
# strong=0.6113146551724131, THEN the min_track_length=10/max_gap=0
# post-filter) - the final baseline must reproduce this exactly.
# Bootstrapped from an actual run of this exact code (2026-09-15), not
# hand-derived - read any value NOT listed here from an existing
# results.json rather than a rounded display value (per the task's
# instruction).
#
# For historical comparison, the PRE-FILTER (min_track_length=1) strong-only
# reference from Experiments 4-5 was:
#   TP=825, FP=1245, FN=1045, IDSW=68, MT=3, PT=9, ML=6,
#   precision=0.39855072463768115, recall=0.4411764705882353,
#   f1=0.4187817258883249, MOTA=-0.2609625668449198,
#   MOTP=1.6005651006476644, normalized_mismatch_rate=0.03636363636363636,
#   fp_on_normal_frames=64, n_normal_frames=156,
#   fp_per_normal_frame=0.41025641025641024,
#   fv_primary_mean_incl_never=0.4712479294436829
# (still reproducible by setting min_track_length=1 in an explicit --config
# override - a VARIANT, not the frozen baseline, per is_frozen_baseline()).
EXPECTED_REFERENCE = {
    "TP": 558, "FP": 328, "FN": 1312, "IDSW": 3,
    "MT": 1, "PT": 8, "ML": 9,
    "precision": 0.6297968397291196,
    "recall": 0.2983957219251337,
    "f1": 0.40493468795355586,
    "MOTA": 0.12139037433155075,
    "MOTP": 1.540839751936952,
    "normalized_mismatch_rate": 0.0016042780748663102,
    "fp_on_normal_frames": 0,
    "n_normal_frames": 156,
    "fp_per_normal_frame": 0.0,
    "fv_primary_mean_incl_never": 0.06816909418027212,
}


@dataclass
class KalmanConfig:
    """Constant-velocity Kalman filter on box center + size.

    State x = [cx, cy, w, h, vx, vy] (6-D; velocity only on the center; w, h
    are filtered but not differentiated - a deliberately simple SORT-style
    model, not the scale/aspect-ratio parametrisation of the original SORT
    paper). Measurement z = [cx, cy, w, h] (tight bounding box of the
    candidate mask). Box convention: [x1, y1, x2, y2], both endpoints
    inclusive. Transition uses dt = elapsed frame_index steps since the
    track's last update (>= 1).
    """
    q_pos: float = 1.0
    q_size: float = 1.0
    q_vel: float = 5.0
    r_pos: float = 5.0
    r_size: float = 10.0
    p0_pos: float = 10.0
    p0_size: float = 10.0
    p0_vel: float = 1000.0


@dataclass
class TrackerConfig:
    """SORT-style (not standard SORT) causal box tracker, strong-only.

    Retention: a track survives while
    (current_frame_index - last_observation_frame_index) <= max_age_frames;
    it is terminated (removed, id never reused within the clip) at the START
    of processing a frame where that gap first EXCEEDS max_age_frames -
    applied BEFORE association, exactly as in Experiments 4-5. Counts
    frame-INDEX increments (a hole in the frame_index sequence counts toward
    the gap).
    """
    kalman: KalmanConfig = field(default_factory=KalmanConfig)
    association_iou_gate: float = ASSOCIATION_IOU_GATE
    max_age_frames: int = MAX_AGE_FRAMES
    weak_continuation: bool = WEAK_CONTINUATION


@dataclass
class EvaluationConfig:
    mask_iou_threshold: float = EVAL_MASK_IOU_THRESHOLD
    fv_primary_iou: float = FV_PRIMARY_IOU
    fv_primary_operator: str = FV_PRIMARY_OPERATOR
    fv_diagnostic_iou: float = FV_DIAGNOSTIC_IOU
    fv_diagnostic_operator: str = FV_DIAGNOSTIC_OPERATOR
    fv_size_small_max: float = FV_SIZE_SMALL_MAX
    fv_size_huge_min: float = FV_SIZE_HUGE_MIN
    area_bin_edges: List[float] = field(default_factory=lambda: list(AREA_BIN_EDGES))


@dataclass
class Config:
    # inputs (podman mount layout by default; override with plain host paths
    # for a non-podman / non-default layout). ``score_maps_dir``,
    # ``out_dir`` and ``preds_root`` default to None here and are resolved
    # per ``split`` by ``resolve_split_defaults()`` (called by every CLI
    # after parsing ``--split``) rather than being hardcoded to val - this is
    # the only change needed to run the same frozen method on ``split="test"``.
    manifest_json: Optional[str] = None
    knut_dir: str = "/datasets/knut"
    score_maps_dir: Optional[str] = None
    split: str = "val"

    expected_shape: Tuple[int, int] = (480, 768)
    on_shape_mismatch: str = "error"

    low_threshold: float = LOW_THRESHOLD
    strong_threshold: float = STRONG_THRESHOLD
    # Not part of the frozen selected method (Experiments 1-5 never searched
    # over this). Optional per-frame cap on the number of accepted (strong)
    # components emitted, keeping only the highest-confidence ones - a blunt
    # FP-suppression lever for one-off VARIANT runs. None = unlimited, the
    # frozen baseline's behaviour. See ``baseline.extraction.extract_candidates``.
    max_instances_per_frame: Optional[int] = MAX_INSTANCES_PER_FRAME

    # Frozen post-filter (see module docstring above and baseline/track_filter.py):
    # deletes any predicted instance that is not part of a run of
    # >= min_track_length frames with internal gaps <= max_gap. min_track_length=1
    # disables the filter entirely (byte-identical to the pre-filter tracker output).
    min_track_length: int = MIN_TRACK_LENGTH
    max_gap: int = MAX_GAP

    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    out_dir: Optional[str] = None
    preds_root: Optional[str] = None
    n_overlay_examples: int = 6

    def resolve_split_defaults(self) -> None:
        """Fill in ``score_maps_dir``/``out_dir``/``preds_root`` from
        ``self.split`` wherever the caller left them unset (None). Safe to
        call unconditionally - never overwrites an explicit override (e.g.
        from ``--score-maps-dir``/``--out-dir``/``--preds-root``)."""
        if self.score_maps_dir is None:
            self.score_maps_dir = f"path/to/uno/inference/knut_{self.split}/anomaly_maps"
        if self.out_dir is None:
            self.out_dir = f"path/to/uno/tracking/knut_{self.split}/results"
        if self.preds_root is None:
            self.preds_root = f"path/to/uno/tracking/knut_{self.split}/predictions"

    def is_frozen_baseline(self) -> bool:
        """True iff every tunable setting matches the frozen defaults above -
        used to label a run as "the final baseline" vs. an explicitly
        overridden "variant"."""
        default = Config()
        return (
            self.low_threshold == default.low_threshold
            and self.strong_threshold == default.strong_threshold
            and self.max_instances_per_frame == default.max_instances_per_frame
            and self.min_track_length == default.min_track_length
            and self.max_gap == default.max_gap
            and self.tracker == default.tracker
            and self.evaluation == default.evaluation
        )

    def save(self, path: str) -> None:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        d = dataclasses.asdict(self)
        d["expected_shape"] = list(d["expected_shape"])
        d["evaluation"]["area_bin_edges"] = [
            None if x == float("inf") else x for x in d["evaluation"]["area_bin_edges"]
        ]
        if path.endswith((".yaml", ".yml")) and yaml is not None:
            yaml.safe_dump(d, open(path, "w"), sort_keys=False)
        else:
            json.dump(d, open(path, "w"), indent=2)

    @classmethod
    def load(cls, path: str) -> "Config":
        raw = (yaml.safe_load(open(path)) if path.endswith((".yaml", ".yml")) and yaml
               else json.load(open(path)))
        raw = dict(raw)
        if "tracker" in raw:
            tk = dict(raw["tracker"])
            if "kalman" in tk:
                tk["kalman"] = KalmanConfig(**tk["kalman"])
            raw["tracker"] = TrackerConfig(**tk)
        if "evaluation" in raw:
            ev = dict(raw["evaluation"])
            if "area_bin_edges" in ev:
                ev["area_bin_edges"] = [float("inf") if x is None else float(x)
                                        for x in ev["area_bin_edges"]]
            raw["evaluation"] = EvaluationConfig(**ev)
        if "expected_shape" in raw:
            raw["expected_shape"] = tuple(raw["expected_shape"])
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in known})
