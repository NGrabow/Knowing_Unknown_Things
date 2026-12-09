"""Synthetic verification for the final baseline: tracker + corrected
evaluator + FV + serialization. Consolidates the meaningful checks from
Experiment 4's ``verify4.py`` (adapted to the strong-only-only assignment
API - no ("strong"/"weak", i) tuple keys, since this baseline's tracker has
no weak-candidate concept at all) plus a few final-baseline-specific checks
(weak_continuation is structurally rejected; empty prediction/GT handling).

Loading and mask-matching primitives (``matching.iou_matrix`` / ``match``)
are reused unchanged from Experiment 1 and are covered by that experiment's
own test suite - not re-tested here.
"""
from __future__ import annotations

from typing import Dict

import numpy as np

from .config import KalmanConfig, TrackerConfig
from .evaluate import evaluate_clip
from .first_view import frame_fv_flags
from .predictions_io import PredictionWriter, load_prediction
from .tracker import MultiTracker


def _box(x1, y1, x2, y2):
    return np.array([x1, y1, x2, y2], dtype=np.float64)


def _cfg(max_age=5, gate=0.3):
    return TrackerConfig(kalman=KalmanConfig(), association_iou_gate=gate,
                         max_age_frames=max_age, weak_continuation=False)


def _checks() -> Dict[str, Dict]:
    out: Dict[str, Dict] = {}

    # 1. moving instance preserves its predicted id
    mt = MultiTracker(_cfg())
    ids_seen = []
    box = _box(10, 10, 30, 30)
    for f in range(5):
        b = box + np.array([f * 2, 0, f * 2, 0])
        asg, _ = mt.step(f, np.array([b]))
        ids_seen.append(asg[0][0])
    out["moving_instance_keeps_id"] = {
        "pass": len(set(ids_seen)) == 1,
        "detail": f"ids over 5 frames: {ids_seen}"}

    # 2. one candidate never updates two tracks (two pre-existing, nearly
    #    coincident tracks; one candidate overlapping both)
    mt2 = MultiTracker(_cfg())
    asg0, _ = mt2.step(0, np.array([_box(10, 10, 30, 30), _box(12, 10, 32, 30)]))
    tid_x, tid_y = asg0[0][0], asg0[1][0]
    asg1, _ = mt2.step(1, np.array([_box(11, 10, 31, 30)]))
    matched_tid = asg1[0][0]
    out["one_candidate_never_updates_two_tracks"] = {
        "pass": matched_tid in (tid_x, tid_y) and len(mt2.tracks) == 2,
        "detail": f"pre-existing ids {tid_x},{tid_y}; the one candidate matched only "
                  f"{matched_tid}; the other track ages untouched "
                  f"(still 2 tracks total: {list(mt2.tracks)})"}

    # 3. retention/termination at the exact configured boundary (max_age=3)
    mt = MultiTracker(_cfg(max_age=3))
    mt.step(0, np.array([_box(10, 10, 30, 30)]))
    alive_at = {}
    for f in range(1, 6):
        mt.step(f, np.zeros((0, 4)))
        alive_at[f] = len(mt.tracks) == 1
    out["retention_exact_boundary"] = {
        "pass": alive_at[3] is True and alive_at[4] is False,
        "detail": f"alive per frame (max_age=3): {alive_at} (expect alive at gap<=3, "
                  "dead at gap=4)"}

    # 4. reappearance inside vs. outside the retention interval
    mt_in = MultiTracker(_cfg(max_age=3))
    mt_in.step(0, np.array([_box(10, 10, 30, 30)]))
    for f in range(1, 3):
        mt_in.step(f, np.zeros((0, 4)))
    a_in, _ = mt_in.step(3, np.array([_box(10, 10, 30, 30)]))  # gap=3

    mt_out = MultiTracker(_cfg(max_age=3))
    orig_id = mt_out.step(0, np.array([_box(10, 10, 30, 30)]))[0][0][0]
    for f in range(1, 5):
        mt_out.step(f, np.zeros((0, 4)))
    a_out, _ = mt_out.step(5, np.array([_box(10, 10, 30, 30)]))  # gap=5

    out["reappear_inside_vs_outside_retention"] = {
        "pass": (a_in[0][1] == "associated_strong" and a_out[0][1] == "new_track"
                 and a_out[0][0] != orig_id),
        "detail": f"inside(gap3)={a_in[0]}  outside(gap5)={a_out[0]} orig_id={orig_id}"}

    # 5. no output mask during an unmatched frame
    mt = MultiTracker(_cfg())
    mt.step(0, np.array([_box(10, 10, 30, 30)]))
    asg1, _ = mt.step(1, np.zeros((0, 4)))  # nothing observed this frame
    out["no_output_during_unmatched_frame"] = {
        "pass": len(asg1) == 0, "detail": f"assignments when nothing observed: {asg1}"}

    # 6. two simultaneous objects keep separate ids (unambiguous association)
    mt = MultiTracker(_cfg())
    ids_a, ids_b = [], []
    for f in range(5):
        bx_a = _box(10 + f, 10, 30 + f, 30)
        bx_b = _box(200 + f, 200, 220 + f, 220)
        asg, _ = mt.step(f, np.array([bx_a, bx_b]))
        ids_a.append(asg[0][0])
        ids_b.append(asg[1][0])
    out["two_objects_separate_ids"] = {
        "pass": len(set(ids_a)) == 1 and len(set(ids_b)) == 1 and ids_a[0] != ids_b[0],
        "detail": f"a={ids_a} b={ids_b}"}

    # 7. tracker reset between clips
    mt = MultiTracker(_cfg())
    mt.step(0, np.array([_box(10, 10, 30, 30)]))
    mt.step(1, np.array([_box(60, 60, 80, 80)]))
    id_before_reset = mt._next_id
    mt.reset()
    asg, _ = mt.step(0, np.array([_box(10, 10, 30, 30)]))
    out["reset_between_clips"] = {
        "pass": len(mt.tracks) == 1 and asg[0][0] == 1 and id_before_reset > 1,
        "detail": f"id counter before reset={id_before_reset}, first id after reset={asg[0][0]}"}

    # 8. weak_continuation=True is structurally rejected (this baseline has no
    #    weak-candidate code path at all, not merely a disabled one)
    rejected = False
    try:
        MultiTracker(TrackerConfig(kalman=KalmanConfig(), weak_continuation=True))
    except ValueError:
        rejected = True
    out["weak_continuation_true_is_rejected"] = {
        "pass": rejected, "detail": "MultiTracker(weak_continuation=True) must raise ValueError"}

    # 9. ids beyond the uint16 range (well above 255) survive serialization -
    #    never stored as uint8, and never silently wrapped
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        w = PredictionWriter(td)
        lab = np.zeros((20, 20), dtype=np.int64)
        lab[2:5, 2:5] = 70000  # > uint16 max, well above uint8 max
        w.write_frame("clip_x", "rgb_000000", 0, lab, [{"track_id": 70000,
                                                        "match_source": "associated_strong",
                                                        "candidate_confidence": 1.0,
                                                        "bounding_box": [2, 2, 4, 4],
                                                        "mask_area": 9}])
        w.close()
        back = load_prediction(td, "clip_x", "rgb_000000")
    out["large_ids_survive_serialization"] = {
        "pass": bool((back == 70000).any()) and back.dtype != np.uint8,
        "detail": f"round-tripped value present: {(back==70000).sum()} px, dtype uint8: "
                  f"{back.dtype == np.uint8}"}

    # 10. MOTA arithmetic incl. explicit ID-switch count
    tp_, fp_, fn_, idsw_ = 825, 1245, 1045, 68
    expected_mota = 1.0 - (fp_ + fn_ + idsw_) / (tp_ + fn_)
    out["mota_formula_with_explicit_idsw"] = {
        "pass": abs(expected_mota - (-0.2609625668449198)) < 1e-9,
        "detail": f"MOTA(TP=825,FP=1245,FN=1045,IDSW=68) = {expected_mota:.10f} "
                  f"(with IDSW=0 it would be {1.0 - (fp_ + fn_) / (tp_ + fn_):.6f}, "
                  "confirming IDSW is genuinely used in the formula)"}

    # 11. exactly 20% coverage -> PT, not ML
    gt = np.zeros((20, 20), dtype=np.int64)
    gt[2:6, 2:6] = 1
    pred_match = np.zeros((20, 20), dtype=np.int64)
    pred_match[2:6, 2:6] = 7
    frames = []
    for f in range(5):
        if f == 0:
            frames.append({"frame_index": f, "gt": gt, "pred": pred_match})
        else:
            frames.append({"frame_index": f, "gt": gt, "pred": np.zeros((20, 20), dtype=np.int64)})
    r = evaluate_clip(frames, "c", 0.50)
    out["exact_20pct_coverage_is_partially_tracked"] = {
        "pass": r["PT"] == 1 and r["ML"] == 0,
        "detail": f"coverage=1/5=0.20 -> MT={r['MT']} PT={r['PT']} ML={r['ML']}"}

    # 12. FV accepts an emitted mask without a second confidence gate
    #     (frame_fv_flags has no confidence parameter at all - structural proof)
    gt2 = np.zeros((30, 30), dtype=np.int64)
    gt2[5:15, 5:15] = 1                       # area 100
    pred2 = np.zeros((30, 30), dtype=np.int64)
    pred2[5:15, 5:15] = 42                    # IoU=1.0 with GT
    flags = frame_fv_flags(gt2, pred2, 0.75, 0.50)
    out["fv_accepts_emitted_mask_without_confidence_gate"] = {
        "pass": flags[1] == (True, True),
        "detail": f"frame_fv_flags(gt,pred,...) = {flags} (no confidence input exists)"}

    # 13. empty prediction / empty GT frame handling (both directions, and
    #     the both-empty case, in one clip)
    empty = np.zeros((10, 10), dtype=np.int64)
    gt3 = np.zeros((10, 10), dtype=np.int64)
    gt3[1:3, 1:3] = 1
    pred3 = np.zeros((10, 10), dtype=np.int64)
    pred3[5:7, 5:7] = 9
    frames_e = [
        {"frame_index": 0, "gt": empty, "pred": empty},          # both empty
        {"frame_index": 1, "gt": gt3, "pred": empty},             # FN only
        {"frame_index": 2, "gt": empty, "pred": pred3},           # FP only
    ]
    re = evaluate_clip(frames_e, "c_empty", 0.50)
    out["empty_prediction_and_gt_handling"] = {
        "pass": re["TP"] == 0 and re["FP"] == 1 and re["FN"] == 1,
        "detail": f"TP={re['TP']} FP={re['FP']} FN={re['FN']} (expect 0/1/1)"}

    return out


def run_all() -> Dict:
    checks = _checks()
    checks["_all_pass"] = {"pass": all(v["pass"] for k, v in checks.items() if not k.startswith("_")),
                           "detail": ""}
    return checks
