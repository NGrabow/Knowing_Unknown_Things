"""Corrected ZIP tracking evaluation (finalised from Experiment 4-5).

Vendored, unchanged in logic, from
``experiment4_tracking/exp4/zip_evaluator_corrected.py`` (re-pointed at this
package's own ``matching`` module instead of a sibling `_deps` shim). This is
**"corrected ZIP evaluation"**, not a claim of equivalence to the original
``time_metrics_v2`` evaluator or to a reference-standard MOT implementation
(no HOTA / IDF1 / TrackEval here) - the matching protocol is deliberately
different: one-to-one, cardinality-first, IoU >= threshold, vs. the original
ZIP's any-positive-IoU / many-to-one behaviour.

Conventions preserved from Experiments 3-4 (see their READMEs for the fixes
that produced each one):

1. MT/PT/ML boundary: MT >= 0.8 coverage, PT is [0.2, 0.8) (0.2 itself is
   PT, not ML), ML < 0.2. Coverage uses visible annotated appearances.
2. Predicted ids are relabelled to compact 1..k via ``np.unique`` /
   ``np.searchsorted`` (cost O(n log k), k = distinct ids actually present) -
   never via ``np.zeros(id.max() + 1)`` - so a monotonically-growing per-clip
   track-id counter never blows up an allocation.
3. ID-switch memory persists across a frame where a GT id was visible but
   unmatched (occlusion/miss) - only a REAPPEARANCE with a different
   predicted id counts as a switch - and is CLEARED (no switch charged on
   the next match) across a frame_index gap that was never evaluated at all
   (missing GT/score input), since identity continuity across an unobserved
   frame is unverified. See ``ID_SWITCH_MEMORY_NOTE``.
4. Missing prediction files fail loudly (``predictions_io.load_prediction``
   raises ``FileNotFoundError``); an explicitly-empty (all-zero) prediction
   array is valid and processed normally.

MOTA = 1 - (FP + FN + IDSW) / (TP + FN); negative values are never clipped.
NA (``None``) for undefined ratios. Pooled across clips; centroid MOTP is
pooled by matched-pair count; normal-frame false positives are retained in
aggregation (never dropped).
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from .matching import iou_matrix, match

ID_SWITCH_MEMORY_NOTE = (
    "last_match[gt_id] persists across a frame where that GT was visible but "
    "unmatched (occlusion/miss) - only a REAPPEARANCE with a different predicted "
    "id counts as a switch. It is CLEARED (no switch charged on the next match) "
    "across a frame_index gap that was never evaluated at all (missing GT/score "
    "input), since identity continuity across an unobserved frame is unverified."
)


def _safe(num, den):
    return (float(num) / float(den)) if den else None


def _ids(id_map: np.ndarray) -> List[int]:
    return [int(v) for v in np.unique(id_map) if v != 0]


def _relabel_compact(id_map: np.ndarray):
    """Compact arbitrary nonnegative ids to 1..k. Cost O(n log k), k = number of
    distinct nonzero ids actually present - NOT proportional to the largest id
    value (a monotonically-growing per-clip track-id counter is safe)."""
    ids = np.unique(id_map)
    ids = ids[ids != 0]
    compact = np.zeros(id_map.shape, dtype=np.int64)
    if len(ids) == 0:
        return compact, []
    fg = id_map != 0
    compact[fg] = np.searchsorted(ids, id_map[fg]) + 1
    return compact, ids.tolist()


def _centroid(mask: np.ndarray):
    ys, xs = np.where(mask)
    return (float(xs.mean()), float(ys.mean())) if len(xs) else None


def evaluate_clip(frames: List[dict], clip: str, iou_thr: float = 0.50,
                  collect_diagnostics: bool = False) -> Dict:
    """frames: list of dicts with ``frame_index``, ``gt`` (HxW int, arbitrary
    small ids, bg 0), ``pred`` (HxW int, arbitrary nonneg track ids, bg 0;
    must not be ``None`` - callers resolve missing files via
    ``predictions_io.load_prediction``, which raises loudly).

    If ``collect_diagnostics`` is set, also returns ``frame_rows`` (per-frame
    TP/FP/FN, reused - not recomputed - by the detection diagnostics) and
    ``per_gt_rows`` (per visible GT appearance: area + matched flag + how
    many GT were in that frame, for size-bin / multi-GT recall)."""
    TP = FP = FN = IDSW = 0
    motp = []
    gt_visible: Dict[int, int] = {}
    gt_matched: Dict[int, int] = {}
    last_match: Dict[int, int] = {}
    n_gap_resets = 0
    frame_rows: List[dict] = []
    per_gt_rows: List[dict] = []

    frames_sorted = sorted(frames, key=lambda f: f["frame_index"])
    prev_fi = None
    for fr in frames_sorted:
        fi = fr["frame_index"]
        if prev_fi is not None and fi - prev_fi != 1:
            last_match.clear()      # unevaluated gap - identity continuity unverified
            n_gap_resets += 1
        prev_fi = fi

        gt_map = fr["gt"]
        pred_map = fr["pred"]
        if pred_map is None:
            raise ValueError(f"{clip}/frame {fi}: prediction is None - callers must "
                             "raise on missing files, not pass None silently")

        gids = _ids(gt_map)
        gareas = {g: int((gt_map == g).sum()) for g in gids} if collect_diagnostics else {}
        for g in gids:
            gt_visible[g] = gt_visible.get(g, 0) + 1

        pred_compact, pred_ids = _relabel_compact(pred_map)
        n_pred = len(pred_ids)
        f_tp = f_fp = f_fn = 0
        matched_gj = set()
        matched_pred_ids: List[int] = []

        if not gids and n_pred == 0:
            pass
        elif not gids:
            FP += n_pred
            f_fp = n_pred
        elif n_pred == 0:
            FN += len(gids)
            f_fn = len(gids)
        else:
            iou = iou_matrix(pred_compact, n_pred, gt_map, gids)
            pairs, _ = match(iou, iou_thr)
            for pi, gj in pairs:
                g = gids[gj]
                p_real_id = pred_ids[pi]
                TP += 1
                matched_gj.add(gj)
                gt_matched[g] = gt_matched.get(g, 0) + 1
                gc = _centroid(gt_map == g)
                pc = _centroid(pred_map == p_real_id)
                if gc and pc:
                    motp.append(float(np.hypot(gc[0] - pc[0], gc[1] - pc[1])))
                if g in last_match and last_match[g] != p_real_id:
                    IDSW += 1
                last_match[g] = p_real_id
                matched_pred_ids.append(p_real_id)
            f_tp = len(pairs)
            f_fp = n_pred - len(pairs)
            f_fn = len(gids) - len(pairs)
            FP += f_fp
            FN += f_fn

        if collect_diagnostics:
            frame_rows.append(dict(clip=clip, frame_index=fi, n_pred=n_pred, n_gt=len(gids),
                                   tp=f_tp, fp=f_fp, fn=f_fn,
                                   pred_ids=list(pred_ids), matched_pred_ids=matched_pred_ids))
            for gj, g in enumerate(gids):
                per_gt_rows.append(dict(clip=clip, gt_id=g, frame_index=fi,
                                        area_px=gareas[g], matched=gj in matched_gj,
                                        n_gt_in_frame=len(gids)))

    gt_total = sum(gt_visible.values())
    mota = (1.0 - (FP + FN + IDSW) / gt_total) if gt_total else None
    mt = pt = ml = 0
    for g, vis in gt_visible.items():
        cov = gt_matched.get(g, 0) / vis if vis else 0.0
        if cov >= 0.8:
            mt += 1
        elif cov >= 0.2:          # PT is [0.2, 0.8) - exactly 0.2 -> PT, not ML
            pt += 1
        else:
            ml += 1

    return dict(
        clip=clip, n_frames=len(frames_sorted),
        TP=TP, FP=FP, FN=FN, IDSW=IDSW, gt_total=gt_total,
        MOTA=mota, MOTP=_safe(sum(motp), len(motp)),
        precision=_safe(TP, TP + FP), recall=_safe(TP, TP + FN),
        normalized_mismatch_rate=_safe(IDSW, gt_total),
        MT=mt, PT=pt, ML=ml, n_gt_ids=len(gt_visible), n_gap_resets=n_gap_resets,
        gt_visible_frames=dict(sorted(gt_visible.items())),
        gt_matched_frames=dict(sorted(gt_matched.items())),
        frame_rows=frame_rows, per_gt_rows=per_gt_rows,
    )


def aggregate(clip_results: List[Dict]) -> Dict:
    keys = ("TP", "FP", "FN", "IDSW", "gt_total", "MT", "PT", "ML")
    tot = {k: sum(int(r[k]) for r in clip_results) for k in keys}
    motp_num = motp_den = 0.0
    for r in clip_results:
        if r["MOTP"] is not None:
            motp_num += r["MOTP"] * r["TP"]
            motp_den += r["TP"]
    g = tot["gt_total"]
    return dict(
        n_clips=len(clip_results), **tot,
        MOTA=(1.0 - (tot["FP"] + tot["FN"] + tot["IDSW"]) / g) if g else None,
        MOTP=_safe(motp_num, motp_den),
        precision=_safe(tot["TP"], tot["TP"] + tot["FP"]),
        recall=_safe(tot["TP"], tot["TP"] + tot["FN"]),
        normalized_mismatch_rate=_safe(tot["IDSW"], g),
        protocol_label="corrected ZIP evaluation (finalised from Experiments 3-4) - "
                       "one-to-one, cardinality-first, IoU >= threshold; NOT equivalent "
                       "to the original evaluator or a reference-standard MOT implementation",
    )


def evaluate(clips: Dict[str, List[dict]], iou_thr: float = 0.50,
            collect_diagnostics: bool = False) -> Dict:
    per_clip = [evaluate_clip(frs, c, iou_thr, collect_diagnostics) for c, frs in sorted(clips.items())]
    return {"per_clip": per_clip, "aggregate": aggregate(per_clip)}
