"""Corrected first-view (FV) applied to the tracker's ACTUAL EMITTED predictions.

Vendored, unchanged in logic, from
``experiment4_tracking/exp4/first_view.py`` (re-pointed at this package's own
modules). A prediction the tracker deliberately emitted is evaluated purely
by the declared mask-matching rule (primary IoU > 0.75 strict, diagnostic
IoU >= 0.50), with NO second confidence gate - ``frame_fv_flags`` below has
no confidence parameter at all.

Preserved: FV = 1 - (first_detection - first_visible) / (last_visible - first_visible);
never-detected -> -1, kept in the mean; the single-frame guard (fv=1 when
first_visible == last_visible and detected). Median trajectory area over
VISIBLE frames only. Size groups (real ZIP boundaries): small < 42 px,
42 <= middle <= 85, huge > 85.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from .io_utils import load_gt_id_map
from .matching import iou_matrix, match
from .predictions_io import load_prediction
from .evaluate import _relabel_compact

NEVER_DETECTED = -1.0


def _match_pairs(iou: np.ndarray, thr: float, strict_gt: bool):
    pairs, _ = match(iou, thr)
    if strict_gt:
        pairs = [(pi, gj) for pi, gj in pairs if iou[pi, gj] > thr]
    return pairs


def frame_fv_flags(gt: np.ndarray, pred: np.ndarray, primary_iou: float, diagnostic_iou: float):
    """Pure per-frame FV matching: GT ids -> (detected_primary, detected_diagnostic).

    Uses ONLY mask IoU - no confidence/score input exists in this function's
    signature at all, so an emitted mask can never be second-guessed by a
    confidence gate here."""
    gids = [int(v) for v in np.unique(gt) if v != 0]
    if not gids:
        return {}
    pred_compact, pred_ids = _relabel_compact(pred)
    n_pred = len(pred_ids)
    iou = iou_matrix(pred_compact, n_pred, gt, gids)
    prim = {gj for _, gj in _match_pairs(iou, primary_iou, strict_gt=True)}
    diag = {gj for _, gj in _match_pairs(iou, diagnostic_iou, strict_gt=False)}
    return {g: (gj in prim, gj in diag) for gj, g in enumerate(gids)}


def build_fv_frame_table(records: List[dict], preds_root: str, cfg) -> List[dict]:
    rows = []
    for r in records:
        gt = load_gt_id_map(r["gt_path"])
        gids = [int(v) for v in np.unique(gt) if v != 0]
        if not gids:
            continue
        pred = load_prediction(preds_root, r["clip"], r["frame"])
        flags = frame_fv_flags(gt, pred, cfg.fv_primary_iou, cfg.fv_diagnostic_iou)
        for g in gids:
            prim_ok, diag_ok = flags[g]
            rows.append(dict(
                clip=r["clip"], gt_id=g, frame_index=r["frame_index"], visible=True,
                gt_area=int((gt == g).sum()),
                detected_primary=prim_ok, detected_diagnostic=diag_ok,
            ))
    return rows


def _size_group(median_area: float, small_max: float, huge_min: float) -> str:
    if median_area < small_max:
        return "small"
    if median_area > huge_min:
        return "huge"
    return "middle"


def compute_trajectory_fv(records: List[dict], rule: str, small_max: float, huge_min: float) -> Dict:
    vis = sorted(r["frame_index"] for r in records if r["visible"])
    if not vis:
        return dict(fv=None, first_visible=None, last_visible=None, first_detection=None,
                    median_area=None, size_group=None, single_frame=False, detected_ever=False)
    first_vis, last_vis = vis[0], vis[-1]
    key = "detected_primary" if rule == "primary" else "detected_diagnostic"
    det_frames = sorted(r["frame_index"] for r in records if r["visible"] and r[key])
    first_det = det_frames[0] if det_frames else None
    single = first_vis == last_vis
    if first_det is None:
        fv = NEVER_DETECTED
    elif single:
        fv = 1.0
    else:
        fv = 1.0 - (first_det - first_vis) / (last_vis - first_vis)
    areas = [r["gt_area"] for r in records if r["visible"]]
    med = float(np.median(areas)) if areas else None
    return dict(
        fv=fv, first_visible=first_vis, last_visible=last_vis, first_detection=first_det,
        n_visible_frames=len(vis), median_area=med,
        size_group=_size_group(med, small_max, huge_min) if med is not None else None,
        single_frame=single, detected_ever=first_det is not None,
    )


def summarise_fv(traj_results: List[dict]) -> Dict:
    fvs = [t["fv"] for t in traj_results if t["fv"] is not None]

    def _mean(xs):
        return float(np.mean(xs)) if xs else None

    by_group = {}
    for g in ["small", "middle", "huge"]:
        gr = [t for t in traj_results if t.get("size_group") == g]
        by_group[g] = dict(
            n_trajectories=len(gr),
            mean_fv_incl_never=_mean([t["fv"] for t in gr if t["fv"] is not None]),
            n_never_detected=sum(1 for t in gr if t["fv"] == NEVER_DETECTED),
        )
    return dict(
        n_trajectories=len(traj_results),
        n_detected_ever=sum(1 for t in traj_results if t.get("detected_ever")),
        n_never_detected=sum(1 for t in traj_results if t["fv"] == NEVER_DETECTED),
        mean_fv_incl_never=_mean(fvs),   # original ZIP convention: -1s stay in the mean
        mean_fv_detected_only=_mean([t["fv"] for t in traj_results if t.get("detected_ever")]),
        by_size_group=by_group,
        never_detected_value=NEVER_DETECTED,
    )


def build_fv_results(records: List[dict], preds_root: str, cfg) -> Dict:
    frame_rows = build_fv_frame_table(records, preds_root, cfg)
    by_traj: Dict[tuple, List[dict]] = {}
    for r in frame_rows:
        by_traj.setdefault((r["clip"], r["gt_id"]), []).append(r)

    out = {"primary_iou": cfg.fv_primary_iou, "primary_operator": "IoU > threshold (strict)",
          "diagnostic_iou": cfg.fv_diagnostic_iou, "by_rule": {}, "per_trajectory": []}
    for rule in ("primary", "diagnostic"):
        trajs = []
        for (clip, gid), recs in sorted(by_traj.items()):
            t = compute_trajectory_fv(recs, rule, cfg.fv_size_small_max, cfg.fv_size_huge_min)
            t.update(clip=clip, gt_id=gid, rule=rule)
            trajs.append(t)
            out["per_trajectory"].append(t)
        out["by_rule"][rule] = summarise_fv(trajs)
    return out
