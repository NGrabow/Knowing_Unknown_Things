"""Evaluate saved predictions: corrected ZIP evaluation + established
detection diagnostics + FV, all reused unchanged from Experiments 3-5.
GT is loaded only here, never in ``predict.py``.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

from .detection_diagnostics import build_diagnostics
from .evaluate import aggregate, evaluate_clip
from .first_view import build_fv_results
from .io_utils import load_gt_id_map
from .predictions_io import load_prediction


def evaluate_condition(records: List[dict], preds_dir: str, eval_iou: float
                       ) -> Tuple[Dict, List[Dict], List[dict], List[dict]]:
    """Load GT + saved predictions and run the corrected evaluator per clip.

    Returns (aggregate, per_clip_results_without_row_lists, frame_rows, per_gt_rows).
    """
    by_clip: Dict[str, List[dict]] = {}
    for r in records:
        gt = load_gt_id_map(r["gt_path"])
        pred = load_prediction(preds_dir, r["clip"], r["frame"])
        by_clip.setdefault(r["clip"], []).append(
            {"frame_index": r["frame_index"], "gt": gt, "pred": pred})
    per_clip = [evaluate_clip(sorted(v, key=lambda x: x["frame_index"]), c, eval_iou,
                              collect_diagnostics=True)
               for c, v in sorted(by_clip.items())]
    agg = aggregate(per_clip)
    frame_rows = [row for r in per_clip for row in r["frame_rows"]]
    per_gt_rows = [row for r in per_clip for row in r["per_gt_rows"]]
    per_clip_clean = [{k: v for k, v in r.items() if k not in ("frame_rows", "per_gt_rows")}
                      for r in per_clip]
    return agg, per_clip_clean, frame_rows, per_gt_rows


def run_full_evaluation(records: List[dict], preds_dir: str, cfg) -> Dict:
    """``cfg`` is a ``baseline.config.Config``. Runs the corrected evaluator,
    detection diagnostics, and FV over one saved prediction directory."""
    agg, per_clip, frame_rows, per_gt_rows = evaluate_condition(
        records, preds_dir, cfg.evaluation.mask_iou_threshold)
    diagnostics = build_diagnostics(agg, frame_rows, per_gt_rows, records,
                                    cfg.evaluation.area_bin_edges,
                                    cfg.evaluation.mask_iou_threshold)
    fv = build_fv_results(records, preds_dir, cfg.evaluation)
    return {
        "agg": agg, "per_clip": per_clip,
        "frame_rows": frame_rows, "per_gt_rows": per_gt_rows,
        "diagnostics": diagnostics, "fv": fv,
    }
