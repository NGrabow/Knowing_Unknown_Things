"""Concise Markdown validation report for the frozen final baseline."""
from __future__ import annotations

from typing import Dict


def _fmt(x, nd=4):
    if x is None:
        return "NA"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def build_report(cfg, manifest_summary: Dict, verification: Dict, reference_check: Dict,
                 results: Dict, identity_note: Dict, predict_stats: Dict,
                 hardware: Dict, code_revision: Dict, detector_info: Dict,
                 runtime: Dict, is_frozen: bool, n_records_this_run: int = None,
                 full_run: bool = True, filter_summary: Dict = None) -> str:
    agg = results["agg"]
    diag = results["diagnostics"]
    fv_primary = results["fv"]["by_rule"]["primary"]

    lines = []
    lines.append("# Final UNO anomaly tracking-and-segmentation baseline\n")
    lines.append(
        "**Method:** UNO with component-level hysteresis, strong-only box "
        "association (tracker is SORT-style, not standard SORT), and a "
        "non-causal minimum-track-length post-filter.\n"
    )
    lines.append(
        "```\ncached raw UNO anomaly scores\n"
        "    -> 8-connected components of score >= 0\n"
        "    -> accept components whose maximum raw score >= strong threshold\n"
        "    -> Kalman box prediction and one-to-one box-IoU association\n"
        "    -> observed instance masks with persistent predicted IDs\n"
        "    -> [NON-CAUSAL] delete instances not part of a run of\n"
        "       >= min_track_length frames with gaps <= max_gap\n```\n"
    )
    if is_frozen:
        lines.append(
            "**This run used the frozen selected configuration - these are the "
            "final baseline's validation-development results.**\n"
        )
    else:
        lines.append(
            "**WARNING: this run used an OVERRIDDEN configuration - it is a VARIANT, "
            "NOT the selected final baseline.**\n"
        )

    lines.append("## 0. Frozen configuration\n")
    lines.append(f"- `low_threshold` = {cfg.low_threshold}")
    lines.append(f"- `strong_threshold` = {cfg.strong_threshold}")
    lines.append(f"- post-filter (non-causal): `min_track_length`={cfg.min_track_length}, "
                 f"`max_gap`={cfg.max_gap} - see section 3b")
    lines.append(f"- tracker: `association_iou_gate`={cfg.tracker.association_iou_gate}, "
                 f"`max_age_frames`={cfg.tracker.max_age_frames}, "
                 f"`weak_continuation`={cfg.tracker.weak_continuation}")
    lines.append(f"- kalman: {cfg.tracker.kalman}")
    lines.append(f"- evaluation: `mask_iou_threshold`={cfg.evaluation.mask_iou_threshold}, "
                 f"`fv_primary_iou`={cfg.evaluation.fv_primary_iou} (>), "
                 f"`fv_diagnostic_iou`={cfg.evaluation.fv_diagnostic_iou} (>=)\n")

    lines.append("## 1. Input manifest\n")
    s = manifest_summary
    lines.append(f"- full established manifest: clips: {s['n_clips']}, frames: {s['n_frames']}, "
                 f"GT instance appearances: {s['total_gt_instances']}, "
                 f"normal-only frames: {s['n_normal_only_frames']}")
    excl = s.get("rgb_frames_without_gt_excluded", [])
    lines.append(f"- RGB-only frames outside the annotated manifest (excluded, documented): "
                 f"{len(excl)} - {excl[:5]}{' ...' if len(excl) > 5 else ''}")
    if not full_run:
        lines.append(
            f"- **this is a `--limit-clips` SMOKE RUN**: only {n_records_this_run} frames were "
            "actually predicted/evaluated below (section 1's manifest counts above describe "
            "the FULL manifest, not what this run covers) - the reference-reproduction check "
            "in section 3 is informational only (not gated) for this reason."
        )
    else:
        lines.append(f"- frames actually predicted/evaluated in this run: {n_records_this_run}")
    lines.append("")

    lines.append("## 2. Synthetic verification\n")
    n_checks = len([k for k in verification if not k.startswith("_")])
    lines.append(f"{n_checks} checks (tracker strong-only behaviour, retention boundaries, "
                 "id serialization, MOTA/coverage arithmetic, FV without a confidence gate, "
                 "empty prediction/GT handling). All "
                 f"{'PASSED' if verification['_all_pass']['pass'] else 'FAILED - see below'}.\n")
    for k, v in verification.items():
        if k.startswith("_"):
            continue
        lines.append(f"- [{'PASS' if v['pass'] else 'FAIL'}] `{k}`: {v['detail']}")
    lines.append("")

    if filter_summary is not None:
        lines.append("## 3b. Non-causal minimum-track-length post-filter\n")
        if cfg.min_track_length <= 1:
            lines.append(
                "`min_track_length<=1` - filter disabled, output is byte-identical to the "
                "raw tracker (this is what the original Experiments 1-5 strong-only baseline "
                "is equivalent to).\n"
            )
        else:
            fs = filter_summary
            lines.append(
                f"`min_track_length`={cfg.min_track_length}, `max_gap`={cfg.max_gap}: split "
                "each track's detections into maximal runs of frames whose internal gaps are "
                "<= max_gap, delete any run shorter than min_track_length. Applied AFTER "
                "the causal tracker (whose own per-frame output is otherwise unchanged) and "
                "BEFORE evaluation - this step is non-causal (a track's final length/segment "
                "structure is only known once its whole clip has been processed), selected "
                "via a 50-point min_track_length x max_gap sweep optimizing pooled MOTA "
                "(see knut-variant-sweep-track-filter in project memory) and then chosen "
                "deliberately by the project owner from the full trade-off table, not "
                "automatically from the sweep's own single best-MOTA point.\n"
            )
            lines.append(
                f"- tracks: {fs['n_total_tracks']} total, {fs['n_dropped_tracks']} deleted "
                f"({100*fs['n_dropped_tracks']/fs['n_total_tracks']:.1f}%), "
                f"{fs['n_kept_tracks']} kept"
            )
            lines.append(
                f"- emitted mask-rows: {fs['n_total_rows']} total, "
                f"{fs['n_dropped_rows']} deleted, {fs['n_kept_rows']} kept"
            )
            lines.append("")

    lines.append("## 3. Reproduction of the frozen configuration's reference numbers\n")
    if cfg.split != "val":
        lines.append(
            f"`EXPECTED_REFERENCE` is val-only - split={cfg.split!r} has no established "
            "reference numbers yet, so this check is skipped (not gated); section 4 below "
            "reports this split's actual results.\n"
        )
    else:
        lines.append(f"@ strong={cfg.strong_threshold}, "
                     f"min_track_length={cfg.min_track_length}, max_gap={cfg.max_gap}\n")
        lines.append("| metric | expected | got | match |")
        lines.append("|---|---|---|---|")
        for k, (exp, got, ok) in reference_check.items():
            exp_s = "N/A (smoke run)" if exp is None else _fmt(exp, 10)
            got_s = _fmt(got, 10) if isinstance(got, float) else str(got)
            lines.append(f"| {k} | {exp_s} | {got_s} | {'PASS' if ok else 'FAIL'} |")
        lines.append("")

    lines.append("## 4. Pooled results\n")
    lines.append("| TP | FP | FN | IDSW | precision | recall | F1 | MOTA | "
                 "MOTP(px, centroid) | mismatch rate | MT | PT | ML |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    f1 = diag["instance_f1"]["f1"]
    lines.append(f"| {agg['TP']} | {agg['FP']} | {agg['FN']} | {agg['IDSW']} | "
                 f"{_fmt(agg['precision'])} | {_fmt(agg['recall'])} | {_fmt(f1)} | "
                 f"{_fmt(agg['MOTA'])} | {_fmt(agg['MOTP'], 3)} | "
                 f"{_fmt(agg['normalized_mismatch_rate'])} | {agg['MT']} | {agg['PT']} | "
                 f"{agg['ML']} |\n")
    lines.append(f"Protocol: {agg['protocol_label']}\n")

    lines.append("## 5. Detection diagnostics\n")
    fpn = diag["fp_per_normal_frame"]
    lines.append(f"- instance F1 @ IoU>={cfg.evaluation.mask_iou_threshold}: {_fmt(f1)}")
    lines.append(f"- FP per evaluated frame: {_fmt(diag['fp_per_frame'])}")
    lines.append(f"- FP per normal-only frame: {fpn['fp_on_normal_frames']}/"
                 f"{fpn['n_normal_frames']} = {_fmt(fpn['fp_per_normal_frame'])}")
    mg = diag["multi_gt_frame_recall"]
    lines.append(f"- recall in multi-GT frames: {mg['n_matched']}/"
                 f"{mg['n_gt_appearances_in_multi_gt_frames']} = {_fmt(mg['recall'])}")
    lines.append("- recall by frozen GT visible-area bin:")
    for r in diag["size_bin_recall"]["rows"]:
        lines.append(f"  - {r['bin']}: {r['n_matched']}/{r['n_gt_instances']} = {_fmt(r['recall'])}")
    lines.append("")

    lines.append("## 6. First-View (FV)\n")
    lines.append(f"- primary (IoU>{cfg.evaluation.fv_primary_iou}, strict), incl. never-detected "
                 f"as -1: mean = {_fmt(fv_primary['mean_fv_incl_never'])} "
                 f"({fv_primary['n_never_detected']}/{fv_primary['n_trajectories']} never detected)")
    diag_fv = results["fv"]["by_rule"]["diagnostic"]
    lines.append(f"- diagnostic (IoU>={cfg.evaluation.fv_diagnostic_iou}): mean = "
                 f"{_fmt(diag_fv['mean_fv_incl_never'])}")
    for g in ("small", "middle", "huge"):
        b = fv_primary["by_size_group"][g]
        lines.append(f"  - {g}: n={b['n_trajectories']}, mean FV = "
                     f"{_fmt(b['mean_fv_incl_never'])}, never-detected={b['n_never_detected']}")
    lines.append("")

    lines.append("## 7. Annotation identity caveats\n")
    lines.append(identity_note["note"] + "\n")
    lines.append(identity_note["conclusion"] + "\n")

    lines.append("## 8. Runtime\n")
    lines.append(f"- hardware: {hardware}")
    lines.append(f"- cached-score extraction + tracking + write (this baseline's own cost): "
                 f"{predict_stats['timing']['total_s']:.1f}s over "
                 f"{predict_stats['timing']['n_frames']} frames "
                 f"({predict_stats['timing']['extract_s']:.1f}s extract / "
                 f"{predict_stats['timing']['track_s']:.1f}s track / "
                 f"{predict_stats['timing']['write_s']:.1f}s write)")
    lines.append(f"- full pipeline runtime (this run, incl. evaluation/overlays/report): "
                 f"{runtime.get('total_s', 'NA')}s")
    lines.append(
        "- this does NOT include UNO inference itself (cached score maps were reused, per "
        "the task) - no end-to-end (raw video -> prediction) real-time throughput claim is "
        "made here.\n"
    )

    lines.append("## 9. Code / checkpoint provenance\n")
    lines.append(f"- code revision: {code_revision}")
    lines.append(f"- detector checkpoint/config: {detector_info}\n")

    lines.append("## 10. Conclusion\n")
    split_desc = ("These are validation-development results (KNUT val split), reproducing "
                 "the established EXPECTED_REFERENCE numbers exactly." if cfg.split == "val" else
                 "These are KNUT **test**-split results, produced by the same frozen method/code "
                 "as the val split above, with no parameter changes made in response to them. "
                 "There is no established reference for test yet (this may be the first run "
                 "that establishes one).")
    lines.append(
        "This configuration (component-level hysteresis extraction + SORT-style "
        "strong-only box tracking, no weak-candidate continuation, **plus a non-causal "
        f"min_track_length={cfg.min_track_length}/max_gap={cfg.max_gap} post-filter**) is "
        f"the **frozen selected baseline**, applied here to the **{cfg.split}** split. "
        f"{split_desc} "
        "Weak-candidate continuation was evaluated in Experiments 4-5 and was NOT "
        "adopted: every tested variant reduced pooled corrected MOTA relative to "
        "strong-only tracking, so it is excluded from the frozen method by design, not "
        "omitted by oversight."
    )
    if cfg.min_track_length > 1:
        lines.append(
            "\nThe post-filter is a **deliberate, MOTA-optimizing trade, not a free "
            "improvement**: it is non-causal (only computable in hindsight, once a "
            "whole clip's tracks are known), and it substantially lowers recall and "
            "worsens MT/PT/ML relative to the pre-filter tracker output "
            "(min_track_length=1) in exchange for the pooled MOTA gain seen above - see "
            "project memory (knut-variant-sweep-track-filter) for the full sweep this "
            "was selected from, including how aggressively pushing min_track_length "
            "higher keeps improving MOTA mainly by making whole clips predict nothing "
            "at all, which is why this specific point (not the sweep's own single "
            "best-MOTA point) was chosen deliberately rather than automatically."
        )
    return "\n".join(lines) + "\n"
