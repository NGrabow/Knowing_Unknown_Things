#!/usr/bin/env python3
"""Final baseline - end-to-end run (manifest -> verification -> reference
reproduction gate -> predict -> evaluate -> plots/overlays -> report), on
either the KNUT val or test split.

This is finalisation of a selected method, not a parameter search: the
default config is frozen (see baseline/config.py) and this driver stops
before trusting any VAL result if the strong-only reference from Experiments
4-5 is not reproduced exactly (``--force`` to override; a `--config` override
also runs but is labelled a VARIANT, never "the final baseline"). There is no
established reference for the test split yet, so ``--split test`` runs skip
that gate (and the manifest-totals gate) and just report results.

Always run inside the project's `uno-knut` podman image (see run_in_podman.sh).

    python run_pipeline.py --split val     # gated: must reproduce EXPECTED_REFERENCE
    python run_pipeline.py --split test    # ungated: no established reference yet
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from baseline import __version__ as BASELINE_VERSION
from baseline import overlays, plots
from baseline.config import Config, EXPECTED_MANIFEST_TOTALS, EXPECTED_REFERENCE
from baseline.eval_pipeline import run_full_evaluation
from baseline.identity_note import build_identity_note
from baseline.manifest import build_manifest, write_manifest
from baseline.predict import run_predict
from baseline.report import build_report
from baseline.track_filter import filter_predictions_in_place
from baseline.verify import run_all as run_verification

_DETECTOR_CHECKPOINT = "model_0001999_uno.pth"
_DETECTOR_CONFIG = ("configs/cityscapes/semantic-segmentation/swin/"
                    "maskformer2_swin_large_IN21k_384_bs12_2k_city+vistas_uno_knut.yaml")
_DETECTOR_CHECKPOINT_SHA256 = (
    "f290e2852c121325ab4b6bc5158d1e48a3f2b814eb03ef029690f00db1b31b16"
)  # recorded once from the training host; NOT recomputed at run time (weights are not
   # mounted into this evaluation container) - treat as "as previously recorded", not
   # independently re-verified by this run.


def _hardware_info() -> dict:
    info = {"platform": platform.platform(), "processor": platform.processor() or "unknown",
           "python": platform.python_version()}
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    info["cpu_model"] = line.split(":", 1)[1].strip()
                    break
        info["cpu_count"] = os.cpu_count()
    except Exception:
        pass
    return info


def _write_csv(path, rows):
    if not rows:
        open(path, "w").close()
        return
    keys = sorted({k for r in rows for k in r})
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v)
                       for k, v in r.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="override config (produces a VARIANT run)")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--manifest-json")
    ap.add_argument("--knut-dir")
    ap.add_argument("--score-maps-dir")
    ap.add_argument("--out-dir", help="default: path/to/tracking/knut_<split>/results")
    ap.add_argument("--preds-root", help="default: path/to/tracking/knut_<split>/predictions")
    ap.add_argument("--limit-clips")
    ap.add_argument("--skip-overlays", action="store_true")
    ap.add_argument("--skip-plots", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="continue even if verification or reference reproduction fails")
    args = ap.parse_args()

    cfg = Config.load(args.config) if args.config else Config()
    cfg.split = args.split
    if args.manifest_json:
        cfg.manifest_json = args.manifest_json
    if args.knut_dir:
        cfg.knut_dir = args.knut_dir
    if args.score_maps_dir:
        cfg.score_maps_dir = args.score_maps_dir
    if args.out_dir:
        cfg.out_dir = args.out_dir
    if args.preds_root:
        cfg.preds_root = args.preds_root
    cfg.resolve_split_defaults()
    is_val = cfg.split == "val"

    is_frozen = cfg.is_frozen_baseline()
    if not is_frozen:
        print("WARNING: --config overrides the frozen defaults - this run is a VARIANT, "
              "not the selected final baseline.", file=sys.stderr)

    out = cfg.out_dir
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    cfg.save(os.path.join(out, "config.used.yaml"))

    print("[1/8] manifest ...", file=sys.stderr)
    if cfg.manifest_json and os.path.isfile(cfg.manifest_json):
        manifest = json.load(open(cfg.manifest_json))
        records = manifest["records"]
        manifest_note = f"reused manifest {cfg.manifest_json}"
    else:
        manifest = build_manifest(cfg.knut_dir, cfg.split, cfg.score_maps_dir)
        records = manifest["records"]
        manifest_note = "rebuilt via baseline.manifest.build_manifest"
        write_manifest(manifest, out)
    full_run = not args.limit_clips
    if args.limit_clips:
        keep = set(args.limit_clips.split(","))
        records = [r for r in records if r["clip"] in keep]
    print(f"      {len(records)} frames - {manifest_note}", file=sys.stderr)

    manifest_summary = dict(manifest["summary"])
    n_traj_all = len({(r["clip"], gid) for r in records for gid in r["gt_instance_ids"]})
    manifest_check = {}
    if full_run and is_val:
        got_totals = {
            "n_clips": manifest_summary["n_clips"], "n_frames": manifest_summary["n_frames"],
            "total_gt_instances": manifest_summary["total_gt_instances"],
            "n_normal_only_frames": manifest_summary["n_normal_only_frames"],
            "n_trajectories": n_traj_all,
        }
        manifest_check = {k: (v, got_totals[k], v == got_totals[k])
                          for k, v in EXPECTED_MANIFEST_TOTALS.items()}
        for k, (exp, got, ok) in manifest_check.items():
            print(f"      manifest {k}: expected {exp} got {got} -> "
                  f"{'PASS' if ok else 'FAIL'}", file=sys.stderr)
        if not all(ok for _, _, ok in manifest_check.values()) and not args.force:
            print("MANIFEST TOTALS DO NOT MATCH THE ESTABLISHED VALIDATION MANIFEST - "
                  "investigate before proceeding (or pass --force). Stopping.",
                  file=sys.stderr)
            sys.exit(1)
    elif full_run:
        print(f"      split={cfg.split!r}: clips={manifest_summary['n_clips']} "
              f"frames={manifest_summary['n_frames']} "
              f"gt_instances={manifest_summary['total_gt_instances']} "
              f"trajectories={n_traj_all} (no established reference totals for this "
              "split - not gated)", file=sys.stderr)
    json.dump(manifest_summary, open(os.path.join(out, "manifest_summary.json"), "w"), indent=2)

    print("[2/8] synthetic verification ...", file=sys.stderr)
    verification = run_verification()
    ident = build_identity_note()
    verification["_identity_note"] = ident["note"] + " " + ident["conclusion"]
    json.dump(verification, open(os.path.join(out, "verification.json"), "w"), indent=2)
    json.dump(ident, open(os.path.join(out, "identity_note.json"), "w"), indent=2)
    for k, v in verification.items():
        if not k.startswith("_"):
            print(f"      [{'PASS' if v['pass'] else 'FAIL'}] {k}", file=sys.stderr)
    if not verification["_all_pass"]["pass"] and not args.force:
        print("SYNTHETIC VERIFICATION FAILED - fix before proceeding (or pass --force).",
              file=sys.stderr)
        sys.exit(2)

    print("[3/8] generating predictions (strong-only tracker over cached UNO scores) ...",
          file=sys.stderr)
    if os.path.isdir(cfg.preds_root):
        shutil.rmtree(cfg.preds_root)
    predict_records = [{k: v for k, v in r.items() if k != "gt_path"} for r in records]
    predict_stats = run_predict(predict_records, cfg, cfg.preds_root)
    print(f"      {predict_stats['n_frames']} frames, "
          f"{predict_stats['n_new_tracks']} new tracks, "
          f"{predict_stats['n_associated_strong']} associated, "
          f"{predict_stats['n_terminations']} terminations", file=sys.stderr)

    print(f"[3b/8] post-filtering (non-causal, min_track_length={cfg.min_track_length}, "
          f"max_gap={cfg.max_gap}) ...", file=sys.stderr)
    filter_summary = filter_predictions_in_place(cfg.preds_root, cfg.min_track_length,
                                                 cfg.max_gap, log=sys.stderr)
    json.dump(filter_summary, open(os.path.join(out, "filter_summary.json"), "w"), indent=2)

    print("[4/8] evaluating saved predictions (never in-memory tracker state) ...",
          file=sys.stderr)
    result = run_full_evaluation(records, cfg.preds_root, cfg)
    agg = result["agg"]
    diag = result["diagnostics"]
    print(f"      TP={agg['TP']} FP={agg['FP']} FN={agg['FN']} IDSW={agg['IDSW']} "
          f"MOTA={agg['MOTA']}", file=sys.stderr)

    got = {
        "TP": agg["TP"], "FP": agg["FP"], "FN": agg["FN"], "IDSW": agg["IDSW"],
        "MT": agg["MT"], "PT": agg["PT"], "ML": agg["ML"],
        "precision": agg["precision"], "recall": agg["recall"],
        "f1": diag["instance_f1"]["f1"],
        "MOTA": agg["MOTA"], "MOTP": agg["MOTP"],
        "normalized_mismatch_rate": agg["normalized_mismatch_rate"],
        "fp_on_normal_frames": diag["fp_per_normal_frame"]["fp_on_normal_frames"],
        "n_normal_frames": diag["fp_per_normal_frame"]["n_normal_frames"],
        "fp_per_normal_frame": diag["fp_per_normal_frame"]["fp_per_normal_frame"],
        "fv_primary_mean_incl_never": result["fv"]["by_rule"]["primary"]["mean_fv_incl_never"],
    }
    reference_check = {}
    all_ref_ok = True
    if is_val:
        print("[5/8] reference reproduction check (val only) ...", file=sys.stderr)
        for k, exp in EXPECTED_REFERENCE.items():
            g = got[k]
            ok = (not full_run) or (abs(g - exp) < 1e-9 if isinstance(exp, float) else g == exp)
            reference_check[k] = (exp if full_run else None, g, ok)
            all_ref_ok = all_ref_ok and ok
            print(f"      {k}: expected {exp if full_run else 'N/A (smoke run)'} got {g} -> "
                  f"{'PASS' if ok else 'FAIL'}", file=sys.stderr)
        json.dump({k: {"expected": e, "got": g, "pass": ok} for k, (e, g, ok) in reference_check.items()},
                  open(os.path.join(out, "reference_reproduction.json"), "w"), indent=2)
        if full_run and not all_ref_ok and not args.force:
            print("REFERENCE REPRODUCTION FAILED - the final baseline must reproduce "
                  "Experiment 4-5's strong-only numbers exactly before its results are "
                  "trusted. Investigate the implementation or input correspondence - do "
                  "NOT tune parameters or rewrite expected values to force a match "
                  "(or pass --force). Stopping.", file=sys.stderr)
            sys.exit(3)
    else:
        print("[5/8] reference reproduction check: skipped - split='test' has no "
              "established reference numbers yet (EXPECTED_REFERENCE is val-only). "
              "Results below are reported, not gated.", file=sys.stderr)
        json.dump({"note": "no established reference for split='test'", "got": got},
                  open(os.path.join(out, "reference_reproduction.json"), "w"), indent=2)

    print("[6/8] writing results + diagnostics ...", file=sys.stderr)
    slim = {k: v for k, v in result.items() if k not in ("frame_rows", "per_gt_rows")}
    json.dump(slim, open(os.path.join(out, "results.json"), "w"), indent=2, default=str)
    _write_csv(os.path.join(out, "per_clip_results.csv"), result["per_clip"])
    _write_csv(os.path.join(out, "per_trajectory_fv.csv"), result["fv"]["per_trajectory"])

    if not args.skip_plots:
        print("[7a/8] plots ...", file=sys.stderr)
        pdir = os.path.join(out, "plots")
        plots.plot_counts_and_rates(agg, os.path.join(pdir, "counts_rates.png"))
        plots.plot_size_bin_recall(diag["size_bin_recall"], os.path.join(pdir, "size_bin_recall.png"))
        plots.plot_per_clip_mota(result["per_clip"], os.path.join(pdir, "per_clip_mota.png"))

    if not args.skip_overlays:
        print("[7b/8] overlays ...", file=sys.stderr)
        meta = overlays.load_meta_lookup(cfg.preds_root)
        picks, seen_clips = [], set()
        for r in records:
            if r["clip"] not in seen_clips and not r["is_normal_only"]:
                picks.append(r); seen_clips.add(r["clip"])
            if len(picks) >= cfg.n_overlay_examples:
                break
        normal_recs = [r for r in records if r["is_normal_only"]][:2]
        for rec in picks:
            op = os.path.join(out, "overlays", f"{rec['clip']}_{rec['frame']}.png")
            overlays.render_frame(rec["clip"], rec["frame"], rec["rgb_path"], rec["gt_path"],
                                  cfg.preds_root, meta, op, note=f"strong={cfg.strong_threshold:.4g}")
        for rec in normal_recs:
            op = os.path.join(out, "overlays", f"{rec['clip']}_{rec['frame']}_normal.png")
            overlays.render_frame(rec["clip"], rec["frame"], rec["rgb_path"], rec["gt_path"],
                                  cfg.preds_root, meta, op, note="normal-only frame")

    print("[8/8] report ...", file=sys.stderr)
    hardware = _hardware_info()
    runtime_s = time.time() - t0
    code_revision = {"open_set_m2f": "1269a3e506291f4c812c54fc171571d125fc34e7"}
    detector_info = {
        "checkpoint_filename": _DETECTOR_CHECKPOINT,
        "checkpoint_sha256": _DETECTOR_CHECKPOINT_SHA256,
        "config_file": _DETECTOR_CONFIG,
        "note": "UNO inference was run previously and is reused from cached score maps; "
               "this baseline run does not load or re-verify the checkpoint weights "
               "itself. GPU/training details beyond this checkpoint+config identifier "
               "are not tracked and are stated here as unavailable.",
    }
    report_ref_check = {k: (exp, g, ok) for k, (exp, g, ok) in reference_check.items()}
    report = build_report(cfg, manifest_summary, verification, report_ref_check, result,
                          ident, predict_stats, hardware, code_revision, detector_info,
                          {"total_s": round(runtime_s, 1)}, is_frozen,
                          n_records_this_run=len(records), full_run=full_run,
                          filter_summary=filter_summary)
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write(report)

    run_config = {
        "experiment": "final_baseline",
        "split": cfg.split,
        "baseline_version": BASELINE_VERSION,
        "manifest_note": manifest_note,
        "is_frozen_baseline": is_frozen,
        "config": json.loads(json.dumps(
            {**cfg.__dict__, "tracker": cfg.tracker.__dict__, "evaluation": cfg.evaluation.__dict__},
            default=lambda o: o.__dict__ if hasattr(o, "__dict__") else str(o))),
        "software": {"python": platform.python_version(),
                     "numpy": __import__("numpy").__version__,
                     "scipy": __import__("scipy").__version__,
                     "matplotlib": __import__("matplotlib").__version__},
        "code_revision": code_revision,
        "detector": detector_info,
        "filter_summary": filter_summary,
        "hardware": hardware,
        "runtime_seconds": round(runtime_s, 1),
        "predict_timing": predict_stats["timing"],
        "verification_all_pass": verification["_all_pass"]["pass"],
        "reference_reproduction_passed": all_ref_ok if (full_run and is_val) else None,
        "manifest_totals_match": (all(ok for _, _, ok in manifest_check.values())
                                  if (full_run and is_val) else None),
    }
    json.dump(run_config, open(os.path.join(out, "run_config.json"), "w"), indent=2)

    print(f"\nDONE in {runtime_s:.0f}s -> {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
