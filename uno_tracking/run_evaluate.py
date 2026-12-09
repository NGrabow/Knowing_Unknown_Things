#!/usr/bin/env python3
"""Final baseline - stage 2: evaluation of saved predictions only.

Reads GT (from the manifest) and the predictions saved by run_predict.py
(never in-memory tracker state - serialization is exercised on every run).
Always run inside the project's `uno-knut` podman image (see run_in_podman.sh).

    python run_evaluate.py --split val    # or --split test
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from baseline.config import Config, EXPECTED_REFERENCE
from baseline.eval_pipeline import run_full_evaluation
from baseline.identity_note import build_identity_note
from baseline.manifest import build_manifest
from baseline.track_filter import filter_predictions_in_place
from baseline import overlays, plots


def _load_manifest(cfg, manifest_json):
    if manifest_json and os.path.isfile(manifest_json):
        return json.load(open(manifest_json))["records"], f"reused manifest {manifest_json}"
    m = build_manifest(cfg.knut_dir, cfg.split, cfg.score_maps_dir)
    return m["records"], "rebuilt via baseline.manifest.build_manifest"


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
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--manifest-json")
    ap.add_argument("--knut-dir")
    ap.add_argument("--score-maps-dir")
    ap.add_argument("--preds-root", help="default: path/to/uno/tracking/knut_<split>/predictions")
    ap.add_argument("--out-dir", help="default: path/to/uno/tracking/knut_<split>/results")
    ap.add_argument("--limit-clips")
    ap.add_argument("--skip-overlays", action="store_true")
    ap.add_argument("--skip-plots", action="store_true")
    ap.add_argument("--n-overlay-examples", type=int, default=6)
    args = ap.parse_args()

    cfg = Config.load(args.config) if args.config else Config()
    cfg.split = args.split
    if args.manifest_json:
        cfg.manifest_json = args.manifest_json
    if args.knut_dir:
        cfg.knut_dir = args.knut_dir
    if args.score_maps_dir:
        cfg.score_maps_dir = args.score_maps_dir
    if args.preds_root:
        cfg.preds_root = args.preds_root
    if args.out_dir:
        cfg.out_dir = args.out_dir
    cfg.resolve_split_defaults()

    out = cfg.out_dir
    os.makedirs(out, exist_ok=True)

    records, note = _load_manifest(cfg, cfg.manifest_json)
    if args.limit_clips:
        keep = set(args.limit_clips.split(","))
        records = [r for r in records if r["clip"] in keep]
    print(f"[evaluate] {len(records)} frames - {note}", file=sys.stderr)

    # Idempotent: applying the frozen post-filter here (not just in
    # run_pipeline.py) means run_predict.py's raw output can always be
    # evaluated correctly via this CLI alone, regardless of stage sequencing.
    # A predictions dir already filtered at these same parameters is a no-op
    # (dropped frame_index values only ever widen surviving gaps, never
    # narrow them, so nothing further gets dropped on a second pass).
    print(f"[evaluate] post-filtering (min_track_length={cfg.min_track_length}, "
          f"max_gap={cfg.max_gap}) ...", file=sys.stderr)
    filter_predictions_in_place(cfg.preds_root, cfg.min_track_length, cfg.max_gap, log=sys.stderr)

    result = run_full_evaluation(records, cfg.preds_root, cfg)
    agg = result["agg"]
    print(f"[evaluate] TP={agg['TP']} FP={agg['FP']} FN={agg['FN']} IDSW={agg['IDSW']} "
          f"MOTA={agg['MOTA']}", file=sys.stderr)

    full_run = not args.limit_clips
    if full_run and cfg.split == "val":
        got = {"TP": agg["TP"], "FP": agg["FP"], "FN": agg["FN"], "IDSW": agg["IDSW"],
               "MT": agg["MT"], "PT": agg["PT"], "ML": agg["ML"]}
        expected = {k: EXPECTED_REFERENCE[k] for k in got}
        ok = got == expected
        print(f"[evaluate] reference reproduction (informational only - run_pipeline.py "
              f"is what gates on this): {'MATCH' if ok else 'MISMATCH'} "
              f"expected={expected} got={got}", file=sys.stderr)
    elif full_run:
        print(f"[evaluate] split={cfg.split!r} has no established reference numbers "
              "(EXPECTED_REFERENCE is val-only) - reporting results without a "
              "reproduction check.", file=sys.stderr)

    ident = build_identity_note()
    json.dump(ident, open(os.path.join(out, "identity_note.json"), "w"), indent=2)

    slim = {k: v for k, v in result.items() if k not in ("frame_rows", "per_gt_rows")}
    json.dump(slim, open(os.path.join(out, "results.json"), "w"), indent=2, default=str)
    _write_csv(os.path.join(out, "per_clip_results.csv"), result["per_clip"])

    if not args.skip_plots:
        pdir = os.path.join(out, "plots")
        plots.plot_counts_and_rates(agg, os.path.join(pdir, "counts_rates.png"))
        plots.plot_size_bin_recall(result["diagnostics"]["size_bin_recall"],
                                   os.path.join(pdir, "size_bin_recall.png"))
        plots.plot_per_clip_mota(result["per_clip"], os.path.join(pdir, "per_clip_mota.png"))

    if not args.skip_overlays:
        records_by_key = {(r["clip"], r["frame"]): r for r in records}
        meta = overlays.load_meta_lookup(cfg.preds_root)
        picks = []
        seen_clips = set()
        for r in records:
            if r["clip"] not in seen_clips and not r["is_normal_only"]:
                picks.append(r); seen_clips.add(r["clip"])
            if len(picks) >= args.n_overlay_examples:
                break
        normal_recs = [r for r in records if r["is_normal_only"]][:2]
        for rec in picks:
            out_path = os.path.join(out, "overlays", f"{rec['clip']}_{rec['frame']}.png")
            overlays.render_frame(rec["clip"], rec["frame"], rec["rgb_path"], rec["gt_path"],
                                  cfg.preds_root, meta, out_path,
                                  note=f"strong={cfg.strong_threshold:.4g}")
        for rec in normal_recs:
            out_path = os.path.join(out, "overlays", f"{rec['clip']}_{rec['frame']}_normal.png")
            overlays.render_frame(rec["clip"], rec["frame"], rec["rgb_path"], rec["gt_path"],
                                  cfg.preds_root, meta, out_path, note="normal-only frame")

    print(f"[evaluate] DONE -> {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
