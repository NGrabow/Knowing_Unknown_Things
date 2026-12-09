#!/usr/bin/env python3
"""Final baseline - stage 1: prediction generation only.

Independent of GT: needs only cached raw UNO score maps and clip/frame
identifiers (RGB is not read here at all). Always run inside the project's
`uno-knut` podman image (see run_in_podman.sh).

    python run_predict.py --split val    # or --split test
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from baseline.config import Config
from baseline.manifest import build_manifest
from baseline.predict import run_predict


def _load_manifest(cfg, manifest_json):
    if manifest_json and os.path.isfile(manifest_json):
        return json.load(open(manifest_json))["records"], f"reused manifest {manifest_json}"
    m = build_manifest(cfg.knut_dir, cfg.split, cfg.score_maps_dir)
    return m["records"], "rebuilt via baseline.manifest.build_manifest"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", help="override config YAML/JSON (produces a VARIANT, not "
                                     "the frozen baseline, unless it matches the defaults)")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--manifest-json", help="reuse a cached manifest.json instead of rebuilding")
    ap.add_argument("--knut-dir")
    ap.add_argument("--score-maps-dir", help="default: <knut_dir's sibling>/output/uno_knut/"
                                             "inference/knut_<split>/anomaly_maps")
    ap.add_argument("--preds-root", help="output dir for tracking_uno/ + metadata.csv "
                                         "(default: path/to/tracking/knut_<split>/predictions)")
    ap.add_argument("--limit-clips")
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
    cfg.resolve_split_defaults()

    if not cfg.is_frozen_baseline():
        print("WARNING: config does not match the frozen final-baseline defaults - "
              "this run is a VARIANT, not the selected baseline.", file=sys.stderr)

    t0 = time.time()
    records, note = _load_manifest(cfg, cfg.manifest_json)
    if args.limit_clips:
        keep = set(args.limit_clips.split(","))
        records = [r for r in records if r["clip"] in keep]
    print(f"[predict] {len(records)} frames - {note}", file=sys.stderr)

    # GT-independence: strip gt_path before it ever reaches run_predict, so a
    # future edit cannot accidentally start reading it in that module.
    predict_records = [{k: v for k, v in r.items() if k != "gt_path"} for r in records]

    stats = run_predict(predict_records, cfg, cfg.preds_root)
    stats["runtime_s"] = round(time.time() - t0, 2)
    os.makedirs(cfg.preds_root, exist_ok=True)
    cfg.save(os.path.join(cfg.preds_root, "config.used.yaml"))
    json.dump(stats, open(os.path.join(cfg.preds_root, "predict_run_info.json"), "w"), indent=2)
    print(f"[predict] DONE in {stats['runtime_s']:.1f}s -> {cfg.preds_root}", file=sys.stderr)


if __name__ == "__main__":
    main()
