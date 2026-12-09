#!/usr/bin/env bash
# Run the final tracking baseline inside the project's prebuilt `uno-knut`
# podman image, on either the KNUT val or test split.
#
#   ./run_in_podman.sh val                        # full val run (gated on EXPECTED_REFERENCE)
#   ./run_in_podman.sh test                       # full test run (ungated - no reference yet)
#   ./run_in_podman.sh val --limit-clips clip_ood_123,clip_ood_106   # smoke run
#   SPLIT=val TEST=1 ./run_in_podman.sh           # synthetic verification only
#   SPLIT=val PREDICT_ONLY=1 ./run_in_podman.sh   # stage 1 only (prediction generation)
#   SPLIT=val EVALUATE_ONLY=1 ./run_in_podman.sh  # stage 2 only (evaluate saved predictions)
#
# Everything this script needs (code + score maps + outputs) lives inside
# this repo - the whole repo is bind-mounted at /m2f, read-write, so
# predictions/results written under output/uno_knut/tracking/ land directly
# on the host (output/ is .gitignore'd, same convention as UNO inference's
# own output/uno_knut/inference/ - never committed).
#
# Requires cached raw UNO anomaly score maps for the chosen split - run
# tools/run_knut_uno.sh with SAVE_MAPS=1 first (see tracking/README.md).
set -euo pipefail

SPLIT="${1:-${SPLIT:-val}}"
case "$SPLIT" in val|test) shift || true ;; *) SPLIT="${SPLIT:-val}" ;; esac

KNUT_DIR="${KNUT_DIR:-/data/knut}"
M2F_DIR="${M2F_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
IMAGE="${IMAGE:-uno-knut}"

common=(
  --rm --security-opt=label=disable
  -v "$KNUT_DIR:/datasets/knut:ro"
  -v "$M2F_DIR:/m2f"
  -e PYTHONDONTWRITEBYTECODE=1
  --entrypoint python
  "$IMAGE"
)

if [[ "${TEST:-0}" == "1" ]]; then
  exec podman run "${common[@]}" path/to/tracking/test_baseline.py
fi

if [[ "${PREDICT_ONLY:-0}" == "1" ]]; then
  exec podman run "${common[@]}" path/to/tracking/run_predict.py --split "$SPLIT" "$@"
fi

if [[ "${EVALUATE_ONLY:-0}" == "1" ]]; then
  exec podman run "${common[@]}" path/to/tracking/run_evaluate.py --split "$SPLIT" "$@"
fi

exec podman run "${common[@]}" path/to/tracking/run_pipeline.py --split "$SPLIT" "$@"
