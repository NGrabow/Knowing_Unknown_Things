"""
Run one of the SMIYC baselines (Max_softmax, Entropy_max, SynBoost)
over a directory of clip_ood_<N> image sequences of KnUT, 
saving per-image anomaly score maps as .npy files.
"""
import re
import argparse
import numpy as np
from PIL import Image
from tqdm import tqdm
from pathlib import Path

from smiyc_baselines import Entropy_max, Max_softmax, SynBoost

METHODS = ("max_softmax", "entropy_max", "synboost")

DEFAULT_MAX_SOFTMAX_CHECKPOINT = "pretrained_weights/DeepLabV3+_WideResNet38_baseline.pth"
DEFAULT_ENTROPY_MAX_CHECKPOINT = "pretrained_weights/DeepLabV3+_WideResNet38_epoch_4_alpha_0.9.pth"
DEFAULT_SYNBOOST_WEIGHTS_DIR = "pretrained_weights/synboost_models"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--data-dir", required=True, type=Path,
                         help="Directory containing clip_ood_<N> subdirectories")
    parser.add_argument("--clip-num", type=int, default=None,
                         help="Process only clip_ood_<N>. Default: process every clip found in --data-dir")
    parser.add_argument("--output-dir", type=Path, default=None,
                         help="Where to save .npy score maps. "
                              "Default: anomaly_p/<data-dir name>_out/<method>")
    parser.add_argument("--max-softmax-checkpoint", default=DEFAULT_MAX_SOFTMAX_CHECKPOINT)
    parser.add_argument("--entropy-max-checkpoint", default=DEFAULT_ENTROPY_MAX_CHECKPOINT)
    parser.add_argument("--synboost-weights-dir", default=DEFAULT_SYNBOOST_WEIGHTS_DIR)
    return parser.parse_args()


def find_clip_numbers(data_dir):
    clip_dirs = data_dir.glob("clip_ood_*")
    return sorted(int(re.search(r"clip_ood_(\d+)", str(d)).group(1)) for d in clip_dirs)


def build_method(args):
    if args.method == "max_softmax":
        return Max_softmax(args.max_softmax_checkpoint)
    if args.method == "entropy_max":
        return Entropy_max(args.entropy_max_checkpoint)
    if args.method == "synboost":
        return SynBoost(args.synboost_weights_dir)
    raise SystemExit(f"Unknown method {args.method!r}, expected one of {METHODS}")


def main():
    args = parse_args()

    clip_numbers = [args.clip_num] if args.clip_num is not None else find_clip_numbers(args.data_dir)
    if not clip_numbers:
        raise SystemExit(f"No clip_ood_* directories found in {args.data_dir}")

    output_root = args.output_dir or Path("anomaly_p") / f"{args.data_dir.name}_out" / args.method
    method = build_method(args)

    for clip_num in clip_numbers:
        print(f"Processing clip_ood_{clip_num}...")
        image_dir = args.data_dir / f"clip_ood_{clip_num}" / "rgb_records" / "rgb_anonymisation"
        save_dir = output_root / f"clip_ood_{clip_num}"
        save_dir.mkdir(parents=True, exist_ok=True)

        for image_path in tqdm(sorted(image_dir.glob("*.png"))):
            image = Image.open(image_path).convert("RGB")
            score_map = method.anomaly_score(image)
            np.save(save_dir / f"{image_path.stem}.npy", score_map)


if __name__ == "__main__":
    main()
