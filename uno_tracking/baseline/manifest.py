"""Deterministic manifest: (clip_id, frame_id) -> rgb / gt instance mask / score map.

Vendored verbatim from ``experiment1_instances/exp1/manifest.py`` (unchanged
logic - only this docstring/provenance note added; the module was renamed
into this package rather than reached via a sibling `sys.path` shim). Fails
loudly on missing / duplicate / ambiguous matches instead of silently
dropping frames. Mirrors the pairing conventions of
``mask2former/data/datasets/register_knut.py`` (glob ``rgb_records/*/`` to
cover both ``rgb_anonymisation`` and ``rgb_anonymized``; pair by identical
basename).

Explicit (clip_id, frame_id) correspondence throughout - frames are never
paired by position in independently sorted lists. ``clip_ood_116/rgb_000248``
is a known RGB-only frame with no GT instance mask: it falls out naturally
(never enters ``records``) via the "a frame is annotated iff it has a GT
instance mask" rule below, and is reported in
``rgb_frames_without_gt_excluded`` for documentation rather than being
silently absorbed.
"""
from __future__ import annotations

import glob
import json
import os
import re
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

_FRAME_RE = re.compile(r"^rgb_(\d+)$")
_SPLIT_TO_DIR = {"val": "image_data_val", "test": "image_data_test"}


class ManifestError(RuntimeError):
    pass


@dataclass
class FrameRecord:
    clip: str
    frame: str  # e.g. "rgb_000123"
    frame_index: int
    rgb_path: str
    gt_path: str
    score_path: str
    height: int
    width: int
    gt_is_rgb: bool
    n_gt_instances: int
    gt_instance_ids: List[int]
    gt_instance_areas: List[int]  # pixel area, same order as ids
    is_normal_only: bool  # no nonzero GT id in this frame


def _list_clip_dirs(split_root: str) -> List[str]:
    dirs = sorted(glob.glob(os.path.join(split_root, "clip_ood_*")))
    return [d for d in dirs if os.path.isdir(d)]


def _rgb_subdir(clip_dir: str) -> str:
    cands = sorted(
        d for d in glob.glob(os.path.join(clip_dir, "rgb_records", "*")) if os.path.isdir(d)
    )
    if not cands:
        raise ManifestError(f"no rgb_records/*/ subdir under {clip_dir}")
    if len(cands) > 1:
        raise ManifestError(
            f"ambiguous rgb_records subdir for {clip_dir}: {[os.path.basename(c) for c in cands]}"
        )
    return cands[0]


def _frame_id(fname: str) -> Optional[str]:
    stem = os.path.splitext(os.path.basename(fname))[0]
    return stem if _FRAME_RE.match(stem) else None


def _read_gt_instance_mask(path: str):
    """Return (id_map uint, is_rgb). Verifies channel equality before slicing."""
    arr = np.array(Image.open(path))
    is_rgb = arr.ndim == 3
    if is_rgb:
        if arr.shape[2] < 3 or not (
            np.array_equal(arr[..., 0], arr[..., 1])
            and np.array_equal(arr[..., 0], arr[..., 2])
        ):
            raise ManifestError(
                f"GT instance mask {path} is multi-channel but channels are NOT identical; "
                "refusing to pick a channel."
            )
        arr = arr[..., 0]
    if arr.ndim != 2:
        raise ManifestError(f"GT instance mask {path} has unexpected ndim {arr.ndim}")
    return arr, is_rgb


def gt_instance_stats(id_map: np.ndarray):
    """Every distinct nonzero id is one instance, even with disconnected pixels.
    GT is never component-labelled."""
    ids = np.unique(id_map)
    ids = [int(i) for i in ids if i != 0]
    areas = [int((id_map == i).sum()) for i in ids]
    return ids, areas


def build_manifest(knut_dir: str, split: str, score_maps_dir: str, limit_clips=None) -> Dict:
    if split not in _SPLIT_TO_DIR:
        raise ManifestError(f"unknown split {split!r}")

    split_root = os.path.join(knut_dir, _SPLIT_TO_DIR[split])
    if not os.path.isdir(split_root):
        raise ManifestError(
            f"split dir not found: {split_root}. Set KNUT_DIR to the folder containing "
            f"{list(_SPLIT_TO_DIR.values())}."
        )
    if not os.path.isdir(score_maps_dir):
        raise ManifestError(
            f"score maps dir not found: {score_maps_dir}. Run inference with SAVE_MAPS=1 "
            "(tools/run_knut_uno.sh) or point --score-maps-dir at anomaly_maps/."
        )

    records: List[FrameRecord] = []
    problems: List[str] = []
    rgb_without_gt: List[str] = []  # informational (e.g. val/clip_ood_116 last frame)
    score_without_gt: List[str] = []
    seen_keys = set()

    clip_dirs = _list_clip_dirs(split_root)
    if not clip_dirs:
        raise ManifestError(f"no clip_ood_* dirs under {split_root}")
    if limit_clips:
        limit_clips = set(limit_clips)
        clip_dirs = [d for d in clip_dirs if os.path.basename(d) in limit_clips]
        if not clip_dirs:
            raise ManifestError(f"no clip dirs match --limit-clips {sorted(limit_clips)}")

    for clip_dir in clip_dirs:
        clip = os.path.basename(clip_dir)
        rgb_dir = _rgb_subdir(clip_dir)
        inst_dir = os.path.join(clip_dir, "instances")
        score_dir = os.path.join(score_maps_dir, clip)

        rgb_by_frame: Dict[str, List[str]] = {}
        for p in glob.glob(os.path.join(rgb_dir, "*.png")):
            fid = _frame_id(p)
            if fid:
                rgb_by_frame.setdefault(fid, []).append(p)

        gt_by_frame: Dict[str, List[str]] = {}
        for p in glob.glob(os.path.join(inst_dir, "*.png")):
            fid = _frame_id(p)
            if fid:
                gt_by_frame.setdefault(fid, []).append(p)

        score_by_frame: Dict[str, List[str]] = {}
        for p in glob.glob(os.path.join(score_dir, "*.npy")):
            fid = _frame_id(p)
            if fid:
                score_by_frame.setdefault(fid, []).append(p)

        # duplicates
        for fid, ps in rgb_by_frame.items():
            if len(ps) > 1:
                problems.append(f"{clip}/{fid}: {len(ps)} RGB files: {sorted(ps)}")
        for fid, ps in gt_by_frame.items():
            if len(ps) > 1:
                problems.append(f"{clip}/{fid}: {len(ps)} GT instance files: {sorted(ps)}")
        for fid, ps in score_by_frame.items():
            if len(ps) > 1:
                problems.append(f"{clip}/{fid}: {len(ps)} score maps: {sorted(ps)}")

        # a frame is "annotated" iff it has a GT instance mask (matches register_knut).
        for fid in sorted(gt_by_frame):
            gt_path = gt_by_frame[fid][0]
            if fid not in rgb_by_frame:
                problems.append(f"{clip}/{fid}: GT instance mask but NO matching RGB frame")
                continue
            if fid not in score_by_frame:
                problems.append(
                    f"{clip}/{fid}: GT instance mask but NO score map "
                    f"({os.path.join(score_dir, fid + '.npy')})"
                )
                continue
            rgb_path = rgb_by_frame[fid][0]
            score_path = score_by_frame[fid][0]

            id_map, is_rgb = _read_gt_instance_mask(gt_path)
            h, w = id_map.shape
            ids, areas = gt_instance_stats(id_map)

            key = (clip, fid)
            if key in seen_keys:
                problems.append(f"{clip}/{fid}: duplicate manifest key")
                continue
            seen_keys.add(key)

            records.append(
                FrameRecord(
                    clip=clip,
                    frame=fid,
                    frame_index=int(_FRAME_RE.match(fid).group(1)),
                    rgb_path=rgb_path,
                    gt_path=gt_path,
                    score_path=score_path,
                    height=int(h),
                    width=int(w),
                    gt_is_rgb=bool(is_rgb),
                    n_gt_instances=len(ids),
                    gt_instance_ids=ids,
                    gt_instance_areas=areas,
                    is_normal_only=(len(ids) == 0),
                )
            )

        for fid in rgb_by_frame:
            if fid not in gt_by_frame:
                rgb_without_gt.append(f"{clip}/{fid}")
        for fid in score_by_frame:
            if fid not in gt_by_frame:
                score_without_gt.append(f"{clip}/{fid}")

    if problems:
        msg = "Manifest validation failed ({} problems):\n  - ".format(len(problems)) + "\n  - ".join(
            problems[:50]
        )
        if len(problems) > 50:
            msg += f"\n  ... (+{len(problems) - 50} more)"
        raise ManifestError(msg)

    records.sort(key=lambda r: (r.clip, r.frame_index))

    clips = sorted({r.clip for r in records})
    per_clip = {c: sum(1 for r in records if r.clip == c) for c in clips}
    n_normal = sum(1 for r in records if r.is_normal_only)
    total_gt_instances = sum(r.n_gt_instances for r in records)
    gt_per_frame_hist: Dict[int, int] = {}
    for r in records:
        gt_per_frame_hist[r.n_gt_instances] = gt_per_frame_hist.get(r.n_gt_instances, 0) + 1

    summary = {
        "split": split,
        "knut_dir": knut_dir,
        "score_maps_dir": score_maps_dir,
        "n_clips": len(clips),
        "clips": clips,
        "n_frames": len(records),
        "frames_per_clip": per_clip,
        "n_normal_only_frames": n_normal,
        "n_frames_with_anomaly": len(records) - n_normal,
        "total_gt_instances": total_gt_instances,
        "gt_instances_per_frame_hist": {str(k): v for k, v in sorted(gt_per_frame_hist.items())},
        "n_gt_masks_rgb": sum(1 for r in records if r.gt_is_rgb),
        "n_gt_masks_grayscale": sum(1 for r in records if not r.gt_is_rgb),
        "rgb_frames_without_gt_excluded": sorted(rgb_without_gt),
        "score_maps_without_gt_ignored": sorted(score_without_gt),
        "validation_failures": [],
    }
    return {"records": [asdict(r) for r in records], "summary": summary}


def write_manifest(manifest: Dict, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    cols = [
        "clip", "frame", "frame_index", "n_gt_instances", "is_normal_only",
        "gt_is_rgb", "height", "width", "rgb_path", "gt_path", "score_path",
    ]
    lines = [",".join(cols)]
    for r in manifest["records"]:
        lines.append(",".join(str(r[c]) for c in cols))
    with open(os.path.join(out_dir, "manifest.csv"), "w") as f:
        f.write("\n".join(lines) + "\n")
