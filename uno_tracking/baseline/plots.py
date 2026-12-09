"""A handful of summary plots for the single frozen baseline condition."""
from __future__ import annotations

import os
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def plot_counts_and_rates(agg: Dict, out_path: str):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    labels = ["TP", "FP", "FN", "IDSW"]
    vals = [agg["TP"], agg["FP"], agg["FN"], agg["IDSW"]]
    axes[0].bar(labels, vals, color="#5b7fb5")
    axes[0].set_title("pooled counts")

    rlabels = ["precision", "recall", "MOTA"]
    rvals = [agg["precision"] or 0, agg["recall"] or 0, agg["MOTA"] or 0]
    axes[1].bar(rlabels, rvals, color="#5b7fb5")
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_title("pooled rates")
    fig.suptitle("final baseline (strong-only, thr=0.6113)")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_size_bin_recall(size_bin_recall: Dict, out_path: str):
    rows = size_bin_recall["rows"]
    labels = [r["bin"] for r in rows]
    vals = [r["recall"] or 0 for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(labels, vals, color="#e08a3c")
    ax.set_ylim(0, 1)
    ax.set_ylabel("recall")
    ax.set_title(f"recall by GT visible-area bin @ IoU>={size_bin_recall['iou_threshold']}")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_per_clip_mota(per_clip: list, out_path: str):
    clips = [r["clip"] for r in per_clip]
    vals = [r["MOTA"] if r["MOTA"] is not None else 0 for r in per_clip]
    x = np.arange(len(clips))
    fig, ax = plt.subplots(figsize=(max(8, 0.5 * len(clips)), 4.5))
    colors = ["#2e7d32" if v >= 0 else "#c62828" for v in vals]
    ax.bar(x, vals, color=colors)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(clips, rotation=45, ha="right", fontsize=8)
    ax.set_title("per-clip MOTA")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
