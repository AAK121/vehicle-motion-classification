"""
Compare the lr_asymmetry feature with the left to right asymmetry of Farneback
optical flow. Optical flow is a reference here and is never a model input.
Usage:  python src/optical_flow_check.py [--videos 0000 0003 ...] [--n_sample 100]
"""

import argparse
import random

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr

from config import DATASET_ROOT, EPS, FIGURES_DIR, RANDOM_STATE
from features import load_gray_bgr, load_sorted_frames


def asymmetries(prev_g, curr_g):
    """Return (lr_asymmetry, optical flow asymmetry) for one frame pair."""
    half = prev_g.shape[1] // 2
    diff = np.abs(curr_g - prev_g)
    left, right = float(diff[:, :half].mean()), float(diff[:, half:].mean())
    flow = cv2.calcOpticalFlowFarneback(
        prev_g.astype(np.uint8), curr_g.astype(np.uint8), None,
        pyr_scale=0.5, levels=3, winsize=15, iterations=3,
        poly_n=5, poly_sigma=1.2, flags=0)
    flow_x = flow[:, :, 0]
    return ((right - left) / (right + left + EPS),
            float(flow_x[:, half:].mean() - flow_x[:, :half].mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    parser.add_argument("--videos", nargs="+",
                        default=["0000", "0003", "0006", "0010", "0015"])
    parser.add_argument("--n_sample", type=int, default=100,
                        help="frame pairs sampled per video")
    args = parser.parse_args()

    random.seed(RANDOM_STATE)
    pooled = []
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for video in args.videos:
        frames = load_sorted_frames(DATASET_ROOT / video)
        if len(frames) < 3:
            print(f"{video}: not enough frames in {DATASET_ROOT / video}")
            continue
        pairs = list(range(1, len(frames)))
        if len(pairs) > args.n_sample:
            pairs = sorted(random.sample(pairs, args.n_sample))
        values = np.array([
            asymmetries(load_gray_bgr(frames[t - 1])[0], load_gray_bgr(frames[t])[0])
            for t in pairs])
        pooled.append(values)
        print(f"{video}: pairs={len(pairs)}  r={pearsonr(*values.T)[0]:.4f}")
        ax.scatter(*values.T, s=12, alpha=0.6, label=video)

    if not pooled:
        raise SystemExit("No videos were processed. Check VMC_DATASET.")
    pooled = np.vstack(pooled)
    print(f"pooled: pairs={len(pooled)}  r={pearsonr(*pooled.T)[0]:.4f}")
    ax.set_xlabel("lr_asymmetry")
    ax.set_ylabel("Optical flow asymmetry")
    ax.legend(fontsize=8)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "optical_flow_check.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
