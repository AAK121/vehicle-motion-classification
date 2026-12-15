"""
Predict the vehicle state for every frame of a video folder.

Usage:
  python src/inference.py --video_dir data/images/0000
  python src/inference.py --video_dir data/images --batch
"""

import argparse
import os
import pickle
from collections import Counter

import numpy as np
import pandas as pd

from config import (
    BACKWARDS_THRESH, LABEL_ORDER, MODEL_PKL, SMOOTH_WINDOW,
)
from features import compute_features, load_gray_bgr, load_sorted_frames


# ===============================================================================
# Causal feature extraction with lag handling
# ===============================================================================

def compute_features_causal(ft_g, fp_g, ft_b, fp_b, fl1_g, fl2_g, t):
    """
    Wrapper around compute_features that handles edge-case lag values.
    For frame 0: frame_t == frame_prev, lag features = 0.
    For frame 1: diff_mean_lag1 = 0, diff_mean_lag2 = 0.
    For frame 2: diff_mean_lag2 = 0.
    We achieve this by passing the right frames to compute_features, then
    overriding the lag values where needed.
    """
    feats = compute_features(ft_g, fp_g, ft_b, fp_b, fl1_g, fl2_g)

    # Override lag features for edge cases
    # Index 6 = diff_mean_lag1, Index 7 = diff_mean_lag2
    if t == 0:
        feats[6] = 0.0    # diff_mean_lag1
        feats[7] = 0.0    # diff_mean_lag2
    elif t == 1:
        feats[6] = 0.0    # lag1: diff between frame0 and frame0 = 0
        feats[7] = 0.0    # diff_mean_lag2
    elif t == 2:
        # lag1 is valid (t-1 vs t-2), but lag2 has no t-3
        feats[7] = 0.0    # diff_mean_lag2

    return feats


# ===============================================================================
# Model loading
# ===============================================================================

def load_model():
    """Load the saved model pickle and return (model, scaler, feature_cols, model_name)."""
    with open(MODEL_PKL, "rb") as f:
        payload = pickle.load(f)
    return (
        payload["model"],
        payload["scaler"],
        payload["feature_cols"],
        payload["model_name"],
    )


# ===============================================================================
# Confidence filter
# ===============================================================================

def filter_backwards(proba, class_labels, threshold=BACKWARDS_THRESH):
    """
    Take the most probable class for each row. A BACKWARDS prediction below the
    threshold is replaced by the second most probable class.
    Returns (predictions, Counter of replacement labels).
    """
    predictions, overrides = [], Counter()
    for row in proba:
        order = np.argsort(row)[::-1]
        label = class_labels[order[0]]
        if label == "BACKWARDS" and row[order[0]] < threshold:
            label = class_labels[order[1]]
            overrides[label] += 1
        predictions.append(label)
    return predictions, overrides


# ===============================================================================
# Causal majority-vote smoothing
# ===============================================================================

def smooth_predictions(raw_preds, window=SMOOTH_WINDOW):
    """
    Causal sliding-window majority vote.
    For frame t, vote over predictions [max(0,t-window+1) ... t].
    Tie -> keep raw prediction for frame t.
    """
    smoothed = []
    for t in range(len(raw_preds)):
        start = max(0, t - window + 1)
        window_preds = raw_preds[start : t + 1]
        counts = Counter(window_preds)
        max_count = max(counts.values())
        winners = [lbl for lbl, cnt in counts.items() if cnt == max_count]
        if len(winners) == 1:
            smoothed.append(winners[0])
        else:
            # Tie -> keep raw prediction
            smoothed.append(raw_preds[t])
    return smoothed


# ===============================================================================
# Core pipeline -- single video
# ===============================================================================

def process_video(video_dir, model, scaler, feature_cols):
    """Run the pipeline on one folder. Returns (image_df, seg_df, n_overridden, overrides)."""
    video_dir   = os.path.normpath(video_dir)
    folder_name = os.path.basename(video_dir)
    frame_paths = load_sorted_frames(video_dir)

    if not frame_paths:
        print(f"  WARNING: No images found in {video_dir}")
        return None, None, 0, Counter()

    n = len(frame_paths)
    print(f"\n  Video: {folder_name}  ({n} frames)")

    # -- Step 1: causal feature extraction ------------------------------------
    # Rolling buffer: keep last 4 grayscale frames (t, t-1, t-2, t-3)
    buf_gray = []       # list of grayscale float32
    buf_bgr  = []       # list of BGR uint8
    all_feats = []

    for t in range(n):
        g, b = load_gray_bgr(frame_paths[t])
        buf_gray.append(g)
        buf_bgr.append(b)

        # frame_t, frame_prev
        ft_g = buf_gray[t]
        ft_b = buf_bgr[t]
        if t == 0:
            fp_g = ft_g
            fp_b = ft_b
        else:
            fp_g = buf_gray[t - 1]
            fp_b = buf_bgr[t - 1]

        # lag frames
        fl1_g = buf_gray[max(0, t - 2)]      # t-2 or earliest
        fl2_g = buf_gray[max(0, t - 3)]      # t-3 or earliest

        feats = compute_features_causal(ft_g, fp_g, ft_b, fp_b, fl1_g, fl2_g, t)
        all_feats.append(feats)

        # Free old frames beyond the rolling window of 4 to save memory
        if t >= 4:
            buf_gray[t - 4] = None
            buf_bgr[t - 4]  = None

        if (t + 1) % 50 == 0 or (t + 1) == n:
            print(f"    Extracting features: {t+1:>5}/{n}", end="\r")

    print()

    # -- Step 2: scale features -----------------------------------------------
    X = pd.DataFrame(all_feats, columns=feature_cols)
    X_scaled = pd.DataFrame(scaler.transform(X), columns=feature_cols)

    # -- Step 3: raw prediction with BACKWARDS confidence threshold -----------
    proba = model.predict_proba(X_scaled)           # shape (n, n_classes)
    raw_preds, overrides = filter_backwards(proba, list(model.classes_))

    n_overridden = sum(overrides.values())
    if n_overridden > 0:
        print(f"    BACKWARDS overrides: {n_overridden} frames (threshold={BACKWARDS_THRESH})")
        for lbl, cnt in sorted(overrides.items()):
            print(f"      -> {lbl}: {cnt}")

    # -- Step 4: causal majority-vote smoothing -------------------------------
    smoothed_preds = smooth_predictions(raw_preds)

    # -- Step 5: image-wise CSV -----------------------------------------------
    rows = []
    for t in range(n):
        rows.append({
            "image_no":      t + 1,
            "filename":      os.path.basename(frame_paths[t]),
            "raw_state":     raw_preds[t],
            "vehicle_state": smoothed_preds[t],
        })
    image_df = pd.DataFrame(rows)
    img_csv  = os.path.join(video_dir, "image_predictions.csv")
    image_df.to_csv(img_csv, index=False)
    print(f"    Saved image predictions -> {img_csv}")

    # -- Step 6: segment generation -------------------------------------------
    segments = []
    seg_start = 0
    for t in range(1, n):
        if smoothed_preds[t] != smoothed_preds[seg_start]:
            segments.append({
                "from_image_no": seg_start + 1,
                "to_image_no":   t,
                "vehicle_state": smoothed_preds[seg_start],
            })
            seg_start = t
    # Close final segment
    segments.append({
        "from_image_no": seg_start + 1,
        "to_image_no":   n,
        "vehicle_state": smoothed_preds[seg_start],
    })

    seg_df  = pd.DataFrame(segments)
    seg_csv = os.path.join(video_dir, "segment_predictions.csv")
    seg_df.to_csv(seg_csv, index=False)
    print(f"    Saved segment predictions -> {seg_csv}")

    # -- Step 7: print summary ------------------------------------------------
    counts = Counter(smoothed_preds)
    print(f"\n    Video     : {folder_name}")
    print(f"    Total frames : {n}")
    print(f"    Segments found : {len(segments)}")
    print("    State distribution:")
    for lbl in LABEL_ORDER:
        c = counts.get(lbl, 0)
        pct = 100.0 * c / n
        print(f"      {lbl:<12}: {c:>5} frames ({pct:>5.1f}%)")

    print("    Segment list:")
    for i, seg in enumerate(segments):
        f_from = seg["from_image_no"]
        f_to   = seg["to_image_no"]
        state  = seg["vehicle_state"]
        print(f"      {i+1:>3} : frames {f_from}-{f_to:<5} -> {state}")

    return image_df, seg_df, n_overridden, overrides


# ===============================================================================
# Batch mode
# ===============================================================================

def run_batch(root_dir, model, scaler, feature_cols):
    """Run inference on every subfolder in root_dir."""
    root_dir = os.path.normpath(root_dir)
    subfolders = sorted([
        d for d in os.listdir(root_dir)
        if os.path.isdir(os.path.join(root_dir, d))
    ])

    if not subfolders:
        print(f"  No subfolders found in {root_dir}")
        return

    print(f"\nBatch mode: {len(subfolders)} video folders found")
    print(f"  Folders: {subfolders}")

    batch_summary = []

    for folder in subfolders:
        video_dir = os.path.join(root_dir, folder)
        image_df, seg_df, n_over, over_detail = process_video(
            video_dir, model, scaler, feature_cols)

        if image_df is not None:
            counts = Counter(image_df["vehicle_state"].tolist())
            n      = len(image_df)
            summary = {"folder": folder, "n_frames": n, "n_overridden": n_over,
                       "override_detail": over_detail}
            for lbl in LABEL_ORDER:
                summary[lbl] = counts.get(lbl, 0)
            batch_summary.append(summary)

    # Print batch summary table
    if batch_summary:
        print(f"\n{'='*90}")
        print("BATCH SUMMARY")
        print(f"{'='*90}")

        header = f"  {'Folder':<8} {'Frames':>6}"
        for lbl in LABEL_ORDER:
            header += f"  {lbl:>11}"
        print(header)
        print(f"  {'-'*8} {'-'*6}" + "".join(f"  {'-'*11}" for _ in LABEL_ORDER))

        for s in batch_summary:
            row = f"  {s['folder']:<8} {s['n_frames']:>6}"
            for lbl in LABEL_ORDER:
                c = s[lbl]
                pct = 100.0 * c / s["n_frames"] if s["n_frames"] > 0 else 0
                row += f"  {c:>5}({pct:>4.1f}%)"
            print(row)

        # BACKWARDS override summary
        print(f"\n  BACKWARDS Override Summary (threshold = {BACKWARDS_THRESH}):")
        print(f"  {'Folder':<8} {'Overridden':>10}  Changed to")
        print(f"  {'-'*8} {'-'*10}  {'-'*40}")
        for s in batch_summary:
            n_o = s["n_overridden"]
            if n_o > 0:
                detail = ", ".join(f"{lbl}: {cnt}" for lbl, cnt in
                                  sorted(s["override_detail"].items()))
            else:
                detail = "(none)"
            print(f"  {s['folder']:<8} {n_o:>10}  {detail}")


# ===============================================================================
# Entry point
# ===============================================================================

def main():
    parser = argparse.ArgumentParser(description="Vehicle state inference pipeline")
    parser.add_argument("--video_dir", type=str, required=True,
                        help="Path to video folder or root folder (with --batch)")
    parser.add_argument("--batch", action="store_true",
                        help="Process all subfolders in video_dir")
    args = parser.parse_args()

    # Load model
    print(f"Loading model from {MODEL_PKL} ...")
    model, scaler, feature_cols, model_name = load_model()
    print(f"  Model: {model_name}, Features: {len(feature_cols)}")

    if args.batch:
        run_batch(args.video_dir, model, scaler, feature_cols)
    else:
        process_video(args.video_dir, model, scaler, feature_cols)

    print("\nDone.")


if __name__ == "__main__":
    main()
