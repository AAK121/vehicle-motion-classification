"""
Extract features, augment the rare classes and split the data by video.
Usage:  python src/extract_features.py
"""

import os
import random
from collections import defaultdict

import cv2
import pandas as pd

from config import (
    AHEAD_SAMPLE, AUG_CSV, DATASET_ROOT, DIFF_THRESH, FEATURE_COLS, FEATURES_DIR,
    LABEL_ORDER, LABELS_CSV, META_COLS, RANDOM_STATE, REAL_CSV, TEST_CSV, TRAIN_CSV,
)
from features import compute_features, load_gray_bgr

ALL_COLS = META_COLS + FEATURE_COLS


# ─── Frame lookup helpers ──────────────────────────────────────────────────────
def build_frame_lookup(df):
    """
    Returns {video_id_str: {image_no_int: filepath_str}}
    video_id is zero-padded to 4 digits to match folder names.
    """
    lookup = {}
    for _, row in df.iterrows():
        vid  = f"{int(row['video_id']):04d}"
        ino  = int(row['image_no'])
        path = os.path.join(DATASET_ROOT, vid, str(row['filename']))
        if vid not in lookup:
            lookup[vid] = {}
        lookup[vid][ino] = path
    return lookup


def get_path(lookup, vid, ino, fallback="earliest"):
    """
    Return filepath for (vid, ino).
    Falls back to earliest (or latest) frame if ino not in the dict.
    vid must already be zero-padded string.
    """
    vid_dict = lookup[vid]
    if ino in vid_dict:
        return vid_dict[ino]
    if fallback == "latest":
        return vid_dict[max(vid_dict)]
    return vid_dict[min(vid_dict)]          # default: earliest


# ─── Step 1 — Extract real features ───────────────────────────────────────────
def step1_extract_real(df, lookup):
    print(f"\n{'='*60}")
    print(f"STEP 1 — Extracting features from {len(df)} real frames")
    print(f"{'='*60}")

    rows = []
    n = len(df)
    for i, (_, row) in enumerate(df.iterrows()):
        vid   = f"{int(row['video_id']):04d}"
        ino   = int(row['image_no'])
        fname = str(row['filename'])
        label = str(row['label'])

        p_t  = get_path(lookup, vid, ino)
        p_p  = get_path(lookup, vid, ino - 1)       # falls back to earliest when ino=1
        p_l1 = get_path(lookup, vid, ino - 2)
        p_l2 = get_path(lookup, vid, ino - 3)

        ft_g, ft_b = load_gray_bgr(p_t)
        fp_g, fp_b = load_gray_bgr(p_p)
        fl1_g, _   = load_gray_bgr(p_l1)
        fl2_g, _   = load_gray_bgr(p_l2)

        feats = compute_features(ft_g, fp_g, ft_b, fp_b, fl1_g, fl2_g)
        rows.append([vid, ino, fname, label, "real"] + feats)

        if (i + 1) % 200 == 0 or (i + 1) == n:
            print(f"  {i+1:>5}/{n}  ({100*(i+1)/n:.1f}%)", end="\r")

    print(f"\n  Done. {len(rows)} rows extracted.")
    return pd.DataFrame(rows, columns=ALL_COLS)


# ─── Step 2 — Augmentation A: horizontal flip ─────────────────────────────────
def step2_augment_flips(real_df, lookup):
    print(f"\n{'='*60}")
    print("STEP 2 — Augmentation A: horizontal flips (SHARP turns)")
    print(f"{'='*60}")

    sharp_df = real_df[real_df["label"].isin(["SHARP-LEFT", "SHARP-RIGHT"])].copy()
    flip_label = {"SHARP-LEFT": "SHARP-RIGHT", "SHARP-RIGHT": "SHARP-LEFT"}

    rows = []
    n = len(sharp_df)
    for i, (_, row) in enumerate(sharp_df.iterrows()):
        vid   = f"{int(row['video_id']):04d}"
        ino   = int(row["image_no"])
        fname = str(row["filename"])
        new_label = flip_label[row["label"]]

        p_t  = get_path(lookup, vid, ino)
        p_p  = get_path(lookup, vid, ino - 1)
        p_l1 = get_path(lookup, vid, ino - 2)
        p_l2 = get_path(lookup, vid, ino - 3)

        ft_g, ft_b = load_gray_bgr(p_t)
        fp_g, fp_b = load_gray_bgr(p_p)
        fl1_g, _   = load_gray_bgr(p_l1)
        fl2_g, _   = load_gray_bgr(p_l2)

        # Flip all horizontally in memory
        ft_g  = cv2.flip(ft_g,  1)
        ft_b  = cv2.flip(ft_b,  1)
        fp_g  = cv2.flip(fp_g,  1)
        fp_b  = cv2.flip(fp_b,  1)
        fl1_g = cv2.flip(fl1_g, 1)
        fl2_g = cv2.flip(fl2_g, 1)

        feats = compute_features(ft_g, fp_g, ft_b, fp_b, fl1_g, fl2_g)
        rows.append([vid, ino, fname, new_label, "horizontal_flip"] + feats)

        if (i + 1) % 50 == 0 or (i + 1) == n:
            print(f"  {i+1:>4}/{n}", end="\r")

    print(f"\n  Done. {len(rows)} flipped rows (SHARP-LEFT<->SHARP-RIGHT).")
    return pd.DataFrame(rows, columns=ALL_COLS)


# ─── Step 3 — Augmentation B: temporal reversal ───────────────────────────────
def step3_augment_reversal(real_df, lookup):
    print(f"\n{'='*60}")
    print("STEP 3 — Augmentation B: temporal reversal (AHEAD -> BACKWARDS)")
    print(f"{'='*60}")

    # Filter AHEAD with sufficient motion
    candidates = real_df[
        (real_df["label"] == "AHEAD") & (real_df["diff_mean"] > DIFF_THRESH)
    ].copy()
    print(f"  AHEAD frames with diff_mean > {DIFF_THRESH}: {len(candidates)}")

    n_sample = min(AHEAD_SAMPLE, len(candidates))
    sampled  = candidates.sample(n=n_sample, random_state=RANDOM_STATE)
    print(f"  Sampling {n_sample} for reversal (seed={RANDOM_STATE})")

    rows = []
    for i, (_, row) in enumerate(sampled.iterrows()):
        vid = f"{int(row['video_id']):04d}"
        ino = int(row["image_no"])

        # Swap roles: old frame_prev -> new frame_t, old frame_t -> new frame_prev
        p_new_ft = get_path(lookup, vid, ino - 1)          # old frame_prev (earlier)
        p_new_fp = get_path(lookup, vid, ino)               # old frame_t    (later)

        # Lag frames travel forward in original time (backward in reversed time)
        p_l1 = get_path(lookup, vid, ino + 1, fallback="latest")
        p_l2 = get_path(lookup, vid, ino + 2, fallback="latest")

        ft_g, ft_b = load_gray_bgr(p_new_ft)
        fp_g, fp_b = load_gray_bgr(p_new_fp)
        fl1_g, _   = load_gray_bgr(p_l1)
        fl2_g, _   = load_gray_bgr(p_l2)

        feats    = compute_features(ft_g, fp_g, ft_b, fp_b, fl1_g, fl2_g)
        new_fname = os.path.basename(p_new_ft)
        rows.append([vid, ino - 1, new_fname, "BACKWARDS", "temporal_reversal"] + feats)

        if (i + 1) % 100 == 0 or (i + 1) == n_sample:
            print(f"  {i+1:>4}/{n_sample}", end="\r")

    print(f"\n  Done. {len(rows)} reversed rows labelled BACKWARDS.")
    return pd.DataFrame(rows, columns=ALL_COLS)


# ─── Step 4 — Combine and save ────────────────────────────────────────────────
def step4_save_augmented(real_df, flip_df, rev_df):
    print(f"\n{'='*60}")
    print("STEP 4 — Combining and saving augmented_features.csv")
    print(f"{'='*60}")

    aug_df = pd.concat([real_df, flip_df, rev_df], ignore_index=True)
    aug_df.to_csv(AUG_CSV, index=False)
    print(f"  Saved {len(aug_df)} rows -> {AUG_CSV}")

    print("\n  Class distribution:")
    total = len(aug_df)
    for lbl in LABEL_ORDER:
        n = (aug_df["label"] == lbl).sum()
        print(f"  {lbl:<12}: {n:>5} frames ({100*n/total:>5.1f}%)")

    return aug_df


# ─── Step 5 — Train / test split by video ─────────────────────────────────────
def step5_split(aug_df):
    print(f"\n{'='*60}")
    print("STEP 5 — Train/test split by video (about 70/30 within each dominant label)")
    print(f"{'='*60}")

    # Normalise video_id to zero-padded string (survives CSV round-trip)
    aug_df["video_id"] = aug_df["video_id"].apply(lambda x: f"{int(x):04d}")

    # Dominant label per video. Synthetic BACKWARDS rows are ignored.
    real_mask = aug_df["label"].isin(["AHEAD", "HALTED", "SHARP-LEFT", "SHARP-RIGHT"])
    real_only = aug_df[real_mask]

    video_ids = sorted(aug_df["video_id"].unique())
    dominant  = {}
    for vid in video_ids:
        v = real_only[real_only["video_id"] == vid]["label"]
        dominant[vid] = v.value_counts().idxmax() if len(v) > 0 else "AHEAD"

    # Group videos by dominant label
    groups = defaultdict(list)
    for vid in video_ids:
        groups[dominant[vid]].append(vid)

    # For each group take ~30% for test; ensure at least 1 video in train per group
    random.seed(RANDOM_STATE)
    train_vids, test_vids = [], []
    for lbl in LABEL_ORDER:
        vids = sorted(groups[lbl])
        if not vids:
            continue
        random.shuffle(vids)
        n_test = max(0, round(len(vids) * 0.30))
        # Never put all videos in test
        n_test = min(n_test, len(vids) - 1)
        test_vids.extend(vids[:n_test])
        train_vids.extend(vids[n_test:])

    print(f"  Train videos ({len(train_vids)}): {sorted(train_vids)}")
    print(f"  Test  videos ({len(test_vids)}):  {sorted(test_vids)}")

    train_df = aug_df[aug_df["video_id"].isin(train_vids)].copy()
    test_df  = aug_df[aug_df["video_id"].isin(test_vids)].copy()

    train_df.to_csv(TRAIN_CSV, index=False)
    test_df.to_csv(TEST_CSV,  index=False)

    print(f"\n  Saved train ({len(train_df)} rows) -> {TRAIN_CSV}")
    print(f"  Saved test  ({len(test_df)} rows)  -> {TEST_CSV}")

    # Distribution table
    t_total = len(train_df)
    e_total = len(test_df)
    parts = {lbl: (
        (train_df["label"] == lbl).sum(),
        (test_df["label"]  == lbl).sum()
    ) for lbl in LABEL_ORDER}

    print("\n  " + "-" * 54)
    print(f"  {'Label':<12} {'TRAIN':>8}  {'TEST':>8}")
    print("  " + "-" * 54)
    for lbl in LABEL_ORDER:
        nt, ne = parts[lbl]
        print(f"  {lbl:<12} {nt:>8}  {ne:>8}")
    print("  " + "-" * 54)
    print(f"  {'TOTAL':<12} {t_total:>8}  {e_total:>8}")

    return train_df, test_df


# ─── Step 6 — Per-class feature means ────────────────────────────────────────
def step6_feature_means(aug_df):
    print(f"\n{'='*60}")
    print("STEP 6 — Per-class feature means")
    print(f"{'='*60}")

    labels_present = [l for l in LABEL_ORDER if l in aug_df["label"].values]
    means = aug_df.groupby("label")[FEATURE_COLS].mean()

    col_w   = max(len(c) for c in FEATURE_COLS) + 2
    val_w   = 10
    header  = f"  {'Feature':<{col_w}}" + "".join(f"{l:>{val_w}}" for l in labels_present)
    sep     = "  " + "-" * (col_w + val_w * len(labels_present))

    print(header)
    print(sep)
    for feat in FEATURE_COLS:
        row = f"  {feat:<{col_w}}"
        for lbl in labels_present:
            if lbl in means.index:
                row += f"{means.loc[lbl, feat]:>{val_w}.4f}"
            else:
                row += f"{'N/A':>{val_w}}"
        print(row)


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    os.makedirs(FEATURES_DIR, exist_ok=True)

    print("Loading master_labels.csv ...")
    df     = pd.read_csv(LABELS_CSV)
    # Normalise video_id to zero-padded string for path building
    df["video_id"] = df["video_id"].apply(lambda x: f"{int(x):04d}")
    lookup = build_frame_lookup(df)
    print(f"  {len(df)} labelled frames across {df['video_id'].nunique()} videos")

    real_df = step1_extract_real(df, lookup)
    real_df.to_csv(REAL_CSV, index=False)
    print(f"\n  Saved {len(real_df)} rows -> {REAL_CSV}")

    flip_df = step2_augment_flips(real_df, lookup)
    rev_df  = step3_augment_reversal(real_df, lookup)
    aug_df  = step4_save_augmented(real_df, flip_df, rev_df)

    train_df, test_df = step5_split(aug_df)
    step6_feature_means(aug_df)

    print(f"\n{'='*60}")
    print("All done.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
