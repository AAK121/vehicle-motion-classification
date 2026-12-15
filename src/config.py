"""Shared paths, constants and feature definitions."""

import os
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Image folders 0000 to 0020. Set VMC_DATASET to use another location.
DATASET_ROOT = Path(os.environ.get("VMC_DATASET", ROOT / "data" / "images"))
LABELS_DIR = ROOT / "data" / "labels"
FEATURES_DIR = ROOT / "data" / "features"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

LABELS_CSV = LABELS_DIR / "master_labels.csv"
REAL_CSV = FEATURES_DIR / "real_features.csv"
AUG_CSV = FEATURES_DIR / "augmented_features.csv"
TRAIN_CSV = FEATURES_DIR / "train_features.csv.gz"
TEST_CSV = FEATURES_DIR / "test_features.csv.gz"
MODEL_PKL = ROOT / "models" / "best_model.pkl"
COURSE_JSON = RESULTS_DIR / "course_results.json"      # cross validation as submitted
TRAINING_JSON = RESULTS_DIR / "training_results.json"  # written by train_models.py
TEST_JSON = RESULTS_DIR / "test_results.json"

RANDOM_STATE = 42
SMOTE_MIN = 1000
AHEAD_SAMPLE = 1000        # forward pairs reversed to create BACKWARDS samples
DIFF_THRESH = 15.0         # minimum diff_mean for a pair to be reversed
SMOOTH_WINDOW = 5
BACKWARDS_THRESH = 0.7
EPS = 1e-6

LABEL_ORDER = ["AHEAD", "HALTED", "BACKWARDS", "SHARP-LEFT", "SHARP-RIGHT"]
META_COLS = ["video_id", "image_no", "filename", "label", "source"]

FEATURE_GROUPS = OrderedDict([
    ("Difference magnitude", [
        "diff_mean", "diff_std", "diff_p75", "diff_p90",
        "diff_active_10", "diff_active_20",
        "diff_mean_lag1", "diff_mean_lag2", "diff_max"]),
    ("Directional asymmetry", [
        "diff_left_mean", "diff_right_mean", "diff_top_mean", "diff_bot_mean",
        "diff_centre_mean", "diff_periph_mean",
        "lr_asymmetry", "tb_asymmetry", "cp_asymmetry"]),
    ("Edge centre shift", [
        "edge_cx_t", "edge_cx_shift", "edge_cy_shift",
        "edge_density_t", "edge_density_delta"]),
    ("Sobel gradient", [
        "grad_mag_mean", "grad_mag_std", "mean_gx", "mean_gy", "gx_gy_ratio",
        "diff_grad_x", "diff_grad_y", "diff_grad_xy_ratio",
        *[f"grad_angle_bin{i}" for i in range(8)]]),
    ("Laplacian sharpness", ["sharpness_t", "sharpness_prev", "sharpness_delta"]),
    ("3x3 grid motion", [f"grid_{r}{c}" for r in range(3) for c in range(3)]),
    ("Colour channel", ["color_B_diff", "color_G_diff", "color_R_diff"]),
])
FEATURE_COLS = [name for names in FEATURE_GROUPS.values() for name in names]
