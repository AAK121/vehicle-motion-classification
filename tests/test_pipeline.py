"""Run with: python -m pytest tests"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import config
from features import compute_features, load_gray_bgr
from inference import filter_backwards, load_model, process_video, smooth_predictions


def features_of(prev, curr):
    to_gray = lambda img: cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    p, c = to_gray(prev), to_gray(curr)
    return dict(zip(config.FEATURE_COLS, compute_features(c, p, curr, prev, p, p)))


def test_feature_groups_hold_54_unique_names():
    assert len(config.FEATURE_COLS) == len(set(config.FEATURE_COLS)) == 54


def test_identical_frames_give_zero_motion():
    img = np.random.default_rng(0).integers(0, 255, (90, 120, 3), dtype=np.uint8)
    f = features_of(img, img)
    assert f["diff_mean"] == f["diff_max"] == f["lr_asymmetry"] == 0


def test_change_on_the_right_gives_positive_asymmetry():
    prev = np.zeros((90, 120, 3), dtype=np.uint8)
    curr = prev.copy()
    curr[:, 60:] = 200
    f = features_of(prev, curr)
    g = features_of(prev[:, ::-1].copy(), curr[:, ::-1].copy())
    assert f["lr_asymmetry"] > 0.99 and g["lr_asymmetry"] < -0.99
    assert f["diff_mean"] == g["diff_mean"]


def test_confidence_filter_only_changes_weak_backwards():
    labels = ["AHEAD", "BACKWARDS", "HALTED"]
    proba = np.array([[0.3, 0.6, 0.1], [0.1, 0.8, 0.1], [0.4, 0.3, 0.3]])
    predictions, overrides = filter_backwards(proba, labels)
    assert predictions == ["AHEAD", "BACKWARDS", "AHEAD"]
    assert overrides == {"AHEAD": 1}


def test_smoothing_is_causal():
    raw = ["A"] * 6 + ["B"] * 6
    assert smooth_predictions(raw)[:6] == smooth_predictions(raw[:6])
    assert smooth_predictions(raw)[6] == "A" and smooth_predictions(raw)[8] == "B"


def test_train_and_test_videos_do_not_overlap():
    read = lambda p: pd.read_csv(p, dtype={"video_id": str})
    train, test, labels = map(read, (config.TRAIN_CSV, config.TEST_CSV, config.LABELS_CSV))
    assert not set(train["video_id"]) & set(test["video_id"])
    assert len(labels) == 8008
    assert (train["source"] == "real").sum() + (test["source"] == "real").sum() == 8008


def test_pipeline_runs_on_a_static_video(tmp_path):
    img = np.random.default_rng(1).integers(0, 255, (375, 1242, 3), dtype=np.uint8)
    img = cv2.GaussianBlur(img, (9, 9), 0)
    for i in range(8):
        cv2.imwrite(str(tmp_path / f"{i:06d}.png"), img)
    model, scaler, cols, _ = load_model()
    images, segments, _, _ = process_video(str(tmp_path), model, scaler, cols)
    assert len(images) == 8 and segments["to_image_no"].iloc[-1] == 8
    assert load_gray_bgr(str(tmp_path / "000000.png"))[0].shape == (375, 1242)
