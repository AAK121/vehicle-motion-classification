# Vehicle Motion State Classification from Dashcam Video

Classifies every frame of a dashcam sequence as **Ahead**, **Halted**, **Backwards**, **Sharp Left** or **Sharp Right**, using hand designed features and classical machine learning.

Course project for DS 203 Programming for Data Science, IIT Bombay, January to April 2026.
Author: Alok Ashok Kale. Guide: Prof. Vinay Kulkarni.

**[Read the full report (PDF)](report/Vehicle_Motion_Classification_Report.pdf)**

## Overview

- **Annotation:** an OpenCV tool was built to label 8,008 frames from 21 videos.
- **Features:** 54 features in 7 groups are computed from the current and earlier frames only. Deep learning and dense optical flow were not allowed as model input.
- **Class imbalance:** mirroring of turn frames, temporal reversal of forward frames, and SMOTE.
- **Evaluation:** four classifiers are compared with 5 fold GroupKFold by video, so frames of one video never appear in both training and validation.
- **Inference:** per frame probabilities, a confidence filter for Backwards and a causal 5 frame majority vote.

## Results

Cross validation on the 14 training videos (mean ± standard deviation):

| Model | Macro F1 | Accuracy |
|---|---|---|
| **SVM, RBF kernel** | **0.476 ± 0.179** | 0.693 ± 0.067 |
| Gradient boosting | 0.425 ± 0.107 | 0.774 ± 0.048 |
| Logistic regression | 0.413 ± 0.134 | 0.511 ± 0.051 |
| Random forest | 0.399 ± 0.106 | 0.787 ± 0.048 |

The SVM was selected because macro F1 weights all classes equally. On the 7 test videos it reaches **71.3% accuracy** and **0.365 macro F1**, against 64.1% and 0.156 for always predicting Ahead.

| Class | Precision | Recall | F1 | Samples |
|---|---|---|---|---|
| Ahead | 0.714 | 0.984 | 0.828 | 2,436 |
| Halted | 0.989 | 0.485 | 0.651 | 532 |
| Backwards | 0.200 | 0.003 | 0.005 | 381 |
| Sharp Left | 0.229 | 0.084 | 0.123 | 226 |
| Sharp Right | 0.372 | 0.155 | 0.219 | 226 |

<p align="center">
  <img src="results/figures/confusion_matrix.png" width="46%" alt="Confusion matrix on the test videos">
  <img src="results/figures/feature_importance.png" width="52%" alt="Feature group ablation and permutation importance">
</p>

### Limitations

- The videos contain no reversing. All Backwards samples are time reversed forward pairs, and the class was not learned.
- Turns are rarely recognised, because the features capture the amount of motion better than its direction.
- Augmentation was applied before the split, so the test set includes 607 augmented samples next to 3,194 real frames. The `source` column in the feature tables identifies them.
- Processing speed was not measured.

## Repository structure

```
src/
  config.py               paths, constants and feature groups
  labeller.py             frame annotation tool
  features.py             the 54 features
  extract_features.py     feature extraction, augmentation and split by video
  train_models.py         cross validation, ablation and final model
  evaluate.py             test scores and figures
  inference.py            frame and segment predictions for new videos
  optical_flow_check.py   comparison with Farneback optical flow
data/labels/              frame labels
data/features/            training and test feature tables
models/best_model.pkl     trained SVM with its scaler
results/                  scores and figures
report/                   report (PDF and LaTeX)
tests/                    unit tests
```

## Usage

```bash
pip install -r requirements.txt

python src/evaluate.py          # reproduce the test scores and figures
python src/train_models.py      # repeat cross validation and training (slow)
python -m pytest tests
```

These commands need only the files in this repository. `results/course_results.json` holds the submitted cross validation scores. Repeated runs can differ by up to about 0.01 for logistic regression and gradient boosting, depending on library versions.

The steps below also need image folders named `0000`, `0001` and so on in `data/images`, or in the folder given by the `VMC_DATASET` environment variable.

```bash
python src/labeller.py --video_dir data/images/0000     # label one video
python src/labeller.py --merge                          # merge all label files
python src/extract_features.py
python src/inference.py --video_dir data/images/0000
python src/optical_flow_check.py
```

## Dataset

The images were supplied by the course and are not included. The number of sequences and frames matches the training set of the [KITTI tracking benchmark](https://www.cvlibs.net/datasets/kitti/eval_tracking.php) (Geiger, Lenz and Urtasun, CVPR 2012).
