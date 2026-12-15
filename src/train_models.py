"""
Compare four classifiers with video level cross validation, then train and save
the one with the best mean macro F1.
Usage:  python src/train_models.py
"""

import json
import pickle
import warnings
from collections import OrderedDict

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import (
    FEATURE_COLS, FEATURE_GROUPS, MODEL_PKL, RANDOM_STATE, SMOTE_MIN,
    TRAIN_CSV, TRAINING_JSON,
)


def smote_strategy(y, min_target=SMOTE_MIN):
    """Return the target count for each class that has fewer than min_target samples."""
    counts = pd.Series(y).value_counts()
    strategy = {label: min_target for label, n in counts.items() if n < min_target}
    return strategy if strategy else "auto"


def define_models():
    return OrderedDict([
        ("Logistic Regression", LogisticRegression(
            C=1.0, max_iter=1000, class_weight="balanced", solver="lbfgs",
            random_state=RANDOM_STATE)),
        ("Random Forest", RandomForestClassifier(
            n_estimators=300, max_depth=None, min_samples_leaf=2,
            class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE)),
        ("Gradient Boosting", GradientBoostingClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=5, subsample=0.8,
            random_state=RANDOM_STATE)),
        ("SVC", SVC(
            kernel="rbf", C=10, gamma="scale", class_weight="balanced",
            probability=True, random_state=RANDOM_STATE)),
    ])


def score_fold(model, X, y, train_idx, val_idx):
    """Fit SMOTE, scaler and model on one training fold and score its validation fold."""
    y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
    pipe = ImbPipeline([
        ("smote", SMOTE(sampling_strategy=smote_strategy(y_tr),
                        random_state=RANDOM_STATE)),
        ("scaler", StandardScaler()),
        ("model", clone(model)),
    ])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        pipe.fit(X.iloc[train_idx], y_tr)
    y_pred = pipe.predict(X.iloc[val_idx])
    return (accuracy_score(y_val, y_pred),
            f1_score(y_val, y_pred, average="macro", zero_division=0))


def run_group_cv(model, train_df, feature_cols=FEATURE_COLS, n_splits=5):
    """Cross validate with GroupKFold on video_id. Returns (accuracy, macro F1) arrays."""
    X, y, groups = train_df[feature_cols], train_df["label"], train_df["video_id"]
    folds = GroupKFold(n_splits=n_splits).split(X, y, groups)
    scores = Parallel(n_jobs=-1)(
        delayed(score_fold)(model, X, y, tr, val) for tr, val in folds)
    accuracy, macro_f1 = np.array(scores).T
    return accuracy, macro_f1


def compare_models(models, train_df):
    """Cross validate every model. Returns (results, name of the best model)."""
    results = {}
    print(f"\n{'Model':<22}{'CV accuracy':>20}{'CV macro F1':>20}")
    for name, model in models.items():
        acc, f1 = run_group_cv(model, train_df)
        results[name] = {
            "accuracy_mean": acc.mean(), "accuracy_std": acc.std(),
            "macro_f1_mean": f1.mean(), "macro_f1_std": f1.std(),
            "macro_f1_folds": f1.tolist(),
        }
        print(f"{name:<22}{acc.mean():>11.4f} ± {acc.std():.4f}"
              f"{f1.mean():>11.4f} ± {f1.std():.4f}")
    best = max(results, key=lambda name: results[name]["macro_f1_mean"])
    print(f"\nBest model by macro F1: {best}")
    return results, best


def run_ablation(model, train_df, baseline_f1):
    """Remove one feature group at a time and measure the drop in macro F1."""
    results = {}
    print(f"\n{'Removed group':<26}{'n':>4}{'macro F1':>11}{'drop':>9}")
    for group, names in FEATURE_GROUPS.items():
        kept = [c for c in FEATURE_COLS if c not in names]
        _, f1 = run_group_cv(model, train_df, feature_cols=kept)
        results[group] = {"n_features": len(names), "macro_f1": f1.mean(),
                          "drop": baseline_f1 - f1.mean()}
        print(f"{group:<26}{len(names):>4}{f1.mean():>11.4f}"
              f"{baseline_f1 - f1.mean():>9.4f}")
    return results


def train_final_model(model, train_df):
    """Fit SMOTE, the scaler and the model on all training videos."""
    X, y = train_df[FEATURE_COLS], train_df["label"]
    smote = SMOTE(sampling_strategy=smote_strategy(y), random_state=RANDOM_STATE)
    X_res, y_res = smote.fit_resample(X, y)
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X_res), columns=FEATURE_COLS)
    return clone(model).fit(X_scaled, y_res), scaler


def main():
    train_df = pd.read_csv(TRAIN_CSV, dtype={"video_id": str, "label": object})
    print(f"Training samples: {len(train_df)} from {train_df['video_id'].nunique()} videos")

    models = define_models()
    cv_results, best = compare_models(models, train_df)
    ablation = run_ablation(models[best], train_df, cv_results[best]["macro_f1_mean"])

    model, scaler = train_final_model(models[best], train_df)
    MODEL_PKL.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PKL, "wb") as f:
        pickle.dump({"model": model, "scaler": scaler,
                     "feature_cols": FEATURE_COLS, "model_name": best}, f)

    TRAINING_JSON.parent.mkdir(parents=True, exist_ok=True)
    TRAINING_JSON.write_text(json.dumps(
        {"best_model": best, "cross_validation": cv_results, "ablation": ablation},
        indent=2) + "\n")
    print(f"\nSaved {MODEL_PKL.name} and {TRAINING_JSON.name}")


if __name__ == "__main__":
    main()
