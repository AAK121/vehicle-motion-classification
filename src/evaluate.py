"""
Evaluate the saved model on the seven held out videos and draw the figures.
Usage:  python src/evaluate.py
"""

import json
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from config import (
    COURSE_JSON, FEATURE_GROUPS, FIGURES_DIR, LABEL_ORDER, LABELS_CSV, MODEL_PKL, RANDOM_STATE,
    TEST_CSV, TEST_JSON, TRAIN_CSV,
)
from inference import filter_backwards

BLUE, GREY = "#2f6690", "#b8c4cc"
NAMES = {"AHEAD": "Ahead", "HALTED": "Halted", "BACKWARDS": "Backwards",
         "SHARP-LEFT": "Sharp Left", "SHARP-RIGHT": "Sharp Right"}
plt.rcParams.update({"font.size": 9, "font.family": "serif", "pdf.fonttype": 42})


def score(y_true, y_pred, labels):
    """Accuracy, macro F1 over the given labels and the per class scores."""
    p, r, f, n = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    return {
        "n": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f.mean(),
        "per_class": {label: {"precision": p[i], "recall": r[i], "f1": f[i],
                              "support": int(n[i])} for i, label in enumerate(labels)},
    }


def print_scores(title, result):
    print(f"\n{title}: n={result['n']}  accuracy={result['accuracy']:.4f}  "
          f"macro F1={result['macro_f1']:.4f}")
    for label, s in result["per_class"].items():
        print(f"  {label:<12} P={s['precision']:.3f}  R={s['recall']:.3f}  "
              f"F1={s['f1']:.3f}  n={s['support']}")


def save(fig, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_class_distribution(labelled, augmented):
    fig, ax = plt.subplots(figsize=(5.8, 2.5))
    x = np.arange(len(LABEL_ORDER))
    for offset, labels, color, name in [
        (-0.2, labelled, BLUE, "Labelled frames"),
        (0.2, augmented, GREY, "After mirroring and reversal"),
    ]:
        counts = labels.value_counts().reindex(LABEL_ORDER, fill_value=0)
        bars = ax.bar(x + offset, counts, 0.4, color=color, label=name)
        ax.bar_label(bars, fmt="{:,.0f}", fontsize=7, padding=1)
    ax.set_xticks(x, [NAMES[label] for label in LABEL_ORDER])
    ax.set_ylabel("Frames")
    ax.set_ylim(0, 7200)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    save(fig, "class_distribution")


def plot_confusion(y_true, y_pred):
    matrix = confusion_matrix(y_true, y_pred, labels=LABEL_ORDER)
    share = matrix / matrix.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.4, 3.5))
    image = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i, j]:,}\n{share[i, j]:.0%}", ha="center",
                    va="center", fontsize=7.5,
                    color="white" if share[i, j] > 0.55 else "black")
    ax.set_xticks(range(len(LABEL_ORDER)), [NAMES[l] for l in LABEL_ORDER],
                  rotation=30, ha="right")
    ax.set_yticks(range(len(LABEL_ORDER)), [NAMES[l] for l in LABEL_ORDER])
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    fig.colorbar(image, ax=ax, label="Share of true class", shrink=0.85)
    save(fig, "confusion_matrix")
    return matrix


def barh(ax, names, values, title):
    bars = ax.barh(names, values, color=BLUE)
    ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=2)
    ax.invert_yaxis()
    ax.set_xlim(0, max(values) * 1.25)
    ax.set_title(title, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)


def plot_importance(ablation, importance):
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.4, 2.8))
    groups = sorted(ablation, key=lambda g: -ablation[g]["drop"])
    barh(left, [f"{g} ({len(FEATURE_GROUPS[g])})" for g in groups],
         [ablation[g]["drop"] for g in groups], "Group ablation: macro F1 drop")
    top = list(importance.items())[:10]
    barh(right, [k for k, _ in top], [v for _, v in top],
         "Permutation importance (top 10)")
    fig.tight_layout(w_pad=2.0)
    save(fig, "feature_importance")


def main():
    with open(MODEL_PKL, "rb") as f:
        saved = pickle.load(f)
    model, scaler, cols = saved["model"], saved["scaler"], saved["feature_cols"]

    dtypes = {"video_id": str, "label": object}
    train_df = pd.read_csv(TRAIN_CSV, dtype=dtypes)
    test_df = pd.read_csv(TEST_CSV, dtype=dtypes)
    X = pd.DataFrame(scaler.transform(test_df[cols]), columns=cols)
    y = test_df["label"].to_numpy()

    unfiltered = model.predict(X)
    filtered, _ = filter_backwards(model.predict_proba(X), list(model.classes_))
    filtered = np.array(filtered, dtype=object)
    ahead = np.full(len(y), "AHEAD", dtype=object)

    results = {
        "without_filter": score(y, unfiltered, LABEL_ORDER),
        "with_filter": score(y, filtered, LABEL_ORDER),
        "always_ahead": score(y, ahead, LABEL_ORDER),
    }
    for title, result in results.items():
        print_scores(title, result)

    importance = permutation_importance(
        model, X, y, n_repeats=10, random_state=RANDOM_STATE,
        scoring="f1_macro", n_jobs=-1).importances_mean
    order = np.argsort(importance)[::-1]
    results["permutation_importance"] = {cols[i]: importance[i] for i in order}
    print("\nTop 20 features by permutation importance")
    for rank, i in enumerate(order[:20], 1):
        print(f"  {rank:>2}  {cols[i]:<20}{importance[i]:.4f}")

    labelled = pd.read_csv(LABELS_CSV, dtype={"video_id": str})["label"]
    plot_class_distribution(labelled, pd.concat([train_df["label"], test_df["label"]]))
    results["confusion_matrix"] = plot_confusion(y, filtered).tolist()
    plot_importance(json.loads(COURSE_JSON.read_text())["ablation"],
                    results["permutation_importance"])

    TEST_JSON.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved {TEST_JSON.name} and figures")


if __name__ == "__main__":
    main()
