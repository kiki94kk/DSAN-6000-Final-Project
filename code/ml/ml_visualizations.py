#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Simple visualization script for ML results.

Usage (on master node, from project root):
    python code/ml/ml_visualizations.py
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def ensure_output_dir(path: str) -> None:
    """Create directory if it does not exist."""
    os.makedirs(path, exist_ok=True)


def load_single_csv(dir_path: str) -> pd.DataFrame:
    """
    Load a single CSV from a directory where Spark wrote part files.
    Assumes there is exactly one CSV file in that folder.
    """
    files = [f for f in os.listdir(dir_path) if f.endswith(".csv")]
    if not files:
        raise FileNotFoundError(f"No CSV files found in {dir_path}")
    csv_path = os.path.join(dir_path, files[0])
    return pd.read_csv(csv_path)


def plot_feature_importance():
    df = load_single_csv("data/csv/ml_feature_importance_classifier")

    # Sort by importance descending
    df = df.sort_values("importance", ascending=False)

    plt.figure(figsize=(10, 6))
    plt.barh(df["feature"], df["importance"])
    plt.xlabel("Importance")
    plt.title("RandomForest Feature Importance (Classification)")
    plt.gca().invert_yaxis()
    ensure_output_dir("data/plots")
    plt.tight_layout()
    plt.savefig("data/plots/ml_rf_feature_importance.png", dpi=200)
    plt.close()


def plot_confusion_matrix():
    df = load_single_csv("data/csv/ml_classification_confusion_matrix")

    # Pivot to matrix: rows = true label, cols = prediction
    cm = df.pivot(index="label_cls", columns="prediction", values="count").fillna(0)
    labels = sorted(cm.index.tolist())

    plt.figure(figsize=(5, 4))
    plt.imshow(cm.values, interpolation="nearest")
    plt.title("Confusion Matrix (Classification)")
    plt.colorbar()
    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels)
    plt.yticks(tick_marks, labels)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")

    # Add text annotations
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, int(cm.values[i, j]),
                ha="center", va="center", color="white"
                if cm.values[i, j] > cm.values.max() / 2 else "black"
            )

    ensure_output_dir("data/plots")
    plt.tight_layout()
    plt.savefig("data/plots/ml_rf_confusion_matrix.png", dpi=200)
    plt.close()


def plot_regression_pred_vs_true():
    df = load_single_csv("data/csv/ml_regression_predictions_sample")

    if "label_reg" not in df.columns or "prediction" not in df.columns:
        print("[WARN] Columns label_reg or prediction not found; skip regression plot.")
        return

    plt.figure(figsize=(6, 6))
    plt.scatter(df["label_reg"], df["prediction"], alpha=0.3)
    max_val = max(df["label_reg"].max(), df["prediction"].max())
    plt.plot([0, max_val], [0, max_val], "r--", linewidth=1)
    plt.xlabel("True engagement (label_reg)")
    plt.ylabel("Predicted engagement")
    plt.title("Regression: True vs Predicted Engagement")
    ensure_output_dir("data/plots")
    plt.tight_layout()
    plt.savefig("data/plots/ml_regression_pred_vs_true.png", dpi=200)
    plt.close()


def main():
    plot_feature_importance()
    plot_confusion_matrix()
    plot_regression_pred_vs_true()
    print("[INFO] Saved plots to data/plots/.")


if __name__ == "__main__":
    main()
