#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Simple visualization script for ML results.

Usage (from project root, in DSAN5000 env):
    python code/ml/ml_visualizations.py
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# pip install scikit-learn
from sklearn.metrics import roc_curve, precision_recall_curve, auc


BASE_DIR = "data/csv/milestone3-ml"
PLOTS_DIR = "data/plots/milestone3-ml"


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


# =========================================================
# 1) Feature importance bar chart
# =========================================================
def plot_feature_importance():
    dir_path = os.path.join(BASE_DIR, "ml_feature_importance_classifier")
    df = load_single_csv(dir_path)

    df = df.sort_values("importance", ascending=False)

    plt.figure(figsize=(10, 6))
    plt.barh(df["feature"], df["importance"])
    plt.xlabel("Importance")
    plt.title("RandomForest Feature Importance (Classification)")
    plt.gca().invert_yaxis()
    ensure_output_dir(PLOTS_DIR)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "ml_rf_feature_importance.png"), dpi=200)
    plt.close()


# =========================================================
# 2) Confusion matrix 
# =========================================================
def plot_confusion_matrix():
    dir_path = os.path.join(BASE_DIR, "ml_classification_confusion_matrix")
    df = load_single_csv(dir_path)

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

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm.values[i, j])
            plt.text(
                j,
                i,
                val,
                ha="center",
                va="center",
                color="white" if val > cm.values.max() / 2 else "black",
            )

    ensure_output_dir(PLOTS_DIR)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "ml_rf_confusion_matrix.png"), dpi=200)
    plt.close()


# =========================================================
# 3) Regression true vs predicted
# =========================================================
def plot_regression_pred_vs_true():
    dir_path = os.path.join(BASE_DIR, "ml_regression_predictions_sample")
    df = load_single_csv(dir_path)

    if "label_reg" not in df.columns or "prediction" not in df.columns:
        print("[WARN] Columns label_reg or prediction not found; skip regression plot.")
        return

    plt.figure(figsize=(6, 6))
    plt.scatter(df["label_reg"], df["prediction"], alpha=0.3)
    max_val = max(df["label_reg"].max(), df["prediction"].max())
    min_val = min(df["label_reg"].min(), df["prediction"].min())
    plt.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1)
    plt.xlabel("True engagement (label_reg)")
    plt.ylabel("Predicted engagement")
    plt.title("Regression: True vs Predicted Engagement")
    ensure_output_dir(PLOTS_DIR)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "ml_regression_pred_vs_true.png"), dpi=200)
    plt.close()


# =========================================================
# 4) ROC & PR curves
# =========================================================
def plot_roc_and_pr_curves():
    dir_path = os.path.join(BASE_DIR, "ml_classification_predictions_sample")
    df = load_single_csv(dir_path)

    if "label_cls" not in df.columns or "prob_positive" not in df.columns:
        print("[WARN] label_cls or prob_positive not found; skip ROC/PR plots.")
        return

    y_true = df["label_cls"].values
    y_score = df["prob_positive"].values

    # ROC
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, linewidth=2)
    plt.plot([0, 1], [0, 1], "k--", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve (AUC = {roc_auc:.3f})")
    ensure_output_dir(PLOTS_DIR)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "ml_rf_roc_curve.png"), dpi=200)
    plt.close()

    # Precision-Recall
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    pr_auc = auc(recall, precision)

    plt.figure(figsize=(6, 6))
    plt.plot(recall, precision, linewidth=2)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall Curve (AUC = {pr_auc:.3f})")
    ensure_output_dir(PLOTS_DIR)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "ml_rf_pr_curve.png"), dpi=200)
    plt.close()


# =========================================================
# 5) Prediction distributions
# =========================================================
def plot_prediction_distributions():
    # Classification prob distribution
    cls_dir = os.path.join(BASE_DIR, "ml_classification_predictions_sample")
    cls_df = load_single_csv(cls_dir)

    if "label_cls" in cls_df.columns and "prob_positive" in cls_df.columns:
        plt.figure(figsize=(8, 5))
        plt.hist(
            cls_df.loc[cls_df["label_cls"] == 0, "prob_positive"],
            bins=30,
            alpha=0.6,
            label="Negative (label=0)",
        )
        plt.hist(
            cls_df.loc[cls_df["label_cls"] == 1, "prob_positive"],
            bins=30,
            alpha=0.6,
            label="Positive (label=1)",
        )
        plt.xlabel("Predicted probability for class 1")
        plt.ylabel("Count")
        plt.title("Distribution of Predicted Probabilities (Classification)")
        plt.legend()
        ensure_output_dir(PLOTS_DIR)
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, "ml_rf_prob_distribution.png"), dpi=200)
        plt.close()
    else:
        print("[WARN] Skip classification probability distribution plot.")

    # Regression prediction distribution
    reg_dir = os.path.join(BASE_DIR, "ml_regression_predictions_sample")
    reg_df = load_single_csv(reg_dir)

    if "prediction" in reg_df.columns:
        plt.figure(figsize=(8, 5))
        plt.hist(reg_df["prediction"], bins=40, alpha=0.7)
        plt.xlabel("Predicted engagement")
        plt.ylabel("Count")
        plt.title("Distribution of Predicted Engagement (Regression)")
        ensure_output_dir(PLOTS_DIR)
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, "ml_gbt_pred_distribution.png"), dpi=200)
        plt.close()
    else:
        print("[WARN] Skip regression prediction distribution plot.")


# =========================================================
# 6) Model comparison charts 
# =========================================================
def plot_model_comparison():
    # Classification metrics
    cls_eval_dir = os.path.join(BASE_DIR, "ml_classification_evaluation")
    reg_eval_dir = os.path.join(BASE_DIR, "ml_regression_evaluation")

    try:
        cls_df = load_single_csv(cls_eval_dir)
    except FileNotFoundError:
        print("[WARN] Classification evaluation CSV not found; skip model comparison.")
        cls_df = None

    try:
        reg_df = load_single_csv(reg_eval_dir)
    except FileNotFoundError:
        print("[WARN] Regression evaluation CSV not found; skip model comparison.")
        reg_df = None

    # Classification metrics bar chart
    if cls_df is not None:
        row = cls_df.iloc[0]
        metrics = ["auc", "accuracy", "precision", "recall", "f1"]
        values = [row[m] for m in metrics]

        plt.figure(figsize=(8, 5))
        plt.bar(metrics, values)
        plt.ylim(0.0, 1.05)
        plt.title("RandomForest Classification Metrics")
        plt.ylabel("Score")
        ensure_output_dir(PLOTS_DIR)
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, "ml_rf_metrics.png"), dpi=200)
        plt.close()

    # Regression metrics bar chart
    if reg_df is not None:
        row = reg_df.iloc[0]
        metrics = ["rmse", "mae", "r2"]
        values = [row[m] for m in metrics]

        plt.figure(figsize=(8, 5))
        plt.bar(metrics, values)
        plt.title("GBT Regression Metrics")
        plt.ylabel("Value")
        ensure_output_dir(PLOTS_DIR)
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, "ml_gbt_metrics.png"), dpi=200)
        plt.close()


def main():
    plot_feature_importance()
    plot_confusion_matrix()
    plot_regression_pred_vs_true()
    plot_roc_and_pr_curves()
    plot_prediction_distributions()
    plot_model_comparison()

    print("[INFO] Saved plots to data/plots/.")


if __name__ == "__main__":
    main()
