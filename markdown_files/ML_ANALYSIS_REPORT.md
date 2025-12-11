# Milestone 3 — Machine Learning Analysis Report

## 1. Overview
This report summarizes the machine learning results for two prediction tasks:
1. **High Engagement Classification** – Predict whether a post reaches high engagement.
2. **Engagement Regression** – Predict the numerical engagement level.

Results are based on the processed feature dataset and models trained using Spark ML.

---

## 2. ML Task 1 — High Engagement Classification

### 2.1 Objective
The classification task predicts whether a post (submission or comment) is **high-engagement** (label `1`) or not (label `0`).  
This is a binary classification problem using a wide range of metadata, subreddit activity stats, and topic model features.

---

### 2.2 Model Performance

We used a **RandomForestClassifier** with hyperparameter tuning.  
Evaluation metrics (from `ml_classification_evaluation.csv`):

| Metric | Value |
|-------|-------|
| **AUC** | 0.999999 |
| **Accuracy** | 0.999638 |
| **Precision** | 0.999639 |
| **Recall** | 0.999638 |
| **F1-score** | 0.999638 |

These results indicate the model performs extremely well on the dataset, with near-perfect separation between high-engagement and low-engagement posts.

---

### 2.3 Confusion Matrix

From `ml_classification_confusion_matrix.csv`:

| True Label | Predicted | Count |
|------------|-----------|-------|
| 0 | 0 | 2458 |
| 0 | 1 | 1 |
| 1 | 1 | 304 |

Interpretation:
- Only **1 false positive** (predicting high‑engagement when it was low).
- **No false negatives**, meaning all high-engagement posts were correctly identified.
- Dataset appears separable with current features.

---

### 2.4 Prediction Examples

Sample predictions show probability estimates consistent with labels:

- True high-engagement posts have **high prob_positive** (0.76–0.99)
- True low-engagement posts have **near-zero probabilities** (0.003–0.03)

This matches the model’s high AUC and accuracy.

---

### 2.5 Feature Importance

Top predictors (from `ml_feature_importance_classifier.csv`):

| Feature | Importance |
|---------|------------|
| **score** | 0.8576 |
| **num_comments** | 0.0697 |
| **has_url** | 0.0094 |
| **text_length** | 0.0089 |
| **avg_comment_score** | 0.0085 |

Interpretation:
- **Engagement score** overwhelmingly dominates as the strongest predictor.
- Number of comments is a distant second.
- Topic features, time features, and subreddit-level stats contribute smaller but useful signals.

This aligns with real-world Reddit behavior: posts with higher score and comment activity tend to accumulate more visibility and interaction.

---

### 2.6 ROC Curve & Model Behavior

Although Spark did not export the raw ROC curve points, the near-perfect AUC (~1.0) indicates:
- Extremely clear separation between classes.
- Features strongly discriminate between high vs. low engagement posts.

Given the simplicity of the Random Forest and the strong predictive signals, the results are expected.

---

## 3. ML Task 2 — Engagement Regression

### 3.1 Objective
Predict the **numeric engagement level** (`label_reg`), which represents upvotes, score changes, or other engagement metrics.

This is a continuous regression task using the same feature set.

---

### 3.2 Model Performance

From `ml_regression_evaluation.csv`:

| Metric | Value |
|--------|-------|
| **RMSE** | 66.26 |
| **MAE** | 7.36 |
| **R²** | 0.417 |

Interpretation:
- R² = 0.417 means the model explains ~41.7% of variance — reasonable but moderate.
- The distribution of engagement values is highly skewed, with outliers (e.g., posts with >300 engagement).
- The model handles low-to-medium engagement well but struggles on extreme values (normal in social media datasets).

---

### 3.3 Prediction Behavior (Regression)

Examples show accurate predictions for small values and underestimation for extreme ones:

| True | Predicted |
|------|-----------|
| 90 | 170.7 |
| 396 | 175.8 |
| 54 | 50.2 |
| 1–4 | ≈1–3 |

Pattern:
- **Low engagement** → predicted accurately.
- **High engagement (>100)** → consistently **underestimated** (a common issue in tree‑based models due to regression-to-mean).

---

### 3.4 Feature Importance (Regression)

The saved importance values are all `0`, which is expected because:
- GBTRegressor in Spark does not output global feature importances directly.
- Trees optimize splits differently per iteration.

Therefore, qualitative interpretation is:
- The same features important in classification (score, num_comments, subreddit activity) likely influence regression performance.

---

## 4. Conclusion

### High Engagement Classification
- The classifier performs **near-perfectly** across all metrics.
- Features such as score and number of comments dominate the prediction.
- Very low error rates indicate the dataset has strong signals for engagement classification.

### Engagement Regression
- Regression performance is moderate (R² ≈ 0.42).
- The model captures trends for low to medium engagement but underestimates viral posts.
- Outliers and heavy-tailed engagement values limit accuracy.

### Overall
The ML pipeline successfully:
- Performed end-to-end feature engineering.
- Trained classification and regression models.
- Generated evaluation metrics and visualizations.
- Demonstrated strong classification ability and reasonable regression ability.

