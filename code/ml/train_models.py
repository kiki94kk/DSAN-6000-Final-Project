#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Train classification and regression models using Spark ML.

Usage (on master node, from project root):
    spark-submit \
      --master spark://<MASTER_PRIVATE_IP>:7077 \
      code/ml/train_models.py ly307
"""

import sys
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.functions import vector_to_array
from pyspark.ml.feature import StringIndexer, VectorAssembler, StandardScaler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.regression import GBTRegressor
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    MulticlassClassificationEvaluator,
    RegressionEvaluator,
)
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder


def build_spark_session() -> SparkSession:
    """Create or get SparkSession."""
    spark = (
        SparkSession.builder
        .appName("DSAN6000-ML-Train-Models")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def save_spark_df(df, path: str) -> None:
    """Save a small Spark DataFrame to single CSV with header."""
    (
        df.coalesce(1)
        .write
        .mode("overwrite")
        .option("header", True)
        .csv(path)
    )


def train_classification(
    spark: SparkSession,
    features_path: str,
    results_base: str
) -> None:
    """Train RandomForest classifier for high engagement prediction."""
    df = spark.read.parquet(features_path)

    # Drop data points with null labels
    df = df.dropna(subset=["label_cls"])

    # Feature columns:
    # ['doc_id', 'subreddit', 'kind', 'author',
    #  'sentiment', 'num_comments', 'controversiality', 'gilded',
    #  'hour_of_day', 'day_of_week', 'month', 'text_length', 'has_url',
    #  'over_18_int', 'num_comments_sub', 'avg_comment_score',
    #  'num_submissions_sub', 'avg_submission_score', 'total_rows_sub',
    #  'topic_0' ... 'topic_k',
    #  'label_cls', 'label_reg']
    # NOTE: we explicitly EXCLUDE `score` here to avoid data leakage.
    exclude_cols = [
        "doc_id",
        "subreddit",
        "kind",
        "author",
        "label_cls",
        "label_reg",
        "score",  # do not use Reddit score as a feature
    ]
    numeric_cols = [
        c for c in df.columns
        if c not in exclude_cols
    ]

    # Fill numeric nulls with 0 to avoid VectorAssembler errors
    df = df.na.fill(0.0, subset=numeric_cols)

    # Categorical features: subreddit, kind
    cat_cols = [c for c in ["subreddit", "kind"] if c in df.columns]

    # StringIndexer for categorical features
    indexers = [
        StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep")
        for c in cat_cols
    ]
    indexed_cols = [f"{c}_idx" for c in cat_cols]

    assembler_inputs = numeric_cols + indexed_cols

    assembler = VectorAssembler(
        inputCols=assembler_inputs,
        outputCol="raw_features",
        handleInvalid="keep"
    )

    scaler = StandardScaler(
        inputCol="raw_features",
        outputCol="features",
        withStd=True,
        withMean=False,
    )

    rf = RandomForestClassifier(
        labelCol="label_cls",
        featuresCol="features",
        seed=42
    )

    pipeline = Pipeline(stages=indexers + [assembler, scaler, rf])

    # Train/validation split
    train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)

    # Hyperparameter grid
    param_grid = (
        ParamGridBuilder()
        .addGrid(rf.numTrees, [50, 100])
        .addGrid(rf.maxDepth, [5, 10])
        .build()
    )

    evaluator = BinaryClassificationEvaluator(
        labelCol="label_cls",
        rawPredictionCol="rawPrediction",
        metricName="areaUnderROC"
    )

    cv = CrossValidator(
        estimator=pipeline,
        estimatorParamMaps=param_grid,
        evaluator=evaluator,
        numFolds=3,
        parallelism=2,
    )

    cv_model = cv.fit(train_df)
    best_model = cv_model.bestModel

    # Evaluate on test set
    predictions = best_model.transform(test_df).cache()

    # AUC
    auc = evaluator.evaluate(predictions)

    # Accuracy & F1
    acc_eval = MulticlassClassificationEvaluator(
        labelCol="label_cls", predictionCol="prediction", metricName="accuracy"
    )
    f1_eval = MulticlassClassificationEvaluator(
        labelCol="label_cls", predictionCol="prediction", metricName="f1"
    )
    accuracy = acc_eval.evaluate(predictions)
    f1 = f1_eval.evaluate(predictions)

    # Precision & Recall (weighted)
    prec_eval = MulticlassClassificationEvaluator(
        labelCol="label_cls", predictionCol="prediction", metricName="weightedPrecision"
    )
    rec_eval = MulticlassClassificationEvaluator(
        labelCol="label_cls", predictionCol="prediction", metricName="weightedRecall"
    )
    precision = prec_eval.evaluate(predictions)
    recall = rec_eval.evaluate(predictions)

    # === Save evaluation metrics to S3 ===
    metrics_df = spark.createDataFrame(
        [
            ("RandomForestClassifier", auc, accuracy, precision, recall, f1)
        ],
        schema="model string, auc double, accuracy double, precision double, recall double, f1 double"
    )
    save_spark_df(metrics_df, f"{results_base}/ml_classification_evaluation")

    # === Confusion Matrix ===
    conf_df = (
        predictions
        .groupBy("label_cls", "prediction")
        .count()
        .orderBy("label_cls", "prediction")
    )
    save_spark_df(conf_df, f"{results_base}/ml_classification_confusion_matrix")

    # === Feature Importance ===
    rf_model = best_model.stages[-1]  # last stage is RandomForestClassifier
    importances = rf_model.featureImportances.toArray().tolist()

    feat_imp_rows = list(zip(assembler_inputs, importances))
    feat_imp_df = spark.createDataFrame(
        feat_imp_rows, schema="feature string, importance double"
    ).orderBy(F.col("importance").desc())

    save_spark_df(feat_imp_df, f"{results_base}/ml_feature_importance_classifier")

    # === Sample predictions (with prob of positive class) ===
    predictions_with_prob = predictions.withColumn(
        "prob_positive",
        vector_to_array("probability")[1]  # index 1 = P(label=1)
    )

    sample_pred = (
        predictions_with_prob
        .select("doc_id", "subreddit", "kind", "label_cls", "prob_positive", "prediction")
        .limit(10000)
    )
    save_spark_df(sample_pred, f"{results_base}/ml_classification_predictions_sample")

    # === Save model pipeline locally on master ===
    best_model.write().overwrite().save("code/ml/models/rf_classification_pipeline")

    print("[INFO] Classification model training completed.")
    print(f"[INFO] AUC={auc:.4f}, Accuracy={accuracy:.4f}, F1={f1:.4f}")


def train_regression(
    spark: SparkSession,
    features_path: str,
    results_base: str
) -> None:
    """Train GBTRegressor for engagement prediction."""
    df = spark.read.parquet(features_path)

    df = df.dropna(subset=["label_reg"])

    # Again, explicitly drop `score` to avoid using it in regression
    exclude_cols = [
        "doc_id",
        "subreddit",
        "kind",
        "author",
        "label_cls",
        "label_reg",
        "score",  # avoid using Reddit score as a regressor
    ]
    numeric_cols = [
        c for c in df.columns
        if c not in exclude_cols
    ]

    df = df.na.fill(0.0, subset=numeric_cols)

    cat_cols = [c for c in ["subreddit", "kind"] if c in df.columns]

    indexers = [
        StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep")
        for c in cat_cols
    ]
    indexed_cols = [f"{c}_idx" for c in cat_cols]

    assembler_inputs = numeric_cols + indexed_cols
    assembler = VectorAssembler(
        inputCols=assembler_inputs,
        outputCol="raw_features",
        handleInvalid="keep"
    )

    scaler = StandardScaler(
        inputCol="raw_features",
        outputCol="features",
        withStd=True,
        withMean=False,
    )

    gbt = GBTRegressor(
        labelCol="label_reg",
        featuresCol="features",
        maxIter=50,
        seed=42
    )

    pipeline = Pipeline(stages=indexers + [assembler, scaler, gbt])

    train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)

    param_grid = (
        ParamGridBuilder()
        .addGrid(gbt.maxDepth, [5, 7])
        .addGrid(gbt.maxIter, [30, 50])
        .build()
    )

    evaluator = RegressionEvaluator(
        labelCol="label_reg",
        predictionCol="prediction",
        metricName="rmse"
    )

    cv = CrossValidator(
        estimator=pipeline,
        estimatorParamMaps=param_grid,
        evaluator=evaluator,
        numFolds=3,
        parallelism=2,
    )

    cv_model = cv.fit(train_df)
    best_model = cv_model.bestModel

    predictions = best_model.transform(test_df).cache()

    # RMSE, MAE, R2
    rmse = evaluator.evaluate(predictions)
    mae_eval = RegressionEvaluator(
        labelCol="label_reg", predictionCol="prediction", metricName="mae"
    )
    r2_eval = RegressionEvaluator(
        labelCol="label_reg", predictionCol="prediction", metricName="r2"
    )
    mae = mae_eval.evaluate(predictions)
    r2 = r2_eval.evaluate(predictions)

    metrics_df = spark.createDataFrame(
        [
            ("GBTRegressor", rmse, mae, r2)
        ],
        schema="model string, rmse double, mae double, r2 double"
    )
    save_spark_df(metrics_df, f"{results_base}/ml_regression_evaluation")

    # Feature importance placeholder (GBT in Spark doesn't expose nicely)
    feat_imp_rows = [(col, 0.0) for col in assembler_inputs]
    feat_imp_df = spark.createDataFrame(
        feat_imp_rows, schema="feature string, importance double"
    )
    save_spark_df(feat_imp_df, f"{results_base}/ml_feature_importance_regressor")

    # Predicted Samples
    sample_pred = (
        predictions
        .select("doc_id", "subreddit", "kind", "label_reg", "prediction")
        .limit(10000)
    )
    save_spark_df(sample_pred, f"{results_base}/ml_regression_predictions_sample")

    # Save Model
    best_model.write().overwrite().save("code/ml/models/gbt_regression_pipeline")

    print("[INFO] Regression model training completed.")
    print(f"[INFO] RMSE={rmse:.4f}, MAE={mae:.4f}, R2={r2:.4f}")


def main(net_id: str) -> None:
    spark = build_spark_session()

    bucket = f"{net_id}-dsan6000-datasets-new"
    features_path = f"s3a://{bucket}/ml/features/"
    results_base = f"s3a://{bucket}/ml/results"

    print(f"[INFO] Reading ML features from: {features_path}")
    print(f"[INFO] Writing ML results to: {results_base}")

    train_classification(spark, features_path, results_base)
    train_regression(spark, features_path, results_base)

    spark.stop()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: train_models.py <NET_ID>")
        sys.exit(1)
    main(sys.argv[1])
