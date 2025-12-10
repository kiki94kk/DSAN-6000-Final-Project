#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Feature engineering script for DSAN6000 Reddit project.

Usage:
    spark-submit \
      --master spark://<MASTER_PRIVATE_IP>:7077 \
      code/ml/feature_engineering.py ly307
"""

import sys
from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def build_spark_session() -> SparkSession:
    spark = (
        SparkSession.builder
        .appName("DSAN6000-ML-Feature-Engineering")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def main(net_id: str):
    spark = build_spark_session()

    # ------------------------------------------------------------------
    # 1. Define data paths
    # ------------------------------------------------------------------
    bucket = f"{net_id}-dsan6000-datasets-new"
    base_s3 = f"s3a://{bucket}/project/reddit/parquet"

    comments_path = f"{base_s3}/comments/"
    submissions_path = f"{base_s3}/submissions/"

    docs_path = f"s3a://{bucket}/ml/milestone2-nlp/docs/"
    subreddit_stats_path = f"s3a://{bucket}/ml/milestone1-eda/eda_subreddit_stats.csv"
    topic_subreddit_path = f"s3a://{bucket}/ml/milestone2-nlp/topic_subreddit/nlp_topic_subreddit.csv"

    output_parquet_path = f"s3a://{bucket}/ml/features/"

    # ------------------------------------------------------------------
    # 2. Load docs-level sentiment & engagement
    # ------------------------------------------------------------------
    docs_df = (
        spark.read.csv(docs_path, header=True, inferSchema=True)
        .dropna(subset=["doc_id", "subreddit", "sentiment", "engagement"])
        .withColumn("sentiment", F.col("sentiment").cast("double"))
        .withColumn("engagement", F.col("engagement").cast("double"))
    )

    # ------------------------------------------------------------------
    # 3. Load Reddit comments & submissions
    # ------------------------------------------------------------------
    comments_df = spark.read.parquet(comments_path)
    submissions_df = spark.read.parquet(submissions_path)

    # comments
    comments_core = (
        comments_df.select(
            F.col("id"),
            F.col("subreddit"),
            F.col("author"),
            F.col("body").alias("text_body"),
            F.col("score"),
            F.col("created_utc"),
            F.col("controversiality"),
            F.col("gilded"),
        )
        .withColumn("num_comments", F.lit(None).cast("double"))
        .withColumn("url", F.lit(None).cast("string"))
        .withColumn("over_18", F.lit(None).cast("boolean"))
        .withColumn("kind", F.lit("comment"))
    )

    # submissions
    text_expr = F.concat_ws(
        " ",
        F.coalesce(F.col("title"), F.lit("")),
        F.coalesce(F.col("selftext"), F.lit(""))
    )

    submissions_core = (
        submissions_df.select(
            F.col("id"),
            F.col("subreddit"),
            F.col("author"),
            text_expr.alias("text_body"),
            F.col("score"),
            F.col("created_utc"),
            F.col("num_comments"),
            F.col("url"),
            F.col("over_18"),
        )
        .withColumn("controversiality", F.lit(None).cast("double"))
        .withColumn("gilded", F.lit(None).cast("double"))
        .withColumn("kind", F.lit("submission"))
    )

    # align schema
    common_cols = [
        "id", "subreddit", "author", "text_body", "score", "created_utc",
        "controversiality", "gilded", "num_comments", "url", "over_18", "kind"
    ]

    reddit_core = (
        comments_core.select(common_cols)
        .unionByName(submissions_core.select(common_cols), allowMissingColumns=True)
    )

    # ------------------------------------------------------------------
    # 4. Join docs with reddit
    # ------------------------------------------------------------------
    docs_with_reddit = (
        docs_df.join(reddit_core, docs_df.doc_id == reddit_core.id, "left")
        .drop(reddit_core.id)
        .drop(reddit_core.subreddit)
        .drop(reddit_core.kind)
    )

    # ------------------------------------------------------------------
    # 5. Time features
    # ------------------------------------------------------------------
    docs_with_reddit = docs_with_reddit.withColumn(
        "created_ts",
        F.to_timestamp(F.from_unixtime(F.col("created_utc").cast("long")))
    )

    docs_with_reddit = (
        docs_with_reddit
        .withColumn("hour_of_day", F.hour("created_ts"))
        .withColumn("day_of_week", F.dayofweek("created_ts"))
        .withColumn("month", F.month("created_ts"))
    )

    # ------------------------------------------------------------------
    # 6. Text length and URL features
    # ------------------------------------------------------------------
    docs_with_reddit = docs_with_reddit.withColumn(
        "text_length",
        F.length(F.coalesce(F.col("text_body"), F.lit("")))
    )

    docs_with_reddit = docs_with_reddit.withColumn(
        "has_url",
        (F.col("url").isNotNull() & (F.col("url") != "")).cast("int")
    )

    docs_with_reddit = docs_with_reddit.withColumn(
        "over_18_int",
        F.when(F.col("over_18").isNull(), None).otherwise(F.col("over_18").cast("int"))
    )

    # numeric casts
    docs_with_reddit = (
        docs_with_reddit
        .withColumn("score", F.col("score").cast("double"))
        .withColumn("num_comments", F.col("num_comments").cast("double"))
        .withColumn("controversiality", F.col("controversiality").cast("double"))
        .withColumn("gilded", F.col("gilded").cast("double"))
    )

    # ------------------------------------------------------------------
    # 7. Load subreddit stats
    # ------------------------------------------------------------------
    subreddit_stats = spark.read.csv(subreddit_stats_path, header=True, inferSchema=True)

    subreddit_stats = (
        subreddit_stats
        .withColumn("num_comments_sub", F.col("num_comments").cast("double"))
        .withColumn("avg_comment_score", F.col("avg_comment_score").cast("double"))
        .withColumn("num_submissions_sub", F.col("num_submissions").cast("double"))
        .withColumn("avg_submission_score", F.col("avg_submission_score").cast("double"))
        .withColumn("total_rows_sub", F.col("total_rows").cast("double"))
        .select(
            "subreddit",
            "num_comments_sub",
            "avg_comment_score",
            "num_submissions_sub",
            "avg_submission_score",
            "total_rows_sub",
        )
    )

    docs_with_stats = docs_with_reddit.join(
        subreddit_stats,
        on="subreddit",
        how="left"
    )

    # ------------------------------------------------------------------
    # 8. Load topic distributions
    # ------------------------------------------------------------------
    topic_df = spark.read.csv(topic_subreddit_path, header=True, inferSchema=True)

    # rename avg(tX) → topic_X
    for i in range(20):
        old = f"avg(t{i})"
        new = f"topic_{i}"
        if old in topic_df.columns:
            topic_df = topic_df.withColumnRenamed(old, new)

    topic_cols = [c for c in topic_df.columns if c.startswith("topic_")]

    docs_full = docs_with_stats.join(
        topic_df.select(["subreddit"] + topic_cols),
        on="subreddit",
        how="left"
    )

    # ------------------------------------------------------------------
    # 9. Labels
    # ------------------------------------------------------------------
    docs_full = docs_full.dropna(subset=["engagement"])

    q90 = docs_full.approxQuantile("engagement", [0.9], 0.01)[0]

    docs_full = (
        docs_full
        .withColumn("label_reg", F.col("engagement").cast("double"))
        .withColumn("label_cls", (F.col("engagement") >= F.lit(q90)).cast("int"))
    )

    # ------------------------------------------------------------------
    # 10. Select final ML columns
    # ------------------------------------------------------------------
    # NOTE: we intentionally DROP `score` from ML features to avoid
    # data leakage, because Reddit score is already a direct signal
    # of engagement.
    feature_cols = [
        "sentiment",
        # "score",  # removed to avoid data leakage
        "num_comments",
        "controversiality",
        "gilded",
        "hour_of_day",
        "day_of_week",
        "month",
        "text_length",
        "has_url",
        "over_18_int",
        "num_comments_sub",
        "avg_comment_score",
        "num_submissions_sub",
        "avg_submission_score",
        "total_rows_sub",
    ] + topic_cols

    id_cols = ["doc_id", "subreddit", "kind", "author"]

    final_cols = id_cols + feature_cols + ["label_cls", "label_reg"]

    ml_df = docs_full.select(*final_cols)

    # ------------------------------------------------------------------
    # 11. Save ML dataset to S3
    # ------------------------------------------------------------------
    (
        ml_df.write
        .mode("overwrite")
        .parquet(output_parquet_path)
    )

    print(f"[INFO] Saved ML feature dataset to: {output_parquet_path}")
    print(f"[INFO] Number of rows: {ml_df.count()}")

    spark.stop()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: feature_engineering.py <NET_ID>")
        sys.exit(1)
    main(sys.argv[1])
