#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Feature engineering script for DSAN6000 Reddit project.

Usage (on master node, from project root):
    spark-submit \
      --master spark://<MASTER_PRIVATE_IP>:7077 \
      code/ml/feature_engineering.py ly307
"""

import sys
from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def build_spark_session() -> SparkSession:
    """Create or get a SparkSession."""
    spark = (
        SparkSession.builder
        .appName("DSAN6000-ML-Feature-Engineering")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def main(net_id: str) -> None:
    spark = build_spark_session()

    # ------------------------------------------------------------------
    # 1. Define data paths
    # ------------------------------------------------------------------
    # S3 bucket with Reddit parquet
    bucket = f"{net_id}-dsan6000-datasets-new"
    base_s3 = f"s3a://{bucket}/project/reddit/parquet"

    comments_path = f"{base_s3}/comments/"
    submissions_path = f"{base_s3}/submissions/"

    # S3 bucket for CSV artifacts (EDA / NLP outputs)
    bucket_csv = f"{net_id}-dsan6000-datasets-new"

    # Do NOT add *.csv here, let Spark read all files under the prefix
    docs_path = f"s3a://{bucket_csv}/ml/milestone2-nlp/docs/"
    subreddit_stats_path = f"s3a://{bucket_csv}/ml/milestone1-eda/eda_subreddit_stats.csv"
    topic_subreddit_path = f"s3a://{bucket_csv}/ml/milestone2-nlp/topic_subreddit/nlp_topic_subreddit.csv"

    # Write ML features to S3 instead of local disk
    bucket = f"{net_id}-dsan6000-datasets-new"
    output_parquet_path = f"s3a://{bucket}/ml/features/"

    (
        features_df
        .write
        .mode("overwrite")
        .parquet(output_parquet_path)
    )

    print(f"[INFO] Saved ML feature dataset to: {output_parquet_path}")
    print(f"[INFO] Number of rows: {features_df.count()}")


    # ------------------------------------------------------------------
    # 2. Load docs-level sentiment & engagement
    #    Columns: doc_id, subreddit, kind, sentiment, engagement
    # ------------------------------------------------------------------
    docs_df = (
        spark.read.csv(docs_path, header=True, inferSchema=True)
        .dropna(subset=["doc_id", "subreddit", "sentiment", "engagement"])
    )

    docs_df = (
        docs_df
        .withColumn("sentiment", F.col("sentiment").cast("double"))
        .withColumn("engagement", F.col("engagement").cast("double"))
    )

    # ------------------------------------------------------------------
    # 3. Load Reddit comments & submissions from S3
    # ------------------------------------------------------------------
    comments_df = spark.read.parquet(comments_path)
    submissions_df = spark.read.parquet(submissions_path)

    # comments schema (given):
    # id, subreddit, author, body, score, created_utc, parent_id,
    # link_id, controversiality, gilded, date
    comments_core = (
        comments_df
        .select(
            F.col("id").alias("id"),
            F.col("subreddit").alias("subreddit"),
            F.col("author").alias("author"),
            F.col("body").alias("text_body"),
            F.col("score").alias("score"),
            F.col("created_utc").alias("created_utc"),
            F.col("controversiality").alias("controversiality"),
            F.col("gilded").alias("gilded"),
        )
        # Add submission-only columns as null to align schema
        .withColumn("num_comments", F.lit(None).cast("double"))
        .withColumn("url", F.lit(None).cast("string"))
        .withColumn("over_18", F.lit(None).cast("boolean"))
        .withColumn("kind", F.lit("comment"))
    )

    # submissions schema (given):
    # id, subreddit, author, title, selftext, score, created_utc,
    # num_comments, url, over_18, date
    text_expr = F.concat_ws(
        " ",
        F.coalesce(F.col("title"), F.lit("")),
        F.coalesce(F.col("selftext"), F.lit(""))
    )

    submissions_core = (
        submissions_df
        .select(
            F.col("id").alias("id"),
            F.col("subreddit").alias("subreddit"),
            F.col("author").alias("author"),
            text_expr.alias("text_body"),
            F.col("score").alias("score"),
            F.col("created_utc").alias("created_utc"),
            F.col("num_comments").alias("num_comments"),
            F.col("url").alias("url"),
            F.col("over_18").alias("over_18"),
        )
        # Add comment-only columns as null to align schema
        .withColumn("controversiality", F.lit(None).cast("double"))
        .withColumn("gilded", F.lit(None).cast("double"))
        .withColumn("kind", F.lit("submission"))
    )

    # Align column order and union
    common_cols = [
        "id",
        "subreddit",
        "author",
        "text_body",
        "score",
        "created_utc",
        "controversiality",
        "gilded",
        "num_comments",
        "url",
        "over_18",
        "kind",
    ]

    reddit_core = (
        comments_core.select(common_cols)
        .unionByName(submissions_core.select(common_cols), allowMissingColumns=True)
    )

    # ------------------------------------------------------------------
    # 4. Join docs (sentiment, engagement) with reddit_core by doc_id = id
    # ------------------------------------------------------------------
    docs_with_reddit = (
        docs_df
        .join(reddit_core, docs_df.doc_id == reddit_core.id, how="left")
        # Drop the id column from reddit_core
        .drop(reddit_core.id)
        # Drop duplicate subreddit column from reddit_core to avoid ambiguity
        .drop(reddit_core.subreddit)
        # Drop duplicate kind column from reddit_core to avoid ambiguity
        .drop(reddit_core.kind)
    )

    # ------------------------------------------------------------------
    # 5. Time-based features (hour, day-of-week, month) from created_utc
    # ------------------------------------------------------------------
    # created_utc is int64 (Unix timestamp in seconds)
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
    # 6. Text-length and url/over_18 features
    # ------------------------------------------------------------------
    docs_with_reddit = docs_with_reddit.withColumn(
        "text_length",
        F.length(F.coalesce(F.col("text_body"), F.lit("")))
    )

    docs_with_reddit = docs_with_reddit.withColumn(
        "has_url",
        (F.col("url").isNotNull() & (F.col("url") != "")).cast("int")
    )

    # over_18 is boolean in submissions; convert to int, keep null for comments
    docs_with_reddit = docs_with_reddit.withColumn(
        "over_18_int",
        F.when(F.col("over_18").isNull(), None)
         .otherwise(F.col("over_18").cast("int"))
    )

    # Ensure numeric types
    docs_with_reddit = (
        docs_with_reddit
        .withColumn("score", F.col("score").cast("double"))
        .withColumn("num_comments", F.col("num_comments").cast("double"))
        .withColumn("controversiality", F.col("controversiality").cast("double"))
        .withColumn("gilded", F.col("gilded").cast("double"))
    )

    # ------------------------------------------------------------------
    # 7. Join subreddit-level statistics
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
    # 8. Join subreddit-level topic distribution and rename columns
    # ------------------------------------------------------------------
    topic_df = spark.read.csv(topic_subreddit_path, header=True, inferSchema=True)

    # Rename columns like "avg(t0)" -> "topic_0"
    for i in range(0, 20):  # up to t19 just in case
        old_name = f"avg(t{i})"
        new_name = f"topic_{i}"
        if old_name in topic_df.columns:
            topic_df = topic_df.withColumnRenamed(old_name, new_name)

    topic_cols = [c for c in topic_df.columns if c.startswith("topic_")]

    docs_full = docs_with_stats.join(
        topic_df.select(["subreddit"] + topic_cols),
        on="subreddit",
        how="left"
    )

    # ------------------------------------------------------------------
    # 9. Create labels: classification & regression
    # ------------------------------------------------------------------
    docs_full = docs_full.dropna(subset=["engagement"])

    # 90th percentile for high engagement
    quantile = docs_full.approxQuantile("engagement", [0.9], 0.01)[0]

    docs_full = (
        docs_full
        .withColumn("label_reg", F.col("engagement").cast("double"))
        .withColumn(
            "label_cls",
            (F.col("engagement") >= F.lit(quantile)).cast("int")
        )
    )

    # ------------------------------------------------------------------
    # 10. Select final columns for ML
    # ------------------------------------------------------------------
    feature_cols = [
        "sentiment",
        "score",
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

    id_cat_cols = ["doc_id", "subreddit", "kind", "author"]

    final_cols = (
        [c for c in id_cat_cols if c in docs_full.columns] +
        [c for c in feature_cols if c in docs_full.columns] +
        ["label_cls", "label_reg"]
    )

    ml_df = docs_full.select(*final_cols)

    # ------------------------------------------------------------------
    # 11. Save to Parquet
    # ------------------------------------------------------------------
    (
        ml_df
        .write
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
