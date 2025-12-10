import os
import sys

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def main(net_id: str):
    # Create SparkSession; master 会由 spark-submit 传入
    spark = (
        SparkSession.builder
        .appName("RedditDatasetSummary")
        .getOrCreate()
    )

    # Paths to your filtered parquet data in S3
    base_parquet = f"s3a://{net_id}-dsan6000-datasets/project/reddit/parquet"
    comments_path = f"{base_parquet}/comments/"
    submissions_path = f"{base_parquet}/submissions/"

    print(f"Reading comments from:   {comments_path}")
    print(f"Reading submissions from:{submissions_path}")

    comments = spark.read.parquet(comments_path)
    submissions = spark.read.parquet(submissions_path)

    # Make sure created_utc exists
    if "created_utc" not in comments.columns or "created_utc" not in submissions.columns:
        raise RuntimeError("created_utc column not found in one of the datasets.")

    # Convert created_utc (Unix seconds) to timestamp for date operations
    comments_ts = comments.withColumn(
        "ts", F.to_timestamp(F.from_unixtime(F.col("created_utc")))
    )
    submissions_ts = submissions.withColumn(
        "ts", F.to_timestamp(F.from_unixtime(F.col("created_utc")))
    )

    # ------------------------------------------------------------------
    # 1) dataset_summary.csv
    # ------------------------------------------------------------------
    def summarize_df(df_ts, data_type: str):
        # Aggregations using Spark
        agg = df_ts.agg(
            F.count("*").alias("total_rows"),
            F.date_format(F.min("ts"), "yyyy-MM-dd").alias("date_range_start"),
            F.date_format(F.max("ts"), "yyyy-MM-dd").alias("date_range_end"),
        ).withColumn("data_type", F.lit(data_type))
        return agg.select(
            "data_type", "total_rows", "date_range_start", "date_range_end"
        )

    summary_comments = summarize_df(comments_ts, "comments")
    summary_submissions = summarize_df(submissions_ts, "submissions")

    summary_df = summary_comments.unionByName(summary_submissions)

    # Collect to driver as pandas to add size_gb and write small CSV
    summary_pdf = summary_df.toPandas()

    # You can fill size_gb using the aws s3 ls results you already have
    # (15.2 GiB for comments, 0.87 GiB for submissions)
    size_map = {
        "comments": 15.2,
        "submissions": 0.87,
    }
    summary_pdf["size_gb"] = summary_pdf["data_type"].map(size_map)

    # Reorder columns as required
    summary_pdf = summary_pdf[
        ["data_type", "total_rows", "size_gb", "date_range_start", "date_range_end"]
    ]

    # ------------------------------------------------------------------
    # 2) subreddit_statistics.csv
    #    Columns: subreddit, num_comments, num_submissions,
    #             total_rows, avg_score, date_range
    # ------------------------------------------------------------------

    # Some datasets may miss 'score' for certain rows, but we assume the column exists.
    if "score" not in comments.columns or "score" not in submissions.columns:
        raise RuntimeError("score column not found in one of the datasets.")

    comments_sub = comments_ts.select("subreddit", "score", "ts")
    submissions_sub = submissions_ts.select("subreddit", "score", "ts")

    comments_grouped = comments_sub.groupBy("subreddit").agg(
        F.count("*").alias("num_comments"),
        F.avg("score").alias("avg_score_comments"),
        F.min("ts").alias("min_ts_comments"),
        F.max("ts").alias("max_ts_comments"),
    )

    submissions_grouped = submissions_sub.groupBy("subreddit").agg(
        F.count("*").alias("num_submissions"),
        F.avg("score").alias("avg_score_submissions"),
        F.min("ts").alias("min_ts_submissions"),
        F.max("ts").alias("max_ts_submissions"),
    )

    sub_stats = comments_grouped.join(
        submissions_grouped, on="subreddit", how="outer"
    )

    # Fill missing counts with 0
    sub_stats = sub_stats.fillna(
        {"num_comments": 0, "num_submissions": 0}
    )

    # Total rows
    sub_stats = sub_stats.withColumn(
        "total_rows", F.col("num_comments") + F.col("num_submissions")
    )

    # Weighted average score across comments + submissions
    sub_stats = sub_stats.withColumn(
        "avg_score",
        (
            F.coalesce(F.col("avg_score_comments"), F.lit(0.0)) * F.col("num_comments")
            + F.coalesce(F.col("avg_score_submissions"), F.lit(0.0)) * F.col("num_submissions")
        )
        / F.when(F.col("total_rows") > 0, F.col("total_rows")).otherwise(F.lit(None))
    )

    # Date range per subreddit
    # Handle missing min/max timestamps
    sub_stats = sub_stats.withColumn(
        "min_ts_all",
        F.when(
            F.col("min_ts_comments").isNull(),
            F.col("min_ts_submissions")
        ).when(
            F.col("min_ts_submissions").isNull(),
            F.col("min_ts_comments")
        ).otherwise(
            F.least(F.col("min_ts_comments"), F.col("min_ts_submissions"))
        )
    ).withColumn(
        "max_ts_all",
        F.when(
            F.col("max_ts_comments").isNull(),
            F.col("max_ts_submissions")
        ).when(
            F.col("max_ts_submissions").isNull(),
            F.col("max_ts_comments")
        ).otherwise(
            F.greatest(F.col("max_ts_comments"), F.col("max_ts_submissions"))
        )
    )

    sub_stats = sub_stats.withColumn(
        "date_range",
        F.concat(
            F.date_format(F.col("min_ts_all"), "yyyy-MM-dd"),
            F.lit(" to "),
            F.date_format(F.col("max_ts_all"), "yyyy-MM-dd"),
        )
    )

    subreddit_stats_df = sub_stats.select(
        "subreddit",
        "num_comments",
        "num_submissions",
        "total_rows",
        "avg_score",
        "date_range",
    )

    subreddit_stats_pdf = subreddit_stats_df.toPandas()

    # ------------------------------------------------------------------
    # 3) temporal_distribution.csv
    #    Columns: year_month, num_comments, num_submissions, total_rows
    # ------------------------------------------------------------------

    comments_month = comments_ts.withColumn(
        "year_month", F.date_format(F.col("ts"), "yyyy-MM")
    ).groupBy("year_month").agg(
        F.count("*").alias("num_comments")
    )

    submissions_month = submissions_ts.withColumn(
        "year_month", F.date_format(F.col("ts"), "yyyy-MM")
    ).groupBy("year_month").agg(
        F.count("*").alias("num_submissions")
    )

    temporal = comments_month.join(
        submissions_month, on="year_month", how="outer"
    ).fillna(
        {"num_comments": 0, "num_submissions": 0}
    )

    temporal = temporal.withColumn(
        "total_rows", F.col("num_comments") + F.col("num_submissions")
    ).orderBy("year_month")

    temporal_pdf = temporal.toPandas()

    # ------------------------------------------------------------------
    # Write all three CSVs to data/csv/
    # ------------------------------------------------------------------
    out_dir = "data/csv"
    os.makedirs(out_dir, exist_ok=True)

    summary_path = os.path.join(out_dir, "dataset_summary.csv")
    subreddit_path = os.path.join(out_dir, "subreddit_statistics.csv")
    temporal_path = os.path.join(out_dir, "temporal_distribution.csv")

    summary_pdf.to_csv(summary_path, index=False)
    subreddit_stats_pdf.to_csv(subreddit_path, index=False)
    temporal_pdf.to_csv(temporal_path, index=False)

    print(f"Wrote {summary_path}")
    print(f"Wrote {subreddit_path}")
    print(f"Wrote {temporal_path}")

    spark.stop()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: summarize_reddit_dataset.py <net_id>")
        sys.exit(1)
    net_id = sys.argv[1]
    main(net_id)