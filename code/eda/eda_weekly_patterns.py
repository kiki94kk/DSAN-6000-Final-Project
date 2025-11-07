from pyspark.sql import functions as F
import sys, os
from pathlib import Path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utils import make_spark, prepare_dates, cache_and_use
os.environ["MPLBACKEND"] = "Agg"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

spark = make_spark("EDA_WeeklyPatterns")

comments = prepare_dates(cache_and_use(
    spark.read.parquet("s3a://kt863-dsan6000-datasets/project/reddit/parquet/comments/")
))
subms = prepare_dates(cache_and_use(
    spark.read.parquet("s3a://kt863-dsan6000-datasets/project/reddit/parquet/submissions/")
))

comments_week = comments.withColumn("year_week", F.date_format("date", "YYYY-ww")) \
    .groupBy("year_week").agg(F.count("*").alias("comments"))
subms_week = subms.withColumn("year_week", F.date_format("date", "YYYY-ww")) \
    .groupBy("year_week").agg(F.count("*").alias("submissions"))

weekly = (comments_week.join(subms_week, "year_week", "outer")
          .fillna(0)
          .withColumn("total", F.col("comments") + F.col("submissions"))
          .orderBy("year_week"))

csv_dir = "/home/ubuntu/spark-cluster/final_project_code/data/csv"
plot_dir = "/home/ubuntu/spark-cluster/final_project_code/data/plots"
Path(csv_dir).mkdir(parents=True, exist_ok=True)
Path(plot_dir).mkdir(parents=True, exist_ok=True)

pdf = weekly.toPandas()
pdf["_dt"] = pd.to_datetime(pdf["year_week"] + "-1", format="%Y-%W-%w", errors="coerce")
pdf = pdf.sort_values("_dt")
pdf[["year_week", "comments", "submissions", "total"]].to_csv(
    f"{csv_dir}/eda_weekly_patterns.csv", index=False
)

plt.figure(figsize=(12,5), dpi=300)
plt.plot(pdf["_dt"], pdf["total"])
plt.title("Weekly Activity (Comments + Submissions)")
plt.xlabel("Week")
plt.ylabel("Total Rows")
plt.tight_layout()
plt.savefig(f"{plot_dir}/eda_weekly_patterns.png", dpi=300)
plt.close()

comments.unpersist(); subms.unpersist()
spark.stop()