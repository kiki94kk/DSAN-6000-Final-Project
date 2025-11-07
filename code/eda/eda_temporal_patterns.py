from pyspark.sql import functions as F
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utils import make_spark, prepare_dates, cache_and_use
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
os.environ["PANDAS_NO_NUMEXPR"] = "1"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

spark = make_spark("EDA_Temporal")

comments = prepare_dates(cache_and_use(
    spark.read.parquet("s3a://kt863-dsan6000-datasets/project/reddit/parquet/comments/")))
subms = prepare_dates(cache_and_use(
    spark.read.parquet("s3a://kt863-dsan6000-datasets/project/reddit/parquet/submissions/")))

hourly = (comments.groupBy("hour").agg(F.count("*").alias("comments"))
          .join(subms.groupBy("hour").agg(F.count("*").alias("submissions")), "hour", "outer")
          .fillna(0)
          .withColumn("total", F.col("comments") + F.col("submissions"))
          .orderBy("hour"))

monthly = (comments.groupBy("year_month").agg(F.count("*").alias("comments"))
           .join(subms.groupBy("year_month").agg(F.count("*").alias("submissions")), "year_month", "outer")
           .fillna(0)
           .withColumn("total", F.col("comments") + F.col("submissions"))
           .orderBy("year_month"))

csv_dir = "/home/ubuntu/spark-cluster/final_project_code/data/csv"
plot_dir = "/home/ubuntu/spark-cluster/final_project_code/data/plots"
Path(csv_dir).mkdir(parents=True, exist_ok=True)
Path(plot_dir).mkdir(parents=True, exist_ok=True)

h_pdf = hourly.toPandas()
m_pdf = monthly.toPandas()

h_pdf = h_pdf.sort_values("hour")
h_pdf.to_csv(f"{csv_dir}/eda_hourly_patterns.csv", index=False)

m_pdf["_dt"] = pd.to_datetime(m_pdf["year_month"].astype(str) + "-01", errors="coerce")
m_pdf = m_pdf.sort_values("_dt")
m_pdf.to_csv(f"{csv_dir}/eda_temporal_patterns.csv", index=False)

plt.figure(figsize=(12,6), dpi=300)
plt.plot(h_pdf["hour"], h_pdf["total"])
plt.title("Hourly activity (comments + submissions)")
plt.xlabel("Hour of day")
plt.ylabel("Total rows")
plt.xticks(range(0,24,2))
plt.tight_layout()
plt.savefig(f"{plot_dir}/eda_hourly_patterns.png", dpi=300, bbox_inches="tight")
plt.close()

plt.figure(figsize=(14,6), dpi=300)
plt.plot(m_pdf["_dt"], m_pdf["total"])
plt.title("Monthly activity (comments + submissions)")
plt.xlabel("Year-Month")
plt.ylabel("Total rows")
plt.xticks(rotation=70, ha="right")
plt.tight_layout()
plt.savefig(f"{plot_dir}/eda_temporal_patterns.png", dpi=300, bbox_inches="tight")
plt.close()

comments.unpersist()
subms.unpersist()
spark.stop()