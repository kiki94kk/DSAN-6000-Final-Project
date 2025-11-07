from pyspark.sql import functions as F
from pyspark.sql import types as T
from pathlib import Path
import os, sys
os.environ["MPLBACKEND"] = "Agg"
os.environ["PANDAS_NO_NUMEXPR"] = "1"

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utils import make_spark, prepare_dates, cache_and_use

import matplotlib.pyplot as plt
import pandas as pd

spark = make_spark("EDA_ScoreDist")

comments = cache_and_use(
    spark.read.parquet("s3a://kt863-dsan6000-datasets/project/reddit/parquet/comments/"))
subms = cache_and_use(
    spark.read.parquet("s3a://kt863-dsan6000-datasets/project/reddit/parquet/submissions/"))

binw = 1
def hist(df, col):
    return (df
            .withColumn("score_clip", F.when(F.col(col)<-10, -10)
                        .when(F.col(col)>50, 50).otherwise(F.col(col)))
            .withColumn("bin", F.floor(F.col("score_clip")/binw)*binw)
            .groupBy("bin").agg(F.count("*").alias("count"))
            .orderBy("bin"))

hc = hist(comments, "score").withColumn("dataset", F.lit("comments"))
hs = hist(subms, "score").withColumn("dataset", F.lit("submissions"))
dist = hc.unionByName(hs)

csv_dir = "/home/ubuntu/spark-cluster/final_project_code/data/csv"
plot_dir = "/home/ubuntu/spark-cluster/final_project_code/data/plots"
Path(csv_dir).mkdir(parents=True, exist_ok=True)
Path(plot_dir).mkdir(parents=True, exist_ok=True)

pdf = dist.toPandas()
pdf.to_csv(f"{csv_dir}/eda_score_distribution.csv", index=False)

pivot = pdf.pivot_table(index="bin", columns="dataset", values="count", fill_value=0).reset_index()
plt.figure(figsize=(10,5), dpi=300)
ax = plt.gca()
ax.bar(pivot["bin"]-0.2, pivot["comments"], width=0.4, label="comments")
ax.bar(pivot["bin"]+0.2, pivot["submissions"], width=0.4, label="submissions")
ax.set_title("Score distribution (clipped to [-10, 50])")
ax.set_xlabel("score bin")
ax.set_ylabel("count")
ax.legend()
plt.tight_layout()
plt.savefig(f"{plot_dir}/eda_score_distribution.png", dpi=300, bbox_inches="tight")
plt.close()

comments.unpersist(); subms.unpersist(); spark.stop()