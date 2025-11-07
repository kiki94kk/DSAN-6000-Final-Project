from pyspark.sql import functions as F
from pathlib import Path
import os, sys
os.environ["MPLBACKEND"] = "Agg"
os.environ["PANDAS_NO_NUMEXPR"] = "1"

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utils import make_spark, prepare_dates, cache_and_use

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

spark = make_spark("EDA_Correlations")

comments = cache_and_use(prepare_dates(
    spark.read.parquet("s3a://kt863-dsan6000-datasets/project/reddit/parquet/comments/")))
subms = cache_and_use(prepare_dates(
    spark.read.parquet("s3a://kt863-dsan6000-datasets/project/reddit/parquet/submissions/")))

c = (comments.groupBy("subreddit")
     .agg(F.count("*").alias("num_comments"),
          F.avg("score").alias("avg_comment_score")))
s = (subms.groupBy("subreddit")
     .agg(F.count("*").alias("num_submissions"),
          F.avg("score").alias("avg_submission_score"),
          F.avg("num_comments").alias("avg_num_comments_per_post")))

g = (c.join(s, "subreddit", "inner")
       .withColumn("total_rows", F.col("num_comments")+F.col("num_submissions")))

csv_dir = "/home/ubuntu/spark-cluster/final_project_code/data/csv"
plot_dir = "/home/ubuntu/spark-cluster/final_project_code/data/plots"
Path(csv_dir).mkdir(parents=True, exist_ok=True)
Path(plot_dir).mkdir(parents=True, exist_ok=True)

pdf = g.toPandas()
pdf.to_csv(f"{csv_dir}/eda_subreddit_agg_for_corr.csv", index=False)

cols = ["num_comments","num_submissions","avg_comment_score","avg_submission_score","avg_num_comments_per_post","total_rows"]
corr = pdf[cols].corr(method="pearson")
corr.to_csv(f"{csv_dir}/eda_correlations.csv")

plt.figure(figsize=(6,5), dpi=300)
ax = plt.gca()
im = ax.imshow(corr.values)
ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=70, ha="right", fontsize=8)
ax.set_yticks(range(len(cols))); ax.set_yticklabels(cols, fontsize=8)
plt.title("Correlation heatmap")
for i in range(len(cols)):
    for j in range(len(cols)):
        ax.text(j, i, f"{corr.values[i,j]:.2f}", ha="center", va="center", fontsize=7)
plt.tight_layout()
plt.savefig(f"{plot_dir}/eda_correlations_heatmap.png", dpi=300, bbox_inches="tight")
plt.close()

comments.unpersist(); subms.unpersist(); spark.stop()