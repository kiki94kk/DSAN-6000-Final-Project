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

spark = make_spark("EDA_Subreddit")

comments = prepare_dates(cache_and_use(
    spark.read.parquet("s3a://kt863-dsan6000-datasets/project/reddit/parquet/comments/")
))
subms = prepare_dates(cache_and_use(
    spark.read.parquet("s3a://kt863-dsan6000-datasets/project/reddit/parquet/submissions/")
))

c = (comments.groupBy("subreddit")
     .agg(F.count("*").alias("num_comments"),
          F.avg("score").alias("avg_comment_score")))

s = (subms.groupBy("subreddit")
     .agg(F.count("*").alias("num_submissions"),
          F.avg("score").alias("avg_submission_score")))

out = (c.join(s, "subreddit", "outer").fillna(0)
         .withColumn("total_rows", F.col("num_comments") + F.col("num_submissions"))
         .orderBy(F.desc("total_rows")))

csv_dir = "/home/ubuntu/spark-cluster/final_project_code/data/csv"
plot_dir = "/home/ubuntu/spark-cluster/final_project_code/data/plots"
Path(csv_dir).mkdir(parents=True, exist_ok=True)
Path(plot_dir).mkdir(parents=True, exist_ok=True)

pdf = out.toPandas()
pdf["subreddit"] = pdf["subreddit"].astype(str)
csv_path = f"{csv_dir}/eda_subreddit_stats.csv"
pdf.to_csv(csv_path, index=False)

top = pdf.nlargest(20, "total_rows")
plt.figure(figsize=(18, 8), dpi=300)
plt.barh(top["subreddit"][::-1], top["total_rows"][::-1])
plt.xlabel("Total rows")
plt.ylabel("Subreddit")
plt.title("Top 20 subreddits by total rows")
plt.tight_layout()
plt.savefig(f"{plot_dir}/eda_subreddit_stats.png", dpi=300)
plt.close()

comments.unpersist()
subms.unpersist()
spark.stop()