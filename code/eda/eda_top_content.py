from pyspark.sql import functions as F
import sys, os
from pathlib import Path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utils import make_spark, prepare_dates, cache_and_use
os.environ["MPLBACKEND"] = "Agg"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

spark = make_spark("EDA_TopContent")

comments = prepare_dates(cache_and_use(
    spark.read.parquet("s3a://kt863-dsan6000-datasets/project/reddit/parquet/comments/")
))
subms = prepare_dates(cache_and_use(
    spark.read.parquet("s3a://kt863-dsan6000-datasets/project/reddit/parquet/submissions/")
))

TOPN = 50

top_comments = (comments
    .select("subreddit", "author", "score", "date", "body")
    .orderBy(F.desc("score"))
    .limit(TOPN)
)

top_subms = (subms
    .select("subreddit", "author", "score", "num_comments", "date", "title")
    .orderBy(F.desc("score"))
    .limit(TOPN)
)

csv_dir = "/home/ubuntu/spark-cluster/final_project_code/data/csv"
plot_dir = "/home/ubuntu/spark-cluster/final_project_code/data/plots"
Path(csv_dir).mkdir(parents=True, exist_ok=True)
Path(plot_dir).mkdir(parents=True, exist_ok=True)

tc = top_comments.toPandas()
ts = top_subms.toPandas()
tc.to_csv(f"{csv_dir}/eda_top_comments_by_score.csv", index=False)
ts.to_csv(f"{csv_dir}/eda_top_submissions_by_score.csv", index=False)

plt.figure(figsize=(10,4), dpi=300)
plt.bar(range(len(ts)), ts["score"])
plt.title(f"Top {TOPN} Submissions by Score")
plt.xlabel("Rank")
plt.ylabel("Score")
plt.tight_layout()
plt.savefig(f"{plot_dir}/eda_top_submissions_by_score.png", dpi=300)
plt.close()

plt.figure(figsize=(10,4), dpi=300)
plt.bar(range(len(tc)), tc["score"])
plt.title(f"Top {TOPN} Comments by Score")
plt.xlabel("Rank")
plt.ylabel("Score")
plt.tight_layout()
plt.savefig(f"{plot_dir}/eda_top_comments_by_score.png", dpi=300)
plt.close()

comments.unpersist(); subms.unpersist()
spark.stop()