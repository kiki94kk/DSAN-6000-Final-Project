from pyspark.sql import functions as F
from pathlib import Path
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utils import make_spark, prepare_dates, cache_and_use

spark = make_spark("EDA_Quality")

comments = spark.read.parquet("s3a://kt863-dsan6000-datasets/project/reddit/parquet/comments/")
subms = spark.read.parquet("s3a://kt863-dsan6000-datasets/project/reddit/parquet/submissions/")

comments = prepare_dates(cache_and_use(comments))
subms = prepare_dates(cache_and_use(subms))

quality = []
for name, df in [("comments", comments), ("submissions", subms)]:
    total = df.count()
    null_body = df.filter(F.col("body").isNull() if name == "comments" else F.col("selftext").isNull()).count()
    null_author = df.filter(F.col("author").isNull()).count()
    min_date, max_date = df.agg(F.min("date"), F.max("date")).first()
    quality.append((name, total, null_body, null_author, str(min_date), str(max_date)))

qdf = spark.createDataFrame(quality, ["data_type", "total_rows", "null_text", "null_author", "date_start", "date_end"])

base_dir = Path("/home/ubuntu/spark-cluster/final_project_code/data")
csv_dir = base_dir / "csv"
plot_dir = base_dir / "plots"
csv_dir.mkdir(parents=True, exist_ok=True)
plot_dir.mkdir(parents=True, exist_ok=True)

out_path = csv_dir / "eda_quality.csv"
pdf = qdf.toPandas()
pdf.to_csv(out_path, index=False)
print(f"Wrote single CSV: {out_path}")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(pdf["data_type"], pdf["total_rows"], color="#4C72B0")
    ax.set_title("Total Rows by Dataset Type")
    ax.set_xlabel("Dataset")
    ax.set_ylabel("Total Rows")

    for i, val in enumerate(pdf["total_rows"]):
        ax.text(i, val, f"{val:,}", ha='center', va='bottom', fontsize=8)

    fig.tight_layout()
    plot_path = plot_dir / "eda_quality.png"
    fig.savefig(plot_path, dpi=300)
    plt.close(fig)
    print(f"Wrote PNG plot: {plot_path}")

except Exception as e:
    print(f"Plot skipped: {e}")

comments.unpersist()
subms.unpersist()
spark.stop()