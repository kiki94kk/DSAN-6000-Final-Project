#!/usr/bin/env python3
# Minimal, robust sentiment-only pipeline (no explode, no LDA/TF-IDF)

import os, sys, argparse
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import (
    col, lit, coalesce, concat_ws, lower, trim, regexp_replace, date_trunc,
    array, size, array_intersect, explode, length
)
from pyspark.ml.feature import RegexTokenizer, StopWordsRemover

def parse_args():
    p = argparse.ArgumentParser("Sentiment-only (tiny & safe)")
    p.add_argument("net_id", type=str, help="NETID for default S3 paths")
    p.add_argument("--bucket-prefix", default="{net}-dsan6000-datasets")
    p.add_argument("--comments-path", default=None)
    p.add_argument("--submissions-path", default=None)
    p.add_argument("--sample-frac", type=float, default=0.3)  # small for safety
    p.add_argument("--max-docs-per-subreddit", type=int, default=50000)
    p.add_argument("--max-tokens-per-doc", type=int, default=50)
    p.add_argument("--no-s3-write", action="store_true")
    return p.parse_args()

def s3_paths(net_id, bucket_pattern):
    bucket = bucket_pattern.format(net=net_id)
    base = f"s3a://{bucket}/project/reddit/parquet"
    return f"{base}/comments/", f"{base}/submissions/"

def read_filtered(spark, comments_path, submissions_path):
    df_c = spark.read.parquet(comments_path)
    df_s = spark.read.parquet(submissions_path)
    df_cu = df_c.select(
        col("id").alias("doc_id"), col("subreddit"), col("date"),
        col("score").cast("double"), lit(None).cast("double").alias("num_comments"),
        lit("comment").alias("kind"), col("body").alias("text_raw"),
    )
    df_su = df_s.select(
        col("id").alias("doc_id"), col("subreddit"), col("date"),
        col("score").cast("double"), col("num_comments").cast("double"),
        lit("submission").alias("kind"),
        concat_ws(" ", col("title"), col("selftext")).alias("text_raw"),
    )
    df = df_cu.unionByName(df_su)
    return df.withColumn("engagement", coalesce(col("score"), lit(0.0)) + coalesce(col("num_comments"), lit(0.0)))

def clean_text(df: DataFrame) -> DataFrame:
    url_pat = r"https?://\S+|www\.\S+"
    md_quote = r"(?m)^\s*>.*$"
    user_refs = r"u\/[A-Za-z0-9_-]+|@[A-Za-z0-9_]+"
    sub_refs  = r"r\/[A-Za-z0-9_]+"
    code_f    = r"```.+?```"
    html_ents = r"&\w+;"
    x = trim(lower(
        regexp_replace(
            regexp_replace(
                regexp_replace(
                    regexp_replace(
                        regexp_replace(
                            regexp_replace(col("text_raw"), url_pat, " "),
                            md_quote, " "
                        ), code_f, " "
                    ), user_refs, " "
                ), sub_refs, " "
            ), html_ents, " "
        )
    ))
    x = regexp_replace(x, r"[^a-z0-9\s\'\-]", " ")
    x = regexp_replace(x, r"\s+", " ")
    return df.withColumn("text_clean", x)

def tokenize_limit(df: DataFrame, max_tokens: int) -> DataFrame:
    tok = RegexTokenizer(inputCol="text_clean", outputCol="tokens_raw", pattern=r"\W+")
    df = tok.transform(df)
    stop = StopWordsRemover(inputCol="tokens_raw", outputCol="tokens")
    extras = ["amp","im","dont","didnt","doesnt","youre","hes","shes","theyre",
              "ive","reddit","subreddit","edit","deleted","removed","http","https"]
    stop.setStopWords(stop.getStopWords() + extras)
    df = stop.transform(df)
    # slice tokens without explode
    from pyspark.sql.functions import slice as arr_slice
    return df.withColumn("tokens_proc", arr_slice(col("tokens"), 1, max_tokens))

# tiny lexicon sentiment, pure Spark (no pandas UDF)
POS = ["good","great","excellent","love","like","amazing","awesome","win","happy","safe",
       "help","support","recover","hope","progress","best","thank","brave","rescue","relief"]
NEG = ["bad","terrible","awful","hate","dislike","horrible","lose","sad","unsafe","crisis",
       "fear","worse","worst","angry","scared","dead","death","violence","fraud","scam",
       "injury","hurt","attack","panic","storm","disaster","earthquake","flood"]

def add_sentiment(df: DataFrame) -> DataFrame:
    from pyspark.sql.functions import greatest
    pos_cnt = size(array_intersect(col("tokens_proc"), array(*[lit(w) for w in POS])))
    neg_cnt = size(array_intersect(col("tokens_proc"), array(*[lit(w) for w in NEG])))
    denom  = greatest(pos_cnt + neg_cnt, lit(1))
    sent   = (pos_cnt - neg_cnt) / denom
    return df.withColumn("sentiment", sent)

def write_csv(df: DataFrame, path_local: str, s3_key: str, write_s3: bool):
    import os, shutil
    tmp = path_local + ".__tmp"
    os.makedirs(os.path.dirname(path_local), exist_ok=True)
    if os.path.exists(path_local):
        try:
            if os.path.isdir(path_local): shutil.rmtree(path_local)
            else: os.remove(path_local)
        except: pass
    df.coalesce(1).write.mode("overwrite").option("header", True).csv(tmp)
    part = None
    for f in os.listdir(tmp):
        if f.startswith("part-") and f.endswith(".csv"):
            part = os.path.join(tmp, f); break
    if part: os.replace(part, path_local)
    shutil.rmtree(tmp, ignore_errors=True)
    if write_s3 and s3_key:
        df.write.mode("overwrite").option("header", True).csv(s3_key)

def main():
    args = parse_args()
    spark = SparkSession.builder.appName("Reddit_NLP_Sentiment_Only_Tiny").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    csv_dir = "/home/ubuntu/data/csv"
    write_s3 = not args.no_s3_write
    if args.comments_path and args.submissions_path:
        cp, sp = args.comments_path, args.submissions_path
    else:
        cp, sp = s3_paths(args.net_id, args.bucket_prefix)

    # read + sample
    df = read_filtered(spark, cp, sp)
    if args.sample_frac < 1.0:
        df = df.sample(False, args.sample_frac, seed=42)

    # cap per-subreddit
    from pyspark.sql import Window
    from pyspark.sql.functions import row_number
    w = Window.partitionBy("subreddit").orderBy(col("date").desc())
    df = df.withColumn("rn", row_number().over(w)).where(col("rn") <= args.max_docs_per_subreddit).drop("rn")

    # clean → tokens (limited) → lexicon sentiment
    df = clean_text(df)
    df = tokenize_limit(df, args.max_tokens_per_doc)
    df = add_sentiment(df)

    # weekly sentiment by subreddit (tiny shuffle)
    from pyspark.sql.functions import avg as F_avg, count as F_count
    sent_week = (df.withColumn("week", date_trunc("week", col("date")))
                   .groupBy("subreddit","week")
                   .agg(F_avg("sentiment").alias("mean_sentiment"),
                        F_count(lit(1)).alias("n_docs"))
                   .orderBy("subreddit","week"))

    # small doc sample
    doc_sample = df.select("doc_id","subreddit","kind","sentiment","engagement").sample(False, 0.01, seed=99)

    # write outputs (local + S3)
    s3_root = f"s3a://{args.bucket_prefix.format(net=args.net_id)}/project/reddit/csv"
    write_csv(sent_week, f"{csv_dir}/nlp_sentiment_by_subreddit.csv",
              f"{s3_root}/nlp_sentiment_by_subreddit" if write_s3 else None, write_s3)
    write_csv(doc_sample, f"{csv_dir}/nlp_sentiment_by_doc_sample.csv",
              f"{s3_root}/nlp_sentiment_by_doc_sample" if write_s3 else None, write_s3)

    print("✅ Sentiment-only finished.")
    print("Local:", csv_dir)
    if write_s3: print("S3:", s3_root)

if __name__ == "__main__":
    sys.exit(main())


# chmod +x /home/ubuntu/spark-cluster/code/nlp/reddit_nlp_sentiment_only.py --> make this file available for execution