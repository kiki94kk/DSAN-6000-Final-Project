#!/usr/bin/env python3
import argparse
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, lit, concat_ws, coalesce, lower, trim, regexp_replace, date_trunc, posexplode
from pyspark.ml.feature import RegexTokenizer, StopWordsRemover, CountVectorizer, IDF
from pyspark.ml.clustering import LDA
from pyspark.ml.functions import vector_to_array
from pyspark.sql.types import StringType
from pyspark.sql.functions import udf

def args_():
    p = argparse.ArgumentParser("Micro LDA (safe)")
    p.add_argument("net_id")
    p.add_argument("--bucket-prefix", default="{net}-dsan6000-datasets")
    p.add_argument("--comments-path")
    p.add_argument("--submissions-path")
    p.add_argument("--sample-frac", type=float, default=0.02)
    p.add_argument("--k", type=int, default=6)
    p.add_argument("--iter", type=int, default=6)
    p.add_argument("--min-df", type=int, default=200)
    p.add_argument("--vocab-size", type=int, default=10000)
    p.add_argument("--no-s3-write", action="store_true")
    return p.parse_args()

def s3p(net, bp):
    b = bp.format(net=net)
    base = f"s3a://{b}/project/reddit/parquet"
    return f"{base}/comments/", f"{base}/submissions/"

def read(s, cp, sp):
    c = s.read.parquet(cp)
    u = s.read.parquet(sp)
    c = c.select(col("id").alias("doc_id"), "subreddit", "date", col("body").alias("text"))
    u = u.select(col("id").alias("doc_id"), "subreddit", "date", concat_ws(" ", col("title"), col("selftext")).alias("text"))
    return c.unionByName(u)

def clean(df):
    url = r"https?://\S+|www\.\S+"
    md = r"(?m)^\s*>.*$"
    usr = r"u\/[A-Za-z0-9_-]+|@[A-Za-z0-9_]+"
    sub = r"r\/[A-Za-z0-9_]+"
    code = r"```.+?```"
    html = r"&\w+;"
    x = trim(lower(regexp_replace(regexp_replace(regexp_replace(regexp_replace(regexp_replace(regexp_replace(col("text"), url, " "), md, " "), code, " "), usr, " "), sub, " "), html, " ")))
    x = regexp_replace(x, r"[^a-z0-9\s\'\-]", " ")
    x = regexp_replace(x, r"\s+", " ")
    return df.withColumn("text_clean", x)

def token(df):
    t = RegexTokenizer(inputCol="text_clean", outputCol="tok", pattern=r"\W+")
    df = t.transform(df)
    sw = StopWordsRemover(inputCol="tok", outputCol="toks")
    sw.setStopWords(sw.getStopWords() + ["amp", "im", "dont", "didnt", "doesnt", "youre", "ive", "http", "https", "reddit", "subreddit", "edit", "deleted", "removed"])
    return sw.transform(df)

def write_csv(df, local_path, s3_key, write_s3):
    import os, shutil
    tmp = local_path + ".__tmp"
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    if os.path.exists(local_path):
        try:
            shutil.rmtree(local_path) if os.path.isdir(local_path) else os.remove(local_path)
        except:
            pass
    df.coalesce(1).write.mode("overwrite").option("header", True).csv(tmp)
    part = None
    for f in os.listdir(tmp):
        if f.startswith("part-") and f.endswith(".csv"):
            part = os.path.join(tmp, f)
            break
    if part:
        os.replace(part, local_path)
    shutil.rmtree(tmp, ignore_errors=True)
    if write_s3 and s3_key:
        df.write.mode("overwrite").option("header", True).csv(s3_key)

def main():
    a = args_()
    s = SparkSession.builder.appName("Micro_LDA_Safe").getOrCreate()
    s.sparkContext.setLogLevel("WARN")
    cp, sp = (a.comments_path, a.submissions_path) if (a.comments_path and a.submissions_path) else s3p(a.net_id, a.bucket_prefix)
    df = read(s, cp, sp).sample(False, a.sample_frac, seed=13)
    df = clean(df)
    df = token(df)

    cv = CountVectorizer(inputCol="toks", outputCol="tf", minDF=a.min_df, vocabSize=a.vocab_size)
    cvm = cv.fit(df)
    tf_df = cvm.transform(df)
    idf = IDF(inputCol="tf", outputCol="tfidf")
    idf_model = idf.fit(tf_df)
    d = idf_model.transform(tf_df)

    lda = LDA(k=a.k, maxIter=a.iter, featuresCol="tfidf", topicDistributionCol="td", seed=1337)
    m = lda.fit(d)
    topics = m.describeTopics(maxTermsPerTopic=10)

    vocab = cvm.vocabulary
    idx2 = udf(lambda i: vocab[i] if 0 <= i < len(vocab) else "", StringType())
    tw = topics.select("topic", posexplode("termIndices").alias("pos", "termIndex"), posexplode("termWeights").alias("pos2", "weight")).where(col("pos") == col("pos2")).drop("pos", "pos2")
    tw = tw.withColumn("term", idx2(col("termIndex"))).select("topic", "term", "weight")

    td = m.transform(d).select("subreddit", vector_to_array("td").alias("arr"))
    for i in range(a.k):
        td = td.withColumn(f"t{i}", col("arr")[i])
    td = td.drop("arr").groupBy("subreddit").avg(*[f"t{i}" for i in range(a.k)]).orderBy("subreddit")

    csv = "/home/ubuntu/data/csv"
    s3 = f"s3a://{a.bucket_prefix.format(net=a.net_id)}/project/reddit/csv"
    write_csv(tw.orderBy("topic", "weight", ascending=[True, False]), f"{csv}/nlp_topic_keywords_micro.csv", f"{s3}/nlp_topic_keywords_micro" if not a.no_s3_write else None, not a.no_s3_write)
    write_csv(td, f"{csv}/nlp_topic_distribution_by_subreddit_micro.csv", f"{s3}/nlp_topic_distribution_by_subreddit_micro" if not a.no_s3_write else None, not a.no_s3_write)
    print("Micro LDA done.")

if __name__ == "__main__":
    main()