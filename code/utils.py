import os
from pyspark.sql import SparkSession, functions as F

def make_spark(app_name: str) -> SparkSession:
    spark = (
        SparkSession.builder
        .appName(app_name)
        .config("spark.executor.memory", "4g")
        .config("spark.driver.memory", "4g")
        .config("spark.executor.cores", "2")
        .config("spark.cores.max", "6")
        .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
        .config("spark.hadoop.fs.s3a.aws.credentials.provider", "com.amazonaws.auth.InstanceProfileCredentialsProvider")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .getOrCreate()
    )
    return spark

def prepare_dates(df):
    df = df.withColumn("ts", F.from_unixtime(F.col("created_utc")).cast("timestamp"))
    df = df.withColumn("date", F.to_date("ts"))
    df = df.withColumn("hour", F.hour("ts"))
    df = df.withColumn("year_month", F.date_format(F.col("date"), "yyyy-MM"))
    return df

def cache_and_use(df):
    df.cache()
    df.select(F.lit(1)).limit(1).count()
    return df

def maybe_repartition(df, target_partitions: int = 200):
    try:
        cur = df.rdd.getNumPartitions()
        if cur > target_partitions:
            return df.coalesce(target_partitions)
        elif cur < target_partitions:
            return df.repartition(target_partitions)
        else:
            return df
    except Exception:
        return df