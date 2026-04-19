"""
AWS Glue ETL job — normalized JSONL → Parquet feature store.

Reads all normalized JSONL files from s3://3sharks1blue-processed/normalized/,
flattens the nested schema, validates, and writes Parquet to
s3://3sharks1blue-features/ partitioned by source and date.

Run via: aws glue start-job-run --job-name ocean-etl
"""
import sys
from awsglue.transforms import *
from awsglue.utils import getResolvedOptions
from pyspark.context import SparkContext
from awsglue.context import GlueContext
from awsglue.job import Job
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType

args = getResolvedOptions(sys.argv, ["JOB_NAME", "processed_bucket", "features_bucket"])

sc = SparkContext()
glueContext = GlueContext(sc)
spark = glueContext.spark_session
job = Job(glueContext)
job.init(args["JOB_NAME"], args)

PROCESSED_PATH = f"s3://{args['processed_bucket']}/normalized/"
FEATURES_PATH = f"s3://{args['features_bucket']}/"

# ── Read all normalized JSONL ─────────────────────────────────────────────────
raw_df = spark.read.json(PROCESSED_PATH)

# ── Flatten nested location + measurements structs ────────────────────────────
flat_df = raw_df.select(
    F.col("source"),
    F.col("timestamp").cast("timestamp"),
    F.col("ingested_at").cast("timestamp"),
    F.col("location.lat").cast(DoubleType()).alias("lat"),
    F.col("location.lon").cast(DoubleType()).alias("lon"),
    F.col("location.depth_m").cast(DoubleType()).alias("depth_m"),
    F.col("measurements.temperature_c").cast(DoubleType()).alias("temperature_c"),
    F.col("measurements.salinity_psu").cast(DoubleType()).alias("salinity_psu"),
    F.col("measurements.ssh_m").cast(DoubleType()).alias("ssh_m"),
    F.col("measurements.dissolved_oxygen_umol_kg").cast(DoubleType()).alias("dissolved_oxygen_umol_kg"),
    F.col("measurements.chlorophyll_ug_l").cast(DoubleType()).alias("chlorophyll_ug_l"),
    F.col("measurements.pressure_dbar").cast(DoubleType()).alias("pressure_dbar"),
    F.col("measurements.current_u_ms").cast(DoubleType()).alias("current_u_ms"),
    F.col("measurements.current_v_ms").cast(DoubleType()).alias("current_v_ms"),
    F.col("measurements.nitrate_umol_l").cast(DoubleType()).alias("nitrate_umol_l"),
    F.col("measurements.ph").cast(DoubleType()).alias("ph"),
)

# ── Add partition columns ─────────────────────────────────────────────────────
partitioned_df = flat_df.withColumn("year", F.year("timestamp")) \
                         .withColumn("month", F.month("timestamp")) \
                         .withColumn("day", F.dayofmonth("timestamp"))

# ── Drop rows with no usable measurement ─────────────────────────────────────
measurement_cols = [
    "temperature_c", "salinity_psu", "ssh_m", "dissolved_oxygen_umol_kg",
    "chlorophyll_ug_l", "pressure_dbar", "current_u_ms", "current_v_ms",
    "nitrate_umol_l", "ph",
]
all_null = F.reduce(lambda a, b: a & b, [F.col(c).isNull() for c in measurement_cols])
clean_df = partitioned_df.filter(~all_null)

# ── Write Parquet, partitioned by source/year/month/day ──────────────────────
clean_df.write \
    .mode("overwrite") \
    .partitionBy("source", "year", "month", "day") \
    .parquet(FEATURES_PATH)

print(f"ETL complete. Written to {FEATURES_PATH}")
job.commit()
