import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import (DoubleType, IntegerType, StringType,
                               StructField, StructType, TimestampType)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
DIST = ROOT / "dist"
TMP = DATA / "_spark_in"

LOOP_SCHEMA = StructType([
    StructField("timestamp", TimestampType()),
    StructField("sensor_id", StringType()),
    StructField("city", StringType()),
    StructField("count", DoubleType()),
    StructField("occupancy_pct", DoubleType()),
    StructField("queue_m", DoubleType()),
])
PROBE_SCHEMA = StructType([
    StructField("timestamp", TimestampType()),
    StructField("city", StringType()),
    StructField("lat", DoubleType()),
    StructField("lon", DoubleType()),
    StructField("speed_kmh", DoubleType()),
])
SENSOR_SCHEMA = StructType([
    StructField("sensor_id", StringType()),
    StructField("link_id", IntegerType()),
    StructField("city", StringType()),
    StructField("lat", DoubleType()),
    StructField("lon", DoubleType()),
])

PLAN_NOTES = [
    ("FileScan", "The Parquet files and sensors.csv are read by FileScan, only the schema columns are read."),
    ("BroadcastHashJoin", "The 18-row sensors table is broadcast, so the geohash join and the link lookup do not shuffle the big tables."),
    ("EvalPython", "The geohash UDF is the EvalPython node: rows go to a Python worker and back, this is the slowest step."),
    ("Window", "Each window function (stuck zeros, imputation, forward fill) needs an Exchange on sensor or link plus a Sort."),
    ("HashAggregate", "The 5-minute groupBys are a partial HashAggregate, an Exchange, then a final HashAggregate."),
    ("hashpartitioning", "Exchange nodes use 4 partitions because spark.sql.shuffle.partitions is 4."),
]


def find_wheel():
    wheels = sorted(DIST.glob("traffic_audit-*.whl"))
    if not wheels:
        raise SystemExit("no wheel in dist/, run scripts/build_wheel.py first")
    return wheels[-1]


def start_spark():
    # workers must use the same python as the driver
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    spark = (SparkSession.builder.master("local[4]").appName("traffic_etl")
             .config("spark.sql.shuffle.partitions", "4")
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.ui.enabled", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    wheel = find_wheel()
    if os.name != "nt":
        spark.sparkContext.addPyFile(str(wheel))
    return spark, wheel


def arrow_type(name):
    if name == "timestamp":
        return pa.timestamp("us", tz="UTC")
    if name in ("sensor_id", "city"):
        return pa.string()
    return pa.float64()


def prep_parquet(name, schema):
    # pandas writes nanosecond timestamps, which Spark 3 cannot read, so cast first
    cols = schema.fieldNames()
    table = pq.read_table(DATA / f"{name}.parquet").select(cols)
    table = table.cast(pa.schema([(c, arrow_type(c)) for c in cols]))
    TMP.mkdir(exist_ok=True)
    path = TMP / f"{name}.parquet"
    pq.write_table(table, path)
    return str(path)


def read_parquet(spark, name, schema):
    return spark.read.schema(schema).parquet(prep_parquet(name, schema))


def num_or_null(c):
    return F.when(F.isnan(c) | (c < 0), None).otherwise(c)


def flag_stuck_zeros(df, min_run=30):
    # runs of zeros: new run id every time the zero flag changes
    w = Window.partitionBy("sensor_id").orderBy("timestamp")
    df = df.withColumn("is_zero", F.coalesce(F.col("count") == 0, F.lit(False)))
    changed = F.coalesce(F.col("is_zero") != F.lag("is_zero").over(w), F.lit(False))
    df = df.withColumn("changed", changed.cast("int"))
    df = df.withColumn("run_id", F.sum("changed").over(w.rowsBetween(Window.unboundedPreceding, 0)))
    run_len = F.count(F.lit(1)).over(Window.partitionBy("sensor_id", "run_id"))
    daytime = F.hour("timestamp").between(6, 21)
    stuck = F.col("is_zero") & (run_len >= min_run) & daytime
    return df.withColumn("stuck_zero", stuck).drop("is_zero", "changed", "run_id")


def impute(df):
    # fill with the mean of the same sensor and hour of day
    w = Window.partitionBy("sensor_id", F.hour("timestamp"))
    df = df.withColumn("imputed", F.col("count").isNull())
    for c in ("count", "occupancy_pct", "queue_m"):
        df = df.withColumn(c, F.coalesce(F.col(c), F.avg(c).over(w)))
    return df


def clean_loops(raw):
    df = raw
    for c in ("count", "occupancy_pct", "queue_m"):
        df = df.withColumn(c, num_or_null(F.col(c)))
    df = flag_stuck_zeros(df)
    for c in ("count", "occupancy_pct"):
        df = df.withColumn(c, F.when(F.col("stuck_zero"), None).otherwise(F.col(c)))
    return impute(df).cache()


def make_geohash_udf():
    # defined inside a function so Spark pickles it by value
    def geohash6(lat, lon):
        from traffic_audit.geohash import encode
        if lat is None or lon is None:
            return None
        return encode(lat, lon, 6)
    return F.udf(geohash6, StringType())


def haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = F.radians(lat1), F.radians(lat2)
    dl = F.radians(lon2 - lon1)
    a = F.sin((p2 - p1) / 2) ** 2 + F.cos(p1) * F.cos(p2) * F.sin(dl / 2) ** 2
    return 2 * 6371000 * F.asin(F.sqrt(a))


def match_probes(probes, sensors):
    gh = make_geohash_udf()
    p = (probes.withColumn("ping_id", F.monotonically_increasing_id())
         .withColumn("gh", gh("lat", "lon")).cache())
    s = (sensors.withColumn("gh", gh("lat", "lon"))
         .withColumnRenamed("lat", "s_lat").withColumnRenamed("lon", "s_lon"))
    cand = p.join(F.broadcast(s), ["city", "gh"])
    cand = cand.withColumn("dist_m", haversine_m(F.col("lat"), F.col("lon"), F.col("s_lat"), F.col("s_lon")))
    near = cand.filter(F.col("dist_m") < 150)
    w = Window.partitionBy("ping_id").orderBy("dist_m")
    best = near.withColumn("rn", F.row_number().over(w)).filter("rn = 1").drop("rn")
    return p, cand, best


def bin5(c):
    return F.timestamp_seconds(F.floor(c.cast("long") / 300) * 300)


def loops_5min(loops, sensors):
    j = loops.join(F.broadcast(sensors.select("sensor_id", "link_id")), "sensor_id")
    return (j.withColumn("ts5", bin5(F.col("timestamp")))
            .groupBy("link_id", "city", "ts5")
            .agg((F.sum("count") * 12).alias("flow"),
                 F.avg("occupancy_pct").alias("occupancy"),
                 F.max("queue_m").alias("queue_m"),
                 F.max(F.col("imputed").cast("int")).alias("imputed")))


def probes_5min(best):
    return (best.withColumn("ts5", bin5(F.col("timestamp")))
            .groupBy("link_id", "ts5")
            .agg(F.avg("speed_kmh").alias("speed_kmh"), F.count(F.lit(1)).alias("n_pings")))


def build_link5(loops5, probes5):
    df = (loops5.join(probes5, ["link_id", "ts5"], "left")
          .withColumnRenamed("ts5", "timestamp").fillna({"n_pings": 0}))
    w = Window.partitionBy("link_id").orderBy("timestamp")
    ffill = F.last("speed_kmh", ignorenulls=True).over(w.rowsBetween(Window.unboundedPreceding, 0))
    link_mean = F.avg("speed_kmh").over(Window.partitionBy("link_id"))
    df = df.withColumn("speed_missing", F.col("speed_kmh").isNull().cast("int"))
    df = df.withColumn("speed_kmh", F.coalesce(F.col("speed_kmh"), ffill, link_mean))
    cols = ["timestamp", "city", "link_id", "speed_kmh", "flow", "occupancy", "queue_m",
            "n_pings", "speed_missing", "imputed"]
    return df.select(cols).orderBy("link_id", "timestamp")


def save_plan(df):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        df.explain(True)
    plan = buf.getvalue()
    if not plan.strip():
        plan = df._jdf.queryExecution().toString()
    notes = ["Notes on the plan (sections go parsed, analyzed, optimized, physical):"]
    notes += ["- " + text for key, text in PLAN_NOTES if key in plan]
    OUT.mkdir(exist_ok=True)
    (OUT / "catalyst_plan.txt").write_text("\n".join(notes) + "\n\n" + plan, encoding="utf-8")


def audit_by_sensor(pdf):
    from traffic_audit import audit_counts
    total = {}
    for _, g in pdf.groupby("sensor_id"):
        for k, v in audit_counts(g["count"], 30).items():
            total[k] = total.get(k, 0) + v
    return total


def ids(df, col):
    return [r[0] for r in df.select(col).collect()]


def audit_summary(loops_raw, loops, p, cand, best, sensors, n_link5):
    from traffic_audit import join_match_rate, row_count
    raw = loops_raw.orderBy("sensor_id", "timestamp").toPandas()
    clean = loops.orderBy("sensor_id", "timestamp").select("sensor_id", "count").toPandas()
    ping_ids = ids(p, "ping_id")
    return {
        "rows": {"loops_raw": row_count(raw), "probes_raw": len(ping_ids), "link_5min": n_link5},
        "loops_raw": audit_by_sensor(raw),
        "loops_clean": audit_by_sensor(clean),
        "stuck_zero_rows_flagged": loops.filter("stuck_zero").count(),
        "geohash_match_rate": join_match_rate(ping_ids, ids(cand.select("ping_id").distinct(), "ping_id")),
        "within_150m_match_rate": join_match_rate(ping_ids, ids(best, "ping_id")),
        "sensors_matched_rate": join_match_rate(ids(sensors, "sensor_id"), ids(best.select("sensor_id").distinct(), "sensor_id")),
    }


def run():
    t0 = time.time()
    spark, wheel = start_spark()
    import traffic_audit
    print("traffic_audit imported from", traffic_audit.__file__)

    loops_raw = read_parquet(spark, "loop_counts", LOOP_SCHEMA)
    probes_raw = read_parquet(spark, "probe_gps", PROBE_SCHEMA)
    sensors = spark.read.csv(str(DATA / "sensors.csv"), header=True, schema=SENSOR_SCHEMA)

    loops = clean_loops(loops_raw)
    probes = probes_raw.withColumn("speed_kmh", num_or_null(F.col("speed_kmh")))
    p, cand, best = match_probes(probes, sensors)
    link5 = build_link5(loops_5min(loops, sensors), probes_5min(best))
    save_plan(link5)

    pdf = link5.toPandas()
    pdf.to_parquet(DATA / "link_5min.parquet", index=False)

    summary = audit_summary(loops_raw, loops, p, cand, best, sensors, len(pdf))
    rdd = probes_raw.select("city").rdd.map(lambda r: (r["city"], 1)).reduceByKey(lambda a, b: a + b)
    summary["pings_per_city"] = dict(rdd.collect())
    summary["wheel"] = wheel.name
    summary["traffic_audit_file"] = traffic_audit.__file__
    summary["seconds"] = round(time.time() - t0, 1)
    (OUT / "spark_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("link_5min rows:", len(pdf), "-> data/link_5min.parquet")
    spark.stop()
    return summary


if __name__ == "__main__":
    run()