"""第 6 章集群实验的 DWD 解析基准作业。

负载与 src/spark/hive_pipeline.py 的 stage_dwd 完全同构：
读取骨架表 CSV，把 feature_str 按 <01>/<02>/<03> 拆成 10 个骨架域数组，
写 parquet 明细。区别只在于输入是固定行数的独立子集、输出到独立目录。

两种实现：
  native —— split/transform/filter 原生化高阶函数（论文主线实现）
  udf    —— 单个 Python UDF 逐行解析（对照组）

只写实验产物，不读写现有数仓表。
"""
import argparse
import json
import os
import platform
import socket
import time
from datetime import datetime, timezone

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T

SEP_FEATURE = "\x01"
SEP_FIELD = "\x02"
SEP_WEIGHT = "\x03"

SKELETON_FIELDS = ["205", "206", "207", "210", "216", "301", "508", "509", "702", "853"]


# ---------------------------------------------------------------- 两种解析实现

def _parse_kv(col):
    """特征串 → array<struct<f,v>>，与 hive_pipeline.parse_kv 一致。"""
    return F.transform(
        F.split(col, SEP_FEATURE),
        lambda x: F.struct(
            F.split(x, SEP_FIELD).getItem(0).alias("f"),
            F.split(F.split(x, SEP_FIELD).getItem(1), SEP_WEIGHT).getItem(0).alias("v"),
        ),
    )


def _values_of(pairs, fid):
    return F.transform(F.filter(pairs, lambda p: p["f"] == fid), lambda p: p["v"])


def parse_native(df):
    df = df.withColumn("_pairs", _parse_kv(F.col("feature_str")))
    for fid in SKELETON_FIELDS:
        df = df.withColumn(f"f_{fid}", _values_of(F.col("_pairs"), fid))
    return df.select(
        "row_no", "click", "conversion", "user_id",
        *[f"f_{fid}" for fid in SKELETON_FIELDS],
    )


def parse_udf(df):
    schema = T.StructType([
        T.StructField(f"f_{fid}", T.ArrayType(T.StringType())) for fid in SKELETON_FIELDS
    ])
    watch = set(SKELETON_FIELDS)

    def _parse_one(s):
        buckets = {fid: [] for fid in SKELETON_FIELDS}
        if s:
            for item in s.split(SEP_FEATURE):
                parts = item.split(SEP_FIELD)
                if len(parts) < 2 or parts[0] not in watch:
                    continue
                buckets[parts[0]].append(parts[1].split(SEP_WEIGHT)[0])
        return tuple(buckets[fid] for fid in SKELETON_FIELDS)

    parser = F.udf(_parse_one, schema)
    df = df.withColumn("_parsed", parser(F.col("feature_str")))
    return df.select(
        "row_no", "click", "conversion", "user_id",
        *[F.col(f"_parsed.f_{fid}").alias(f"f_{fid}") for fid in SKELETON_FIELDS],
    )


# ---------------------------------------------------------------- 主流程

def build_spark(app_name: str) -> SparkSession:
    return (
        SparkSession.builder.appName(app_name)
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.sql.execution.pythonUDF.arrow.enabled", "false")
        .getOrCreate()
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="DWD 解析耗时基准（native vs Python UDF）")
    ap.add_argument("--mode", choices=["native", "udf"], required=True)
    ap.add_argument("--input", required=True, help="骨架表 CSV（6 列，无表头）")
    ap.add_argument("--output", required=True, help="parquet 输出目录")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--result-file", required=True, help="JSONL 计时结果追加写入")
    ap.add_argument("--limit", type=int, default=0, help="仅取前 N 行（验证用，0 为全量）")
    args = ap.parse_args()

    t_session = time.perf_counter()
    spark = build_spark(f"dwd-bench-{args.mode}-{args.run_id}")
    spark.sparkContext.setLogLevel("WARN")
    session_sec = time.perf_counter() - t_session

    raw = (
        spark.read.option("header", False)
        .option("inferSchema", False)
        .option("sep", ",")
        .csv(args.input)
        .toDF("row_no", "click", "conversion", "user_id", "extra_int", "feature_str")
        .select(
            F.col("row_no").cast("long"),
            F.col("click").cast("int"),
            F.col("conversion").cast("int"),
            F.col("user_id"),
            F.col("feature_str"),
        )
    )
    if args.limit:
        raw = raw.limit(args.limit)

    parsed = parse_native(raw) if args.mode == "native" else parse_udf(raw)

    # 只计 read + parse + write 的墙钟；不含会话初始化与事后行数复核
    t0 = time.perf_counter()
    parsed.write.mode("overwrite").format("parquet").save(args.output)
    elapsed = time.perf_counter() - t0

    t_verify = time.perf_counter()
    out_rows = spark.read.parquet(args.output).count()
    verify_sec = time.perf_counter() - t_verify

    infos = []
    app_id = spark.sparkContext.applicationId
    try:
        import urllib.request
        url = f"http://127.0.0.1:4040/api/v1/applications/{app_id}/executors"
        with urllib.request.urlopen(url, timeout=10) as resp:
            infos = [e for e in json.load(resp) if e.get("id") != "driver"]
    except Exception as exc:  # UI 未就绪时不影响主结果
        print(f"[warn] executor info unavailable: {exc}", flush=True)
    input_bytes = os.path.getsize(args.input)

    payload = {
        "run_id": args.run_id,
        "mode": args.mode,
        "limit": args.limit,
        "input": args.input,
        "input_bytes": input_bytes,
        "input_gb": round(input_bytes / 1024 ** 3, 3),
        "output": args.output,
        "output_rows": out_rows,
        "elapsed_sec": round(elapsed, 3),
        "session_init_sec": round(session_sec, 3),
        "verify_count_sec": round(verify_sec, 3),
        "executor_count": len(infos),
        "executor_hosts": sorted({str(e.get("hostPort", "")).split(":")[0] for e in infos}),
        "executor_cores": sorted({e.get("totalCores") for e in infos if e.get("totalCores")}),
        "app_id": app_id,
        "master": spark.sparkContext.master,
        "spark_version": spark.version,
        "driver_host": socket.gethostname(),
        "python_version": platform.python_version(),
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "spark_conf": {
            k: v for k, v in spark.sparkContext.getConf().getAll()
            if k in {
                "spark.executor.cores", "spark.executor.memory",
                "spark.executor.memoryOverhead", "spark.cores.max",
                "spark.sql.files.maxPartitionBytes", "spark.sql.shuffle.partitions",
                "spark.sql.execution.pythonUDF.arrow.enabled", "spark.python.worker.memory",
            }
        },
    }
    os.makedirs(os.path.dirname(args.result_file), exist_ok=True)
    with open(args.result_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    print("BENCH_RESULT " + json.dumps(payload, ensure_ascii=False), flush=True)
    spark.stop()


if __name__ == "__main__":
    main()
