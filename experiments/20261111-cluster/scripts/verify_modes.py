"""校验 native 与 udf 两条解析链路在相同输入上产出逐行一致的结果。"""
import argparse
import json
import sys

from pyspark.sql import SparkSession


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--left", required=True)
    ap.add_argument("--right", required=True)
    ap.add_argument("--result-file", required=True)
    args = ap.parse_args()

    spark = SparkSession.builder.appName("dwd-bench-verify").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    left = spark.read.parquet(args.left)
    right = spark.read.parquet(args.right)

    schema_equal = left.schema == right.schema
    left_rows = left.count()
    right_rows = right.count()
    diff_lr = left.exceptAll(right).count() if schema_equal else -1
    diff_rl = right.exceptAll(left).count() if schema_equal else -1

    payload = {
        "left": args.left,
        "right": args.right,
        "schema_equal": schema_equal,
        "left_schema": left.schema.simpleString(),
        "right_schema": right.schema.simpleString(),
        "left_rows": left_rows,
        "right_rows": right_rows,
        "rows_only_in_left": diff_lr,
        "rows_only_in_right": diff_rl,
        "identical": bool(schema_equal and left_rows == right_rows
                          and diff_lr == 0 and diff_rl == 0),
    }
    with open(args.result_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("VERIFY_RESULT " + json.dumps(payload, ensure_ascii=False))
    spark.stop()
    sys.exit(0 if payload["identical"] else 1)


if __name__ == "__main__":
    main()
