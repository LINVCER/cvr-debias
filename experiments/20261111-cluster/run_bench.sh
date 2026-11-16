#!/usr/bin/env bash
# 第 6 章集群实验执行脚本（在 Ubuntu WSL 内以 root 运行）
#   wsl -d Ubuntu -u root -- bash /mnt/e/BISHE/experiments/20261111-cluster/run_bench.sh warmup
#   wsl -d Ubuntu -u root -- bash /mnt/e/BISHE/experiments/20261111-cluster/run_bench.sh scaling
#   wsl -d Ubuntu -u root -- bash /mnt/e/BISHE/experiments/20261111-cluster/run_bench.sh udf
#   wsl -d Ubuntu -u root -- bash /mnt/e/BISHE/experiments/20261111-cluster/run_bench.sh verify
set -euo pipefail

COMPOSE=/mnt/e/BISHE/experiments/20261111-cluster/docker-compose.yml
BENCH=/opt/bench              # WSL 宿主机路径
CBENCH=/work/bench            # 容器内挂载路径
INPUT=$CBENCH/input/skeleton_train_12m.csv
RESULT=$CBENCH/results/timings.jsonl
SUBMIT=/opt/spark/bin/spark-submit
PHASE=${1:-all}

mkdir -p "$BENCH"/{results,events,logs,out,summary}

alive_workers() {
  curl -s http://127.0.0.1:18080/json/ \
    | python3 -c 'import sys,json; d=json.load(sys.stdin); print(sum(1 for w in d.get("workers",[]) if w.get("state")=="ALIVE"))' \
    2>/dev/null || echo 0
}

ensure_cluster() {
  local n=$1
  docker compose -f "$COMPOSE" up -d spark-master >/dev/null
  for i in 1 2 3; do
    if [ "$i" -le "$n" ]; then
      docker compose -f "$COMPOSE" up -d "spark-worker-$i" >/dev/null
    else
      docker compose -f "$COMPOSE" stop "spark-worker-$i" >/dev/null 2>&1 || true
    fi
  done
  for _ in $(seq 1 60); do
    local alive
    alive=$(alive_workers)
    if [ "$alive" -eq "$n" ]; then
      echo "[cluster] $n worker(s) alive"
      return 0
    fi
    sleep 2
  done
  echo "[cluster] 等待 $n 个 worker 超时，当前 $(alive_workers)" >&2
  docker compose -f "$COMPOSE" ps >&2
  return 1
}

run_case() {
  local mode=$1 nodes=$2 rep=$3 limit=$4
  local run_id="${mode}_n${nodes}_r${rep}"
  [ "$limit" -gt 0 ] && run_id="${run_id}_limit${limit}"
  local out="$CBENCH/out/$run_id"
  local out_host="$BENCH/out/$run_id"
  local log="$BENCH/logs/$run_id.log"

  rm -rf "$out_host"
  sync
  echo 3 > /proc/sys/vm/drop_caches || true

  echo "[run] $run_id start $(date -Iseconds)"
  docker compose -f "$COMPOSE" exec -T spark-master "$SUBMIT" \
    --master spark://spark-master:7077 \
    --deploy-mode client \
    --driver-memory 1g \
    --conf spark.driver.host=spark-master \
    --conf spark.driver.bindAddress=0.0.0.0 \
    --executor-memory 750m \
    --executor-cores 2 \
    --conf spark.executor.memoryOverhead=384 \
    --conf spark.cores.max=$((2 * nodes)) \
    --conf spark.sql.files.maxPartitionBytes=64m \
    --conf spark.eventLog.enabled=true \
    --conf spark.eventLog.dir=file:///work/bench/events \
    --conf spark.dynamicAllocation.enabled=false \
    --conf spark.python.worker.memory=256m \
    --conf spark.task.maxFailures=1 \
    /work/scripts/parse_bench.py \
    --mode "$mode" \
    --input "$INPUT" \
    --output "$out" \
    --run-id "$run_id" \
    --result-file "$RESULT" \
    --limit "$limit" 2>&1 | tee "$log"
  echo "[run] $run_id end $(date -Iseconds) out_size=$(du -sh "$out_host" | cut -f1)"
}

wait_all_jobs() {
  # 上一个 spark-submit 结束后 Standalone 集群可能还有临时 executor 退出，留出回收时间
  sleep 3
}

case "$PHASE" in
  warmup)
    ensure_cluster 1
    run_case native 1 1 200000
    wait_all_jobs
    run_case udf 1 1 200000
    ;;
  scaling)
    for n in 1 2 3; do
      ensure_cluster "$n"
      for rep in 1 2; do
        run_case native "$n" "$rep" 0
        wait_all_jobs
      done
    done
    ;;
  udf)
    ensure_cluster 2
    for rep in 1 2; do
      run_case udf 2 "$rep" 0
      wait_all_jobs
    done
    ;;
  verify)
    ensure_cluster 1
    local_out="$CBENCH/out"
    docker compose -f "$COMPOSE" exec -T spark-master "$SUBMIT" \
      --master spark://spark-master:7077 \
      --deploy-mode client \
      --driver-memory 1g \
      --conf spark.driver.host=spark-master \
      --conf spark.driver.bindAddress=0.0.0.0 \
      --executor-memory 750m \
      --executor-cores 2 \
      --conf spark.executor.memoryOverhead=384 \
      /work/scripts/verify_modes.py \
      --left "$local_out/native_n1_r1_limit200000" \
      --right "$local_out/udf_n1_r1_limit200000" \
      --result-file /work/bench/results/verify.json
    ;;
  all)
    "$0" warmup
    "$0" verify
    "$0" scaling
    "$0" udf
    ;;
  *)
    echo "unknown phase: $PHASE" >&2
    exit 2
    ;;
esac

echo "[done] phase=$PHASE"
