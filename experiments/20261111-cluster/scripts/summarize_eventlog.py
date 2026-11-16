"""把 Spark event log 汇总成每次运行的 stage 级耗时/IO 摘要。

Spark 事件日志本身是 JSON Lines，文件较大；这里只抽取写报告需要的量：
- 应用起止时间
- 每个 stage 的任务数、墙钟、任务 CPU 秒、读/写字节、shuffle 字节
- 应用级合计

用法：python summarize_eventlog.py <event_log_dir> <out_dir>
"""
import json
import sys
from pathlib import Path


def summarize(path: Path) -> dict:
    stages = {}
    app = {"app_id": None, "app_name": None, "start_ms": None, "end_ms": None}
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            name = ev.get("Event")
            if name == "SparkListenerApplicationStart":
                app["app_id"] = ev.get("App ID")
                app["app_name"] = ev.get("App Name")
                app["start_ms"] = ev.get("Timestamp")
            elif name == "SparkListenerApplicationEnd":
                app["end_ms"] = ev.get("Timestamp")
            elif name == "SparkListenerTaskEnd":
                sid = ev.get("Stage ID")
                st = stages.setdefault(sid, {
                    "stage_id": sid,
                    "stage_name": None,
                    "tasks": 0,
                    "task_cpu_sec": 0.0,
                    "max_task_sec": 0.0,
                    "input_bytes": 0,
                    "output_bytes": 0,
                    "shuffle_read_bytes": 0,
                    "shuffle_write_bytes": 0,
                    "failed": 0,
                })
                metrics = ev.get("Task Metrics") or {}
                run_ms = metrics.get("Executor Run Time", 0) or 0
                st["tasks"] += 1
                st["task_cpu_sec"] += run_ms / 1000.0
                st["max_task_sec"] = max(st["max_task_sec"], run_ms / 1000.0)
                st["input_bytes"] += (metrics.get("Input Metrics") or {}).get("Bytes Read", 0) or 0
                st["output_bytes"] += (metrics.get("Output Metrics") or {}).get("Bytes Written", 0) or 0
                sr = metrics.get("Shuffle Read Metrics") or {}
                st["shuffle_read_bytes"] += (sr.get("Local Bytes Read", 0) or 0) + \
                    (sr.get("Remote Bytes Read", 0) or 0)
                st["shuffle_write_bytes"] += (metrics.get("Shuffle Write Metrics") or {}).get("Bytes Written", 0) or 0
                st["failed"] += 1 if ev.get("Task End Reason", {}).get("Reason") != "Success" else 0
            elif name == "SparkListenerStageCompleted":
                info = ev.get("Stage Info") or {}
                sid = info.get("Stage ID")
                st = stages.setdefault(sid, {
                    "stage_id": sid, "stage_name": None, "tasks": 0, "task_cpu_sec": 0.0,
                    "max_task_sec": 0.0, "input_bytes": 0, "output_bytes": 0,
                    "shuffle_read_bytes": 0, "shuffle_write_bytes": 0, "failed": 0,
                })
                st["stage_name"] = info.get("Stage Name")
                st["num_tasks_planned"] = info.get("Number of Tasks")
                sub, comp = info.get("Submission Time"), info.get("Completion Time")
                if sub is not None and comp is not None:
                    st["wall_sec"] = round((comp - sub) / 1000.0, 3)

    stage_list = sorted(stages.values(), key=lambda s: s["stage_id"])
    for s in stage_list:
        s["task_cpu_sec"] = round(s["task_cpu_sec"], 2)
        s["max_task_sec"] = round(s["max_task_sec"], 2)
    totals = {
        "tasks": sum(s["tasks"] for s in stage_list),
        "task_cpu_sec": round(sum(s["task_cpu_sec"] for s in stage_list), 2),
        "input_bytes": sum(s["input_bytes"] for s in stage_list),
        "output_bytes": sum(s["output_bytes"] for s in stage_list),
        "shuffle_read_bytes": sum(s["shuffle_read_bytes"] for s in stage_list),
        "shuffle_write_bytes": sum(s["shuffle_write_bytes"] for s in stage_list),
        "stage_wall_sec": round(sum(s.get("wall_sec", 0.0) for s in stage_list), 2),
    }
    duration = None
    if app["start_ms"] and app["end_ms"]:
        duration = round((app["end_ms"] - app["start_ms"]) / 1000.0, 2)
    return {
        "event_log": str(path),
        "app_id": app["app_id"],
        "app_name": app["app_name"],
        "app_duration_sec": duration,
        "stages": stage_list,
        "totals": totals,
    }


def main() -> None:
    src = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.iterdir()):
        if p.is_file() and p.stat().st_size > 0 and not p.name.startswith("."):
            try:
                payload = summarize(p)
            except Exception as exc:  # 事件日志可能正在写入，跳过坏文件
                print(f"[skip] {p.name}: {exc}")
                continue
            out = out_dir / (p.name + ".summary.json")
            out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[ok] {p.name} -> {out.name}")


if __name__ == "__main__":
    main()
