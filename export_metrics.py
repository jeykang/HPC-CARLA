#!/usr/bin/env python3
# export_metrics.py
import os, argparse, csv, sys
from pathlib import Path

from tools.metrics_streams import samples, streams

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state-dir", default=os.environ.get("STATE_DIR") or (Path(os.environ.get("PROJECT_ROOT",".")).resolve()/"collection_state"))
    ap.add_argument("--out-prefix", default="metrics_export")
    args = ap.parse_args()

    found = {kind: list(streams(args.state_dir, kind)) for kind in ("gpu", "system")}
    if not any(found.values()):
        sys.exit(f"error: no metrics under {args.state_dir}; nothing was written")

    out_gpu = Path(f"{args.out_prefix}_gpu.csv")
    out_sys = Path(f"{args.out_prefix}_system.csv")

    # GPU CSV — every SLURM job's stream (gpu.159027.jsonl; without a job: gpu.jsonl)
    with out_gpu.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ts","node","slurm_job_id","gpu","job_id","sm","mem_used_MiB","mem_total_MiB","power_W","tempC","pstate","clock_sm","clock_mem"])
        for slurm_job_id, stream in found["gpu"]:
            for r in samples(stream):
                w.writerow([r.get("ts"), r.get("node"), slurm_job_id, r.get("index"), r.get("job_id"),
                            r.get("util_sm"), r.get("mem_used_MiB"), r.get("mem_total_MiB"),
                            r.get("power_W"), r.get("tempC"), r.get("pstate"),
                            r.get("clock_sm_MHz"), r.get("clock_mem_MHz")])

    # System CSV
    with out_sys.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ts","node","slurm_job_id","cpu_pct","load_1","ram_used_MiB","ram_total_MiB","swap_used_MiB","swap_total_MiB","net_bytes_sent","net_bytes_recv","disk_read_bytes","disk_write_bytes"])
        for slurm_job_id, stream in found["system"]:
            for r in samples(stream):
                w.writerow([r.get("ts"), r.get("node"), slurm_job_id, r.get("cpu_pct"), r.get("load_1"),
                            r.get("ram_used_MiB"), r.get("ram_total_MiB"),
                            r.get("swap_used_MiB"), r.get("swap_total_MiB"),
                            r.get("net_bytes_sent"), r.get("net_bytes_recv"),
                            r.get("disk_read_bytes"), r.get("disk_write_bytes")])

    print(f"Wrote:\n  {out_gpu}\n  {out_sys}")

if __name__ == "__main__":
    main()
