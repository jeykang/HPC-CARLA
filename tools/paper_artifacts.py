#!/usr/bin/env python3
"""Generate the paper's data tables from existing run output — one command.

Emits CSV tables into an output dir, using only the stdlib, so it runs anywhere,
including the login node. It reuses the verification tooling (classify_outcomes /
verification_report) plus the GPU metrics and completed_jobs.json.

Every table is about one campaign, the one whose job_queue.json is in --state-root:
the current one, or one that `reset` put away under previous_queues/.

Figures are NOT rendered here: matplotlib isn't available on the login node. Plot the
CSVs with any tool. (`genfig.py` draws its own figures from the campaign's files.)

Usage:
  python3 tools/paper_artifacts.py [--dataset dataset] [--state-root collection_state]
                                   [--outdir paper_artifacts]
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import classify_outcomes as co          # noqa: E402
import verification_report as vr         # noqa: E402
from attempt_history import CLOCK_SLACK_SEC, epoch, queue_record  # noqa: E402
from metrics_streams import samples, streams  # noqa: E402

CATS = ("valid_pass", "valid_fail", "agent_error", "infra_fail", "ran_no_metrics")


def _pctiles(vals, ps=(0, 10, 50, 90, 100)):
    vals = sorted(vals)
    if not vals:
        return {p: None for p in ps}
    n = len(vals)
    return {p: vals[min(n - 1, int(p / 100 * n))] for p in ps}


def _write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ---- tables -----------------------------------------------------------------
def t_outcomes(rows, outdir):
    """Outcome taxonomy per agent (feeds the failure-taxonomy figure)."""
    by_agent = vr.group(rows, "agent")
    out = []
    for a in sorted(by_agent):
        s = by_agent[a]
        out.append([a, s["total"], s["valid_pass"], s["valid_fail"],
                    s["agent_error"], s["infra_fail"], s["ran_no_metrics"]])
    _write_csv(os.path.join(outdir, "outcomes_by_agent.csv"),
               ["agent", "total", "valid_pass", "valid_fail", "agent_error",
                "infra_fail", "ran_no_metrics"], out)
    return len(out)


def t_agent_comparison(rows, outdir):
    """Per-agent headline + per-dimension comparison (feeds the results table)."""
    def emit(name, *keys):
        g = vr.group(rows, *keys)
        hdr = list(keys) + ["total", "valid", "pass_rate", "mean_score",
                            "agent_error", "infra_fail", "ran_no_metrics"]
        body = []
        for k in sorted(g):
            s = g[k]
            kk = list(k) if isinstance(k, tuple) else [k]
            body.append(kk + [s["total"], s["valid"],
                              "" if s["pass_rate"] is None else round(s["pass_rate"], 4),
                              "" if s["mean_score"] is None else round(s["mean_score"], 3),
                              s["agent_error"], s["infra_fail"], s["ran_no_metrics"]])
        _write_csv(os.path.join(outdir, name), hdr, body)
    emit("agent_headline.csv", "agent")
    emit("agent_by_town.csv", "agent", "town")
    emit("agent_by_weather.csv", "agent", "weather")
    emit("agent_by_daynight.csv", "agent", "weather_bucket")
    emit("agent_by_routetype.csv", "agent", "route_type")


def t_sim_ratio(rows, outdir):
    """Simulation speed (game time / system time) of the recorded routes (feeds the
    throughput figure). The evaluator prints the same numbers to the worker logs, where
    those of all campaigns stand together: tools/parse_sim_ratio.py reads them there."""
    by_agent = defaultdict(list)
    for row in rows:
        by_agent[row["agent"]].extend(round(speed, 3) for speed in row["speeds"])
    allv = [speed for speeds in by_agent.values() for speed in speeds]

    def summary(v):
        p = _pctiles(v)
        return [len(v), round(sum(v) / len(v), 4), p[0], p[10], p[50], p[90], p[100]]
    _write_csv(os.path.join(outdir, "sim_ratio_by_agent.csv"),
               ["agent", "n", "mean", "min", "p10", "p50", "p90", "max"],
               [[agent] + summary(by_agent[agent]) for agent in sorted(by_agent) if by_agent[agent]])
    if allv:
        _write_csv(os.path.join(outdir, "sim_ratio_overall.csv"),
                   ["n", "mean", "min", "p10", "p50", "p90", "max"], [summary(allv)])
    # raw values for histogram rendering
    _write_csv(os.path.join(outdir, "sim_ratio_values.csv"), ["agent", "ratio"],
               [[agent, v] for agent in sorted(by_agent) for v in by_agent[agent]])
    return len(allv)


def t_gpu_util(state_root, outdir, all_campaigns=False):
    """GPU utilization / memory / power distribution while the campaign ran (feeds the utilization figure)."""
    state_root = Path(state_root).resolve()
    record = queue_record(state_root / "job_queue.json")
    first, last = float("-inf"), float("inf")
    if not all_campaigns:
        first = record.first_start - CLOCK_SLACK_SEC if record.first_start is not None else first
        last = record.last_end + CLOCK_SLACK_SEC if record.last_end is not None else last
    if state_root.parent.name == "previous_queues":     # `reset` moves the queue, not the metrics
        state_root = state_root.parent.parent
    fields = ("util_sm", "tempC", "power_W")
    acc = {k: [] for k in fields}
    mem_pct = []
    n = 0
    for _, stream in streams(state_root, "gpu"):
        for d in samples(stream):
            taken = epoch(d.get("ts"))
            if taken is None or not first <= taken <= last:
                continue
            n += 1
            for k in fields:
                if isinstance(d.get(k), (int, float)):
                    acc[k].append(float(d[k]))
            if d.get("mem_total_MiB") and d.get("mem_used_MiB") is not None:
                mem_pct.append(100.0 * d["mem_used_MiB"] / d["mem_total_MiB"])
    rows = []
    for k, vals in list(acc.items()) + [("mem_pct", mem_pct)]:
        if vals:
            p = _pctiles(vals)
            rows.append([k, len(vals), round(sum(vals) / len(vals), 2),
                         p[0], p[10], p[50], p[90], p[100]])
    _write_csv(os.path.join(outdir, "gpu_util_summary.csv"),
               ["metric", "n", "mean", "min", "p10", "p50", "p90", "max"], rows)
    return n


def t_job_durations(state_root, outdir):
    """Job-duration distribution + runaway concentration (feeds the duration figure)."""
    path = os.path.join(state_root, "completed_jobs.json")
    try:
        jobs = json.load(open(path)).get("jobs", [])
    except Exception:
        jobs = []
    durs = sorted((j.get("duration") or 0) for j in jobs if j.get("duration"))
    if not durs:
        _write_csv(os.path.join(outdir, "job_durations.csv"), ["note"], [["no durations"]])
        return 0
    total = sum(durs)
    # concentration: share of compute in the top-k longest jobs
    desc = sorted(durs, reverse=True)
    conc = []
    for k in (1, 5, 10, 20, 50):
        if k <= len(desc):
            conc.append([k, round(100.0 * sum(desc[:k]) / total, 1)])
    _write_csv(os.path.join(outdir, "job_duration_concentration.csv"),
               ["top_k_jobs", "pct_of_total_compute"], conc)
    _write_csv(os.path.join(outdir, "job_duration_values.csv"), ["seconds"], [[d] for d in durs])
    return len(durs)


def _write_index(outdir, summary):
    lines = ["# Paper artifacts (data tables)\n",
             "Generated by `tools/paper_artifacts.py` from the output of one campaign.\n",
             "| file | feeds figure/table |", "|---|---|",
             "| outcomes_by_agent.csv | failure taxonomy (infra vs agent) |",
             "| agent_headline.csv / agent_by_*.csv | agent comparison table + per-dimension figures |",
             "| sim_ratio_*.csv | simulation speed (game time / system time) distribution |",
             "| gpu_util_summary.csv | GPU utilization / mem / power |",
             "| job_duration_*.csv | job-duration distribution + runaway concentration |", ""]
    lines.append("## Counts at generation\n")
    for k, v in summary.items():
        lines.append(f"- {k}: {v}")
    with open(os.path.join(outdir, "INDEX.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=os.environ.get("DATASET_DIR", "dataset"))
    ap.add_argument("--state-root", default=co.default_state_dir(),
                    help="directory of the campaign's job_queue.json (default: $STATE_DIR or ./collection_state)")
    ap.add_argument("--outdir", default="paper_artifacts")
    ap.add_argument("--all-campaigns", action="store_true",
                    help="include run directories that the current campaign did not write")
    args = ap.parse_args(argv)

    rows = vr.collect_rows(args.dataset, args.all_campaigns, args.state_root)
    if co.campaign_note():
        print(co.campaign_note(), file=sys.stderr)
    if not rows:
        print(f"No run output of this campaign under {args.dataset}", file=sys.stderr)
        return 1
    os.makedirs(args.outdir, exist_ok=True)
    # Not every campaign has these, and those of an earlier one must not stay beside its tables.
    for name in ("sim_ratio_overall.csv", "job_durations.csv", "job_duration_values.csv", "job_duration_concentration.csv"):
        Path(args.outdir, name).unlink(missing_ok=True)
    summary = {}
    summary["run_dirs"] = len(rows)
    t_outcomes(rows, args.outdir)
    t_agent_comparison(rows, args.outdir)
    summary["sim_ratio_routes"] = t_sim_ratio(rows, args.outdir)
    summary["gpu_samples"] = t_gpu_util(args.state_root, args.outdir, args.all_campaigns)
    summary["jobs_with_duration"] = t_job_durations(args.state_root, args.outdir)
    _write_index(args.outdir, summary)

    print(f"Wrote tables to {args.outdir}/  (run_dirs={summary['run_dirs']}, "
          f"sim_ratio_routes={summary['sim_ratio_routes']}, "
          f"gpu_samples={summary['gpu_samples']}, "
          f"jobs_with_duration={summary['jobs_with_duration']})")
    print(f"See {args.outdir}/INDEX.md.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
