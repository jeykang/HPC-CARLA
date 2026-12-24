#!/usr/bin/env python3
"""Classify verification-run outcomes into infra-failure vs agent-outcome.

A verification number is only meaningful if "the agent drove badly" is separated
from "the infrastructure broke." On a degraded cluster the latter dominates, and
counting it as agent performance scores the cluster, not the agent. This module
classifies every route into one bucket and aggregates per agent over the *valid*
evaluations only, reporting infra/agent-error rates separately as system health.

Taxonomy
--------
  valid_pass   route status == 'Completed'                      -> agent metric
  valid_fail   'Failed - Agent {timed out,got blocked,...}'     -> agent metric
  agent_error  agent code/config broke (sensors invalid, setup, -> flagged
               crash, entry_status 'Rejected')                     (agent bug)
  infra_fail   no results.json; entry 'Started'/'Crashed';       -> EXCLUDED
               route 'Failed - Simulation crashed'; missing         from scoring
               route records; global_steps<=0

Data sources (per run dir <agent>/weather_N/map_NN/<route>/):
  results.json     leaderboard checkpoint: entry_status, _checkpoint.records[]
                   (status, scores), _checkpoint.progress = [done, total]
  run_summary.json fallback when results.json is absent: global_steps
                   (>0 = the agent ticked; <=0/empty = never ran = infra)

A job that ran more than once left one such directory per attempt: the latest at
that path, the others under .previous_attempts/. Each of its routes is counted
once, with the record that record_rank() prefers. Of a job that is running, or
that waits to be driven again, only the routes that have a record are counted:
the others are not lost yet.

Usage:
  python3 tools/classify_outcomes.py [--dataset DIR] [--state-root DIR] [--json OUT]
  python3 tools/classify_outcomes.py --paths results/simulation_results.2n16g.json
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter, defaultdict

try:
    from .attempt_history import epoch, queue_record, stamp, written_before_queue
    from .given_paths import state_root
except ImportError:  # direct script invocation
    from attempt_history import epoch, queue_record, stamp, written_before_queue
    from given_paths import state_root

CATEGORIES = ("valid_pass", "valid_fail", "agent_error", "infra_fail", "ran_no_metrics")

# Substrings that mark an agent *code* error (a bug in the agent), vs a driving
# failure (a valid evaluation the agent lost). Order matters: checked first.
_AGENT_ERROR_MARKERS = ("agent crashed", "sensors were invalid", "couldn't be set up",
                        "could not be set up")

# The leaderboard records a simulator/server crash as a route with status
# 'Failed - Simulation crashed'. It starts with 'Failed' like a driving failure,
# but it is the infrastructure that broke (VERIFICATION_PLAN.md, infra_fail row).
_INFRA_MARKERS = ("simulation crashed",)


def _read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def classify_route(status):
    """Classify a single leaderboard route record `status` string."""
    s = (status or "").strip()
    low = s.lower()
    if s == "Completed":
        return "valid_pass"
    if any(m in low for m in _AGENT_ERROR_MARKERS):
        return "agent_error"
    if any(m in low for m in _INFRA_MARKERS):
        return "infra_fail"
    if low.startswith("failed"):
        return "valid_fail"   # timed out / got blocked / deviated / collision / ...
    # Unknown/empty status on a recorded route — treat conservatively as infra.
    return "infra_fail"


def is_driving_outcome(status):
    """True if a route `status` is a scored driving result (the agent completed
    the route or failed it by driving), False for a simulator crash, an agent
    code/config error, or an unknown status. The failure-model tools use this to
    keep infrastructure failures out of the 'agent failed' label."""
    return classify_route(status) in ("valid_pass", "valid_fail")


def record_rank(status, age):
    """Which record of a route to keep when several attempts have one: the highest.
    `age` is larger the earlier the attempt was.

    A route that was driven comes before one that was not: a setup error or a
    simulator crash says nothing about the driving. Of the attempts that drove
    it the first counts. The one that got furthest must not be preferred: under
    a time limit that is the one that lost the least time, so with the fewest
    timed-out routes, and the agent would look better than it is. If no attempt
    drove the route, the last says what stands in the way now.
    """
    driven = is_driving_outcome(status)
    return driven, age if driven else -age


def merge_results(attempts):
    """One results.json dict from those of a job's attempts (newest first)."""
    best, total, entries = {}, 0, []
    for age, results in enumerate(attempts):
        cp = results.get("_checkpoint") or {}
        records = cp.get("records") or []
        progress = cp.get("progress") or []
        total = max(total, progress[1] if len(progress) == 2 else len(records))
        entries.append(((results.get("entry_status") or "").strip(), bool(records)))
        for record in records:
            route = record.get("route_id"), record.get("index")
            rank = record_rank(record.get("status"), age)
            if route not in best or rank > best[route][0]:
                best[route] = rank, record
    # "Rejected" speaks for every route of the job, unless another attempt got to a
    # route. One that was killed before says nothing about the agent.
    rejected = any(entry == "Rejected" for entry, _ in entries)
    accepted = [entry for entry, records in entries if entry != "Rejected" and (records or not rejected)]
    return {
        "entry_status": accepted[0] if accepted else "Rejected",
        "_checkpoint": {"progress": [len(best), total], "records": [record for _, record in best.values()]},
    }


def classify_results(results, unfinished=False):
    """Classify a parsed results.json dict.

    Returns dict: outcomes Counter, scores list (composed over valid routes),
    speeds list (game time / system time of each recorded route), entry_status,
    expected, recorded, waiting (routes without a record of a job that is
    `unfinished`).
    """
    out = Counter()
    scores, speeds = [], []
    entry = (results.get("entry_status") or "").strip()
    cp = results.get("_checkpoint", {}) or {}
    records = cp.get("records", []) or []
    progress = cp.get("progress") or []
    expected = progress[1] if len(progress) == 2 and isinstance(progress[1], int) else len(records)

    # Whole-run agent-setup rejection: no usable evaluations.
    if entry == "Rejected":
        out["agent_error"] += max(expected, 1)
        return {"outcomes": out, "scores": scores, "speeds": speeds, "entry_status": entry,
                "expected": expected, "recorded": len(records), "waiting": 0}

    for r in records:
        cat = classify_route(r.get("status"))
        out[cat] += 1
        if cat in ("valid_pass", "valid_fail"):
            sc = (r.get("scores") or {}).get("score_composed")
            if isinstance(sc, (int, float)):
                scores.append(float(sc))
        meta = r.get("meta") or {}
        simulated, taken = meta.get("duration_game") or 0, meta.get("duration_system") or 0
        if simulated > 0 and taken > 0:        # both are -1 for a route that did not start
            speeds.append(simulated / taken)

    # Routes that should have run but have no record => run was cut short (infra).
    missing = max(0, expected - len(records))
    if missing and not unfinished:
        out["infra_fail"] += missing
    return {"outcomes": out, "scores": scores, "speeds": speeds, "entry_status": entry,
            "expected": expected, "recorded": len(records), "waiting": missing if unfinished else 0}


def classify_run(attempts, unfinished=False):
    """Classify one job by the directories of its attempts (newest first),
    preferring results.json, falling back to run_summary.json (coarse
    ran-vs-infra) when the leaderboard wrote no checkpoint in any of them.
    `unfinished`: the job is running or will be driven again.
    """
    def read_all(name):
        contents = (_read_json(os.path.join(directory, name)) for directory in attempts)
        return [data for data in contents if isinstance(data, dict)]

    results = read_all("results.json")
    if results:
        info = classify_results(results[0] if len(results) == 1 else merge_results(results), unfinished)
        info["source"] = "results.json"
        return info

    # Degraded mode: no leaderboard checkpoint. Use run_summary global_steps.
    summaries = read_all("run_summary.json")
    out = Counter()
    if unfinished:
        return {"outcomes": out, "scores": [], "speeds": [], "entry_status": "unfinished",
                "expected": 1, "recorded": 0, "waiting": 1, "source": "none"}
    if not summaries:
        out["infra_fail"] += 1
        return {"outcomes": out, "scores": [], "speeds": [], "entry_status": "no_output",
                "expected": 1, "recorded": 0, "waiting": 0, "source": "none"}
    steps = [summary.get("global_steps", -1) for summary in summaries]
    if any(isinstance(gs, int) and gs > 0 for gs in steps):
        out["ran_no_metrics"] += 1            # agent ticked but no scored result
    else:
        out["infra_fail"] += 1                # never ticked => infra
    return {"outcomes": out, "scores": [], "speeds": [], "entry_status": "run_summary_only",
            "expected": 1, "recorded": 1 if out.get("ran_no_metrics") else 0,
            "waiting": 0, "source": "run_summary.json"}


def _agent_of(run_dir, dataset_root):
    rel = os.path.relpath(run_dir, dataset_root)
    parts = rel.split(os.sep)
    return parts[0] if parts and parts[0] != ".." else "unknown"


# What the latest discover_runs() call left out, for the callers' reports.
LAST_SCAN = {"campaign_id": None, "other_campaign": 0, "first_start": None, "older": 0}


def default_state_dir():
    """Where the scheduler keeps the campaign, by the same variables."""
    return os.environ.get("STATE_DIR") or os.path.join(
        os.environ.get("PROJECT_ROOT") or os.getcwd(), "collection_state")


def _written_by(manifest):
    """Which campaign's job a manifest belongs to. Job ids restart at every `reset`."""
    return manifest.get("campaign_id") or ("no campaign id", manifest.get("job_id"))


def discover_runs(dataset_root, all_campaigns=False, state_dir=None):
    """{run directory: directories of the job's attempts, newest first}.

    A bounded glob of the <agent>/weather_*/map_*/<route>/ dirs holding output
    and of the archive. An attempt moves what it finds at its path to
    .previous_attempts/<its attempt id>/<that path>.

    The dataset tree outlives a queue `reset`, so it can hold directories that
    the current campaign never wrote: an earlier campaign's runs, a smoke run.
    `reset` stamps a campaign id on the queue and on every manifest written
    after it. When the queue has one, only directories whose manifest carries
    the same id are returned. A queue built before the id existed is judged by
    time: directories whose output was written before its first attempt on
    record are left out (attempt_history.written_before_queue). With
    `all_campaigns=True`, and when no queue is found, every run directory is
    returned, with the attempts of the campaign that ran the job last.

    `state_dir` holds the campaign's job_queue.json: the current one unless it
    is given, for example one that `reset` put away under previous_queues/.
    """
    found, skipped, older = defaultdict(list), 0, 0
    queue_path = os.path.join(state_dir or default_state_dir(), "job_queue.json")
    queue = _read_json(queue_path)
    LAST_SCAN["no_queue"] = None if queue is not None or all_campaigns else queue_path
    queue = queue or {}
    jobs = queue.get("jobs", []) if isinstance(queue, dict) else queue
    campaign = None
    if isinstance(queue, dict) and not all_campaigns:
        campaign = queue.get("campaign_id") or None
    jobs = [job for job in jobs if isinstance(job, dict)]
    live = {job.get("attempt_id") for job in jobs if job.get("status") == "running"}
    unfinished = {job.get(key) for job in jobs if job.get("status") in ("running", "pending")
                  for key in ("attempt_id", "previous_attempt_id")} - {None}
    record = None if all_campaigns or campaign else queue_record(queue_path)

    for archived in (False, True):
        root = os.path.join(dataset_root, ".previous_attempts", "*") if archived else dataset_root
        for directory in glob.glob(os.path.join(root, "*", "weather_*", "map_*", "*")):
            files = [path for path in (os.path.join(directory, name) for name in (
                "results.json", "run_summary.json", "manifest.json")) if os.path.exists(path)]
            if not files:
                continue
            manifest = _read_json(os.path.join(directory, "manifest.json"))
            manifest = manifest if isinstance(manifest, dict) else {}
            only_manifest = files[0].endswith("manifest.json")
            if campaign and manifest.get("campaign_id") != campaign:
                skipped += not archived
                continue
            if written_before_queue(record, manifest, None if only_manifest else files[0]) is not None:
                older += not archived
                continue
            if only_manifest and manifest.get("attempt_id") and manifest["attempt_id"] in live:
                continue     # just started: nothing to report yet
            run_dir = os.path.join(dataset_root, *directory.split(os.sep)[-4:])
            newest_first = (archived, -(epoch(manifest.get("created_at")) or 0.0))
            found[run_dir].append((newest_first, directory, manifest))
    LAST_SCAN.update(campaign_id=campaign, other_campaign=skipped, older=older,
                     first_start=record.first_start if record is not None else None)

    runs = {}
    for run_dir in sorted(found):
        attempts = sorted(found[run_dir], key=lambda attempt: attempt[:2])
        latest = next((_written_by(manifest) for _, _, manifest in attempts if manifest), None)
        runs[run_dir] = [directory for _, directory, manifest in attempts
                         if not manifest or _written_by(manifest) == latest]
    LAST_SCAN["unfinished"] = {run_dir for run_dir, attempts in found.items()
                               if any(manifest.get("attempt_id") in unfinished for _, _, manifest in attempts)}
    LAST_SCAN["waiting"] = 0
    return runs


def classified_runs(dataset_root, all_campaigns=False, state_dir=None):
    """(run directory, its classify_run() result) of every job discover_runs() finds."""
    for run_dir, attempts in discover_runs(dataset_root, all_campaigns, state_dir).items():
        info = classify_run(attempts, unfinished=run_dir in LAST_SCAN["unfinished"])
        LAST_SCAN["waiting"] += info["waiting"]
        yield run_dir, info


def campaign_note():
    """What the latest scan left out, one line each, or ''."""
    notes = []
    if LAST_SCAN.get("no_queue"):
        notes.append(f"NOTE: there is no {LAST_SCAN['no_queue']}, so the output of every campaign under the "
                     f"dataset root was counted. Name the campaign's state directory with --state-root.")
    if LAST_SCAN.get("waiting"):
        jobs = len(LAST_SCAN["unfinished"])
        notes.append(f"NOTE: {jobs} job{' is' if jobs == 1 else 's are'} running or will be driven again. Their "
                     f"routes without a record ({LAST_SCAN['waiting']}) were not counted.")
    if LAST_SCAN["other_campaign"] or LAST_SCAN["older"]:
        notes.append(_left_out_note())
    return "\n".join(notes)


def _left_out_note():
    count = LAST_SCAN["other_campaign"] or LAST_SCAN["older"]
    if LAST_SCAN["other_campaign"]:
        reason = f"not written by the current campaign ({LAST_SCAN['campaign_id']}, from job_queue.json)"
    else:
        reason = (f"their output was written before this queue's first attempt on record "
                  f"({stamp(LAST_SCAN['first_start'])}; job_queue.json has no campaign id, so time decides)")
    return (f"NOTE: {count} run director{'y' if count == 1 else 'ies'} under the dataset root "
            f"were left out: {reason}. Pass --all-campaigns to count everything.")


def aggregate(dataset_root, all_campaigns=False, state_dir=None):
    """Classify every run dir under dataset_root; return per-agent aggregates."""
    per_agent = defaultdict(lambda: {"outcomes": Counter(), "scores": [], "runs": 0})
    for run_dir, info in classified_runs(dataset_root, all_campaigns, state_dir):
        agent = _agent_of(run_dir, dataset_root)
        per_agent[agent]["outcomes"] += info["outcomes"]
        per_agent[agent]["scores"].extend(info["scores"])
        per_agent[agent]["runs"] += 1
    return per_agent


def _fmt_agent(agent, agg):
    o = agg["outcomes"]
    vp, vf = o.get("valid_pass", 0), o.get("valid_fail", 0)
    valid = vp + vf
    ae, inf, rnm = o.get("agent_error", 0), o.get("infra_fail", 0), o.get("ran_no_metrics", 0)
    total = valid + ae + inf + rnm
    pass_rate = (100.0 * vp / valid) if valid else float("nan")
    mean_score = (sum(agg["scores"]) / len(agg["scores"])) if agg["scores"] else float("nan")
    return (f"{agent:<12} runs={agg['runs']:<4} routes={total:<5} "
            f"valid={valid:<4} pass={vp:<4} fail={vf:<4} "
            f"pass%={pass_rate:6.1f}  meanScore={mean_score:6.1f}  "
            f"| agent_err={ae:<3} infra={inf:<4} ran_no_metrics={rnm:<4}")


def print_report(per_agent):
    print("=" * 110)
    print("VERIFICATION OUTCOMES  (agent metrics computed over VALID evals only; "
          "infra/ran_no_metrics excluded)")
    print("=" * 110)
    for agent in sorted(per_agent):
        print(_fmt_agent(agent, per_agent[agent]))
    # System-health rollup
    allo = Counter()
    for agg in per_agent.values():
        allo += agg["outcomes"]
    tot = sum(allo.values()) or 1
    print("-" * 110)
    print("System health (all agents): " + ", ".join(
        f"{k}={allo.get(k,0)} ({100*allo.get(k,0)//tot}%)" for k in CATEGORIES))
    print("=" * 110)
    print("NOTE: ran_no_metrics = agent ticked but the leaderboard wrote no scored "
          "results.json (pre---checkpoint-fix runs). Future runs classify fully.")


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=os.environ.get("DATASET_DIR", "dataset"),
                    help="dataset root to scan (default: $DATASET_DIR or ./dataset)")
    ap.add_argument("--state-root", type=state_root,
                    help="directory of the campaign's job_queue.json (default: $STATE_DIR or ./collection_state)")
    ap.add_argument("--paths", nargs="+", help="classify specific results.json files instead")
    ap.add_argument("--json", help="write the per-agent summary as JSON to this path")
    ap.add_argument("--all-campaigns", action="store_true",
                    help="count every run directory under the dataset root, not only those "
                         "written by the current campaign (the one job_queue.json describes)")
    args = ap.parse_args(argv)

    if args.paths:
        # Ad-hoc: classify explicit results.json files (e.g. results/ archives).
        unreadable = 0
        for p in args.paths:
            r = _read_json(p)
            if r is None:
                print(f"{p}: unreadable")
                unreadable += 1
                continue
            info = classify_results(r)
            o = info["outcomes"]
            print(f"{p}: entry={info['entry_status']!r} expected={info['expected']} "
                  f"recorded={info['recorded']} -> " +
                  ", ".join(f"{k}={o.get(k,0)}" for k in CATEGORIES if o.get(k)))
        return 1 if unreadable else 0

    per_agent = aggregate(args.dataset, args.all_campaigns, args.state_root)
    if per_agent:
        print_report(per_agent)
    else:
        print(f"No run output found under {args.dataset}")
    if campaign_note():
        print(campaign_note())
    if args.json and per_agent:
        serial = {a: {"outcomes": dict(v["outcomes"]), "runs": v["runs"],
                      "n_scores": len(v["scores"]),
                      "mean_score": (sum(v["scores"]) / len(v["scores"])) if v["scores"] else None}
                  for a, v in per_agent.items()}
        with open(args.json, "w") as f:
            json.dump(serial, f, indent=2)
        print(f"\nWrote {args.json}")
    return 0 if per_agent else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
