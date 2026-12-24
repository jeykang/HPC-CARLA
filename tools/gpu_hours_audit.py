#!/usr/bin/env python3
"""
gpu_hours_audit.py — reconcile the GPU-hours / job-count numbers for Fig 4 / §7.

Resolves a cross-caption arithmetic trap: three different "job" units were being
conflated (queue size vs jobs-executed; failed-only `duration` vs full-span
wall-clock). This recomputes every number from the raw queue state with explicit
definitions, so a caption can cite a defensible figure.

Stdlib only. Run against the original-campaign backup (default) or any queue state:
  python3 tools/gpu_hours_audit.py --queue collection_state/job_queue.json
The attempts before the last one of each job come from the completed_jobs file beside the queue.
"""
import argparse, collections, json, os, statistics, sys
from datetime import datetime
try:
    from .attempt_history import archive_of, attempt_key
    from .given_paths import file
except ImportError:
    from attempt_history import archive_of, attempt_key
    from given_paths import file

def _load(p):
    d = json.load(open(p))
    return d["jobs"] if isinstance(d, dict) and "jobs" in d else d


def _parse(s):
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")) if s else None
    except (ValueError, AttributeError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", default="collection_state/job_queue.prezerowsmoke_20260715.json")
    ap.add_argument("--completed", type=file, help="the campaign's finished attempts (default: completed_jobs.json "
                    "beside job_queue.json, completed_jobs.<tag>.json beside job_queue.<tag>.json)")
    ap.add_argument("--boots", type=int, help="Observed successful boots for the supplied campaign")
    ap.add_argument("--time-limit", type=int, default=int(os.environ.get("JOB_TIMEOUT_SEC") or 3600), metavar="SECONDS",
                    help="time limit of the attempts that have none on record (default: $JOB_TIMEOUT_SEC or 3600)")
    a = ap.parse_args()
    if a.boots is not None and a.boots < 0:
        ap.error("--boots must be nonnegative")

    if not os.path.exists(a.queue):
        ap.error("%s does not exist: name the campaign's job_queue.json with --queue" % a.queue)

    q = _load(a.queue)
    byid = {attempt_key(j): j for j in q}
    completed = a.completed or archive_of(a.queue)
    if os.path.exists(completed):
        for j in _load(completed):
            byid[attempt_key(j)] = j
    else:
        print("NOTE: there is no %s: of each job only the last attempt is counted" % completed, file=sys.stderr)
    allj = list(byid.values())

    status = collections.Counter(j["status"] for j in q)
    term = [j for j in allj if j.get("status") in ("completed", "failed")]

    print("QUEUE: total=%d  %s" % (len(q), dict(status)))
    print("ATTEMPTS EXECUTED (terminal) = %d ; running = %d ; pending = %d"
          % (len(term), status.get("running", 0), status.get("pending", 0)))

    # duration field (in July 2026 the failed jobs had it and the completed ones did not)
    durs = [j["duration"] for j in term if isinstance(j.get("duration"), (int, float))]
    if durs:
        print("\n'duration' field: present on %d/%d terminal attempts, "
              "mean=%.0fs median=%.0fs" % (len(durs), len(term),
                                           statistics.mean(durs), statistics.median(durs)))

    # DEFENSIBLE active compute: per attempt = min(duration or span, time limit)
    comp, died, limits = [], [], []
    for j in term:
        d, limit = j.get("duration"), j.get("timeout_sec") or a.time_limit
        s, e, seen = (_parse(j.get(key)) for key in ("start_time", "end_time", "reclaimed_at"))
        limits.append(limit)
        if isinstance(d, (int, float)):
            comp.append(min(d, limit))
        elif s and e and e > s:
            comp.append(min((e - s).total_seconds(), limit))
        elif s and seen and seen > s:
            died.append(min((seen - s).total_seconds(), limit))
    print("\n>>> ACTIVE GPU-COMPUTE = %.1f GPU-h  (sum of observed attempt walltimes capped at %s; "
          "mean %.2f h/attempt over %d timed attempts; ceiling %.0f h)"
          % (sum(comp) / 3600, " or ".join("%.3gh" % (limit / 3600) for limit in sorted(set(limits))) or "their limit",
             (statistics.mean(comp) if comp else 0) / 3600, len(comp), sum(limits) / 3600))
    if died:
        print("    and at most %.1f GPU-h more in %d attempts whose worker died, so that their end is not known"
              % (sum(died) / 3600, len(died)))

    # raw spans (the ~1006 occupancy proxy) + campaign wall-clock
    spans = []
    st, en = [], []
    for j in term:
        s, e = _parse(j.get("start_time")), _parse(j.get("end_time"))
        if s and e and e > s:
            spans.append((e - s).total_seconds())
            st.append(s); en.append(e)
    if spans:
        print("Σ raw (start->end) spans = %.1f GPU-h  (occupancy proxy; mean %.2fh median %.2fh; "
              "includes outage idle)" % (sum(spans) / 3600, statistics.mean(spans) / 3600,
                                         statistics.median(spans) / 3600))
    if st:
        span_h = (max(en) - min(st)).total_seconds() / 3600
        print("Campaign wall-clock span = %.1f h (%s -> %s)" % (span_h, min(st).date(), max(en).date()))

    # persistence savings (needs a measured boot count M; pass via --boots if known)
    if a.boots is None or not term or not q:
        return
    M = a.boots
    N = len(term) + status.get("running", 0)
    print("\nPersistence (measured, M=%d boots, N=%d executed): eliminated %.1f%% of per-job boots, "
          "estimated savings %.1f GPU-h at 120s/boot" % (M, N, 100 * (N - M) / N, (N - M) * 120 / 3600))
    print("  full-sweep PROJECTION (N=queue %d): %.1f%% / %.1f GPU-h  <- label as projected"
          % (len(q), 100 * (len(q) - M) / len(q), (len(q) - M) * 120 / 3600))


if __name__ == "__main__":
    main()
