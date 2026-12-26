#!/usr/bin/env python3
"""Per-route results harvester for the CARLA continuous-collection project.

WHY THIS EXISTS
---------------
Each collection *job* runs a whole route FILE — a suite of 9-442 short
point-to-point routes — through the leaderboard's ``RouteIndexer``, which
checkpoints **per route** into a ``results.json``. The job queue only records a
*file-level* aggregate score, and only when the whole file finishes. On the slow
A100 most files never finish (server segfault / timeout after a handful of
routes), so the queue's file-level metric is missing for the majority of work.

**But every completed route's score is already in the per-job ``results.json``.**
So the real, complete metric set is *per route* inside those checkpoint files —
including inside the checkpoints of jobs the queue marked ``failed``. This tool
harvests that per-route data. That is what makes the collected data usable for
the paper even though very few whole *files* complete.

WHERE THE DATA LIVES
--------------------
Each job writes ``save_path/results.json`` where (mirrored verbatim from
``manage_continuous.py`` ~L1299-1304 and the sibling builder ~L465-468)::

    save_path = <dataset>/<agent>/weather_<int(weather)>/map_<int(town):02d>/<Path(route).stem>
    checkpoint = save_path/results.json

(a job carrying a ``repeat`` index — the repeat-variance study — gets
``_rep<NN>`` appended to ``save_path``, one directory per repeat).

We enumerate the expected paths from the job records (NOT by walking the huge
``dataset/`` tree). Attempted jobs are read from two state files:

  * ``job_queue.json``       — the live queue: each job's current status.
  * ``completed_jobs.json``  — the archive (sibling of the queue file): one entry
    per finished ATTEMPT, appended in order, so a retried job appears more than
    once. It is needed for jobs whose queue record is no longer finished — a
    failed job that ``retry`` reset to ``pending`` still has its per-route data
    on disk, and only the archive remembers that it ran.

Rows carry the status of the latest finished attempt. A retry archives the previous
directory and starts a fresh one. For jobs with attempt IDs the harvester also
follows the retry archive chain and checks each manifest. Checkpoints from
running or reclaimed jobs are included as soon as the evaluator saves them.

RESULTS.JSON FORMAT (confirmed against real files on 2026-07-07)
---------------------------------------------------------------
Inspected e.g. ``dataset/tcp/weather_20/map_02/routes_town02_tiny/results.json``
(a queue-``failed`` job: progress [5,129] yet 5 real per-route records)::

    {"_checkpoint": {"progress": [done,total],
                     "global_record": {...},
                     "records": [ {"index": 0,
                                   "route_id": "RouteScenario_0",
                                   "status": "Completed" | "Failed - Agent timed out" | ...,
                                   "scores": {"score_composed", "score_route", "score_penalty"},
                                   "infractions": {"collisions_vehicle": [...],
                                                   "collisions_pedestrian": [...],
                                                   "collisions_layout": [...],
                                                   "red_light": [...], "route_dev": [...],
                                                   "outside_route_lanes": [...],
                                                   "stop_infraction": [...], "route_timeout": [...],
                                                   "vehicle_blocked": [...]},   # each a LIST of events
                                   "meta": {"duration_game","duration_system","route_length"}},
                                 ... ]},
     "entry_status": ..., "eligible": ..., "labels": [...], "sensors": [...], "values": [...]}

Robust: stdlib-only (pandas/numpy optional, not required); skips
missing/partial/corrupt ``results.json`` with counters; never crashes on empty
input.

OUTPUT FROM BEFORE THE QUEUE
----------------------------
``reset`` restarts job ids at 0 and keeps the dataset tree, so a path can hold
what an earlier queue wrote. Only this queue's own output is harvested:

  * a queue with a campaign id (stamped by ``reset`` on the queue and on every
    manifest) is matched by that id;
  * a queue without one is judged by time. Output written before the queue's
    first attempt on record is left out: a manifest's ``created_at`` where each
    attempt had its own directory (manifests with an ``attempt_id``), otherwise
    the modification time of ``results.json`` itself, because the code of that
    period rewrote the manifest of a reused directory before the evaluator
    replaced the checkpoint.

The summary says how many files and records that was. ``--all-campaigns``
harvests them too. File times do not survive a copy that resets them: the
summary counts result files newer than the attempt on record for them.

Usage:
  python3 tools/harvest_results.py [--queue collection_state/job_queue.json]
                                   [--out-dir paper_artifacts]
                                   [--dataset-dir dataset]
                                   [--all-campaigns]
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

# Stdlib-only by design: the harvest is small and the CSV writer is
# deterministic, so numpy/pandas are neither imported nor required.

# Sibling module: weather-preset -> physical-axis decomposition (illum/precip/fog),
# so illumination can be analysed apart from precipitation/fog downstream.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import weather_axes  # noqa: E402
from attempt_history import CLOCK_SLACK_SEC, archive_of, epoch, queue_record, stamp, written_before_queue  # noqa: E402
from classify_outcomes import record_rank  # noqa: E402
from given_paths import directory  # noqa: E402
from route_geometry import geometry_ids


# =============================================================================
# Path construction — REPLICATED from manage_continuous.py so a harvested path
# is byte-for-byte the checkpoint the worker wrote.
#   _label_weather / _label_map : manage_continuous.py ~ L435-441 (and L1286-1294)
#   save_path / results.json    : manage_continuous.py ~ L465-468, L1300-1304
# =============================================================================
def _label_weather(idx):
    try:
        return f"weather_{int(idx)}"
    except Exception:
        return f"weather_{idx}"


def _label_map(tn):
    try:
        return f"map_{int(tn):02d}"
    except Exception:
        return f"map_{tn or 'unknown'}"


def results_path_for(dataset_dir, job):
    """Expected results.json path for a job dict (agent/weather/town/route)."""
    route_stem = Path(str(job.get("route", ""))).stem
    save_path = os.path.join(
        str(dataset_dir),
        str(job.get("agent", "")),
        _label_weather(job.get("weather", 0)),
        _label_map(job.get("town", "")),
        route_stem,
    )
    # Repeat-variance jobs: manage_continuous.run_next_job suffixes the dir so
    # seeded repeats of one (agent, route, weather) do not overwrite each other.
    if job.get("repeat") is not None:
        try:
            save_path = "%s_rep%02d" % (save_path, int(job["repeat"]))
        except (TypeError, ValueError):
            pass
    return os.path.join(save_path, "results.json")


# =============================================================================
# One reference per attempted job, with its known execution identities.
# =============================================================================
FINISHED = ("completed", "failed")


def _load_jobs(path):
    """Return the list of job dicts from a state file, or [] on any problem."""
    try:
        with open(path) as f:
            data = json.load(f)
    except Exception:
        return []
    jobs = data.get("jobs", data) if isinstance(data, dict) else data
    return jobs if isinstance(jobs, list) else []


class Jobs(list):
    """Attempted jobs, with what their queue has on record about its own attempts."""
    record = None


def load_finished_jobs(queue_path):
    """Return attempted jobs and label retries by their latest terminal state.
    First attempts can have saved episodes while still running or reclaimed.

    * The archive is append-only, one entry per finished attempt in time order,
      so for a job that was retried the LAST entry is the current one.
    * A queue record that is itself finished is the live state and takes
      precedence. (The two agree whenever both exist; the queue can be ahead
      for a job recovered by `reclaim`.)
    * A job whose queue record is pending/running again (reset by `retry`) is
      taken from the archive.
    * Each job also carries ``last_attempt_without_id``: its last finished
      attempt from before attempts had ids, or None. A result file of that time
      is that attempt's work, whatever the job has done since.
    """
    queue_path = Path(queue_path)
    completed_path = archive_of(queue_path)

    by_id = {}
    attempts_by_job = {}
    last_without_attempt_id = {}   # job id -> its last finished attempt from before attempts had ids
    without_id = []
    for src in (completed_path, queue_path):      # archive first, queue overrides
        for job in _load_jobs(src):
            if job.get("status") not in FINISHED:
                if src != queue_path or not job.get("attempt_id"):
                    continue
                if job.get("id") in by_id:
                    job = dict(job, status=by_id[job["id"]]["status"])
            jid = job.get("id")
            if jid is None:
                without_id.append(job)
            else:
                known = attempts_by_job.setdefault(jid, [])
                for value in (job.get("previous_attempt_id"), job.get("attempt_id")):
                    if value and value not in known:
                        known.append(value)
                if not job.get("attempt_id"):
                    last_without_attempt_id[jid] = job
                by_id[jid] = dict(job, known_attempts=known)
    for jid, job in by_id.items():
        job["last_attempt_without_id"] = last_without_attempt_id.get(jid)
    jobs = Jobs(list(by_id.values()) + without_id)
    jobs.record = queue_record(queue_path)
    # A queue with a finished attempt that has no id was built before attempts had them.
    jobs.before_attempt_ids = bool(last_without_attempt_id)
    return jobs


# =============================================================================
# Record extraction
# =============================================================================
# Curated "key" infractions surfaced as their own columns. Each results.json
# infraction value is a LIST of event descriptors, so the count is its length.
INFRACTION_COLUMNS = [
    ("collisions_vehicle", "infr_collisions_vehicle"),
    ("collisions_pedestrian", "infr_collisions_pedestrian"),
    ("collisions_layout", "infr_collisions_layout"),
    ("red_light", "infr_red_light"),
    ("outside_route_lanes", "infr_outside_route_lanes"),
    ("route_dev", "infr_route_dev"),
]

# Physical weather axes (tools/weather_axes.py) — let illumination be analysed
# separately from precipitation/fog, which the single 0-20 ordinal fuses together.
WEATHER_AXIS_COLUMNS = ["weather_name", "time_of_day", "sun_altitude",
                        "illum_dark", "precip", "road_water", "cloud", "fog"]

FIELDS = [
    "agent", "route_file", "town", "weather",
] + WEATHER_AXIS_COLUMNS + [
    "route_id", "route_index", "route_geometry_id", "attempt_id",
    "score_composed", "score_route", "score_penalty", "status",
] + [col for _, col in INFRACTION_COLUMNS] + [
    "route_length", "job_status", "job_id", "seed",
]


def _infraction_count(val):
    """Count events for one infraction key (value is normally a list)."""
    if isinstance(val, list):
        return len(val)
    if isinstance(val, (int, float)):
        return int(val)
    return 0


def _num(x):
    """Coerce to float, else None (so empty/garbage never crashes stats)."""
    try:
        if x is None:
            return None
        return float(x)
    except (TypeError, ValueError):
        return None


def _weather_cols(weather):
    """Physical-axis decomposition columns for a weather preset index. Blank
    cells for an out-of-range / non-int index (never crashes)."""
    try:
        return weather_axes.axis_row(int(weather))
    except Exception:
        return {c: "" for c in WEATHER_AXIS_COLUMNS}


def rows_from_checkpoint(data, job):
    """Yield one flat row dict per record in a parsed results.json.

    Returns (rows, n_records). ``rows`` is empty if the file has no records.
    """
    cp = data.get("_checkpoint") if isinstance(data, dict) else None
    if not isinstance(cp, dict):
        return [], 0
    records = cp.get("records")
    if not isinstance(records, list):
        return [], 0

    rows = []
    for rec in records:
        if not isinstance(rec, dict):
            continue
        scores = rec.get("scores") or {}
        infr = rec.get("infractions") or {}
        meta = rec.get("meta") or {}
        row = {
            "agent": job.get("agent", ""),
            "route_file": job.get("route", ""),
            "town": job.get("town", ""),
            "weather": job.get("weather", ""),
            "route_id": rec.get("route_id"),
            "route_index": rec.get("index"),
            "score_composed": _num(scores.get("score_composed")),
            "score_route": _num(scores.get("score_route")),
            "score_penalty": _num(scores.get("score_penalty")),
            "status": rec.get("status"),
            "route_length": _num(meta.get("route_length")),
            "job_status": job.get("status"),
            "job_id": job.get("id"),
            # harvest() also checks the manifest from this attempt.
            "seed": job.get("effective_seed", job.get("seed")),
        }
        for key, col in INFRACTION_COLUMNS:
            row[col] = _infraction_count(infr.get(key))
        rows.append(row)
    return rows, len(records)


# =============================================================================
# Harvest driver
# =============================================================================
class Counters:
    def __init__(self):
        self.jobs_finished = 0        # finished jobs enumerated
        self.paths_expected = 0       # unique results.json paths
        self.files_found = 0
        self.files_missing = 0        # path does not exist
        self.files_corrupt = 0        # unreadable / bad JSON / no _checkpoint
        self.files_empty = 0          # valid but zero records
        self.attempt_mismatches = 0  # job references to another attempt
        self.paths_taken = 0         # result paths that now hold output of an attempt not on this queue's record
        self.paths_taken_found = 0   # of those, how many of the queue's own were found where they were moved
        self.other_campaign = 0      # archived output left by an earlier campaign
        # For a queue without a campaign id (see harvest()):
        self.queue_campaign = None    # the queue's campaign id, when it has one
        self.queue_first_start = None  # its first attempt on record, seconds since 1970
        self.older_sources = 0        # result files written before that
        self.older_records = 0        # route records in them
        self.older_span = None        # (oldest, newest) time written among them
        self.after_record = 0         # files written after their attempt on record ended
        self.outlasting = 0           # files holding more driving than that attempt lasted
        self.outlasting_records = 0   # route records in them
        self.outlasting_older = 0     # of those files, how many are also older than the queue
        self.in_doubt = []            # one row per file counted above (DOUBT_FIELDS)
        self.all_campaigns = False    # earlier output was kept instead of left out
        self.records_seen = 0         # records before dedupe
        self.dupes_dropped = 0        # records dropped by resume dedupe


DOUBT_FIELDS = ["result_file", "job_id", "records", "harvested", "why", "file_written",
                "attempt_started", "attempt_ended", "attempt_sec", "driving_sec"]


def _file_time(abspath):
    try:
        return os.stat(abspath).st_mtime
    except OSError:
        return None


def _attempt_seconds(job):
    """How long the attempt on record for a job lasted, or None."""
    lasted = job.get("duration")
    if isinstance(lasted, (int, float)) and not isinstance(lasted, bool) and lasted >= 0:
        return float(lasted)
    started, ended = epoch(job.get("start_time")), epoch(job.get("end_time"))
    return ended - started if started is not None and ended is not None and ended >= started else None


def _doubts(job, record, manifest, abspath, driven):
    """Why a result file may not be the work of its job's attempt on record.

    Returns (when written if that was before the queue began, reasons, the
    attempt record the file was held against or None). Only the first reason
    leaves a file out; the others are counted and listed.
    """
    reasons = []
    before = written_before_queue(record, manifest, abspath)
    if before is not None:
        reasons.append("written before the queue's first attempt")
    if manifest.get("attempt_id"):
        return before, reasons, job     # its own directory: the manifest speaks for the file
    # A file from before attempts had ids. If the job has been run again since,
    # its record is of that later attempt, which says nothing about this file:
    # the attempt to hold it against is the job's last one of that time, if it
    # finished and so left a record.
    held_against = job if not job.get("attempt_id") else job.get("last_attempt_without_id")
    if held_against is None:
        return before, reasons, None
    written, ended = _file_time(abspath), epoch(held_against.get("end_time"))
    lasted = _attempt_seconds(held_against)
    if before is None and written is not None and ended is not None and written > ended + CLOCK_SLACK_SEC:
        reasons.append("newer than the attempt on record")
    if lasted is not None and driven > lasted * 1.05 + 60.0:
        reasons.append("more driving than the attempt on record lasted")
    return before, reasons, held_against


def harvest(jobs, dataset_dir, routes_dir=None, all_campaigns=False):
    """Harvest saved route records from active and archived checkpoints.

    Dedupe key: (agent, weather, town, route_file, route_id, route_index, repeat). Of the
    attempts that recorded a route, keep the first that drove it
    (classify_outcomes.record_rank says why). ``repeat`` is None except for
    repeat-variance jobs, whose repeats are distinct evals and must not collapse
    into one. With ``all_campaigns`` a record of this queue comes before an
    earlier queue's.

    Output that an earlier queue left in the dataset tree is not this queue's
    result. A queue with a campaign id is matched against each manifest's. One
    without (built before the id existed) is judged by time: what was written
    before its first attempt on record is left out, which needs ``jobs`` to come
    from ``load_finished_jobs``. ``all_campaigns=True`` keeps both kinds, and the
    counters still say how much there was.

    A queue can be harvested after `reset` replaced it (the scheduler keeps its
    files) and after the next queue's jobs ran at the same paths: an attempt
    moves what it finds at its path beneath its own id, and those moves are
    followed back to the directory the job itself wrote.

    Returns (rows, counters).
    """
    routes_dir = Path(routes_dir or Path(__file__).resolve().parents[1] / "leaderboard/data/training_routes")
    counters = Counters()
    counters.jobs_finished = len(jobs)
    counters.all_campaigns = all_campaigns
    record = getattr(jobs, "record", None)
    if record is not None:
        counters.queue_campaign = record.campaign_id
        counters.queue_first_start = record.first_start
    doubted = {}       # result file -> (when written if before the queue, reasons, records)

    # Parse each unique path once (several jobs can map to one condition/path).
    parse_cache = {}   # abs path -> (rows, n_records, manifest, seconds driven) | None(corrupt/missing)

    by_key = {}        # dedupe key -> {"rank": (of this queue, record_rank(...)), "row": row}

    taken, recovered = set(), set()

    def moved_by_other_attempts(job, active, relative, issued):
        """(where attempts that are not this job's moved its output or None, whether its path holds theirs).

        An attempt moves whatever it finds at its path beneath its own id in
        .previous_attempts, whichever queue wrote it. Seen from a queue that has
        since been replaced (`reset` keeps its files), a path then holds the
        newer queue's output, and the job's own lies at the end of that chain.
        """
        seen, current = set(), active
        while True:
            try:
                manifest = json.loads(current.with_name("manifest.json").read_text())
            except (OSError, ValueError):
                manifest = None
            if not isinstance(manifest, dict):
                return None, current != active
            attempt = manifest.get("attempt_id")
            if attempt is not None and not isinstance(attempt, str):
                return None, True
            if attempt in issued:
                if current == active:
                    return None, False
                return (current if manifest.get("job_id") == job.get("id") else None), True
            if not attempt or attempt in seen or Path(attempt).name != attempt:
                return None, True
            seen.add(attempt)
            current = Path(dataset_dir) / ".previous_attempts" / attempt / relative

    def checkpoints(job):
        active = Path(results_path_for(dataset_dir, job))
        issued = list(job.get("known_attempts", ())) + [job.get("attempt_id")]
        own = set(issued)
        if any(issued) and not job.get("campaign_id") and getattr(jobs, "before_attempt_ids", False):
            # In a queue that began before attempts had ids, a job's directory of
            # that time stays at its path, under a manifest without an id, until
            # the job's next attempt moves it aside. A reservation that never got
            # as far as starting (its server was down) has given the job an id
            # and moved nothing.
            own.add(None)
        yield active, own
        relative = active.relative_to(dataset_dir)
        moved, held_by_another = moved_by_other_attempts(job, active, relative, own)
        if held_by_another:
            taken.add(str(active))
            if moved is not None:
                recovered.add(str(active))
                yield moved, own
        seen = set()
        # A retry moves its predecessor beneath the new attempt's UUID. A
        # reservation can also die before it gets as far as moving the output.
        successors = list(issued)
        while successors:
            successor = successors.pop()
            if not successor or successor in seen or Path(successor).name != successor:
                continue
            seen.add(successor)
            prior = Path(dataset_dir) / ".previous_attempts" / successor / relative
            try:
                manifest = json.loads(prior.with_name("manifest.json").read_text())
            except (OSError, ValueError):
                continue
            if not isinstance(manifest, dict):
                continue
            # The dataset tree outlives a `reset`, so the directory a campaign's
            # first attempt archives can be the PREVIOUS campaign's output for
            # the same condition. `reset` stamps a campaign id on the queue rows
            # and each manifest; require it to match. (Rows from a queue built
            # before that have none: unchanged.)
            earlier = bool(job.get("campaign_id")) and manifest.get("campaign_id") != job["campaign_id"]
            if earlier:
                counters.other_campaign += 1
                if not all_campaigns:
                    continue
            predecessor = manifest.get("attempt_id")
            successors.append(predecessor)
            # A second job for the same condition (`add` can make one) shares the path, and
            # its attempts are part of the chain. The other job yields those itself.
            if earlier or manifest.get("job_id") == job.get("id"):
                yield prior, {predecessor}

    sources = ((job, path, attempt) for job in jobs for path, attempt in checkpoints(job))
    for job, path, allowed_attempts in sources:
        abspath = os.path.abspath(path)
        if abspath not in parse_cache:
            counters.paths_expected += 1
            parsed = _parse_file(abspath, counters)
            parse_cache[abspath] = parsed
        parsed = parse_cache[abspath]
        if parsed is None:
            continue  # missing/corrupt already counted

        # Re-extract rows with THIS job's status/id (the file content is shared,
        # but job_status/job_id are per-job — matters when a path is referenced
        # by more than one finished job).
        data_rows, n_rec, manifest, driven = parsed
        attempt = manifest.get("attempt_id")
        if attempt not in allowed_attempts:
            counters.attempt_mismatches += 1
            continue
        own = not job.get("campaign_id") or manifest.get("campaign_id") == job["campaign_id"]
        if record is not None and not job.get("campaign_id"):
            before, reasons, held_against = _doubts(job, record, manifest, abspath, driven)
            own = before is None
            left_out = not own and not all_campaigns
            if reasons and abspath not in doubted:
                doubted[abspath] = (before, reasons, n_rec)
                if len(reasons) > 1 or reasons[0] != "newer than the attempt on record":
                    on_record = held_against or {}     # no record of the attempt that wrote it: blank columns
                    lasted, written = _attempt_seconds(on_record), _file_time(abspath)
                    counters.in_doubt.append({
                        "result_file": abspath, "job_id": job.get("id"), "records": n_rec,
                        "harvested": "no" if left_out else "yes", "why": "; ".join(reasons),
                        "file_written": stamp(written) if written is not None else "",
                        "attempt_started": on_record.get("start_time") or "",
                        "attempt_ended": on_record.get("end_time") or "",
                        "attempt_sec": "" if lasted is None else int(lasted), "driving_sec": int(driven),
                    })
            if left_out:
                continue
        started = epoch(manifest.get("created_at")) or _file_time(abspath) or 0.0
        seed = manifest.get("seed", job.get("effective_seed", job.get("seed")))
        geometries = geometry_ids(routes_dir / job["route"])
        for base in data_rows:
            counters.records_seen += 1
            row = dict(base)
            row["agent"] = job.get("agent", row["agent"])
            row["route_file"] = job.get("route", row["route_file"])
            row["town"] = job.get("town", row["town"])
            row["weather"] = job.get("weather", row["weather"])
            row["job_status"] = job.get("status")
            row["job_id"] = job.get("id")
            row["attempt_id"] = attempt
            row["seed"] = seed
            row["route_geometry_id"] = geometries.get(row["route_id"])
            row.update(_weather_cols(row["weather"]))

            key = (row["agent"], str(row["weather"]), str(row["town"]),
                   row["route_file"], row["route_id"], row["route_index"], job.get("repeat"))
            rank = own, record_rank(row["status"], -started)
            if key in by_key:
                counters.dupes_dropped += 1
                if rank <= by_key[key]["rank"]:
                    continue
            by_key[key] = {"rank": rank, "row": row}

    counters.paths_taken, counters.paths_taken_found = len(taken), len(recovered)
    older = [(before, n_rec) for before, _, n_rec in doubted.values() if before is not None]
    counters.older_sources = len(older)
    counters.older_records = sum(n_rec for _, n_rec in older)
    if older:
        counters.older_span = (min(older)[0], max(older)[0])
    outlasting = [(before, n_rec) for before, reasons, n_rec in doubted.values()
                  if "more driving than the attempt on record lasted" in reasons]
    counters.outlasting = len(outlasting)
    counters.outlasting_records = sum(n_rec for _, n_rec in outlasting)
    counters.outlasting_older = sum(before is not None for before, _ in outlasting)
    counters.after_record = sum("newer than the attempt on record" in reasons for _, reasons, _ in doubted.values())

    rows = [v["row"] for v in by_key.values()]
    # Stable, human-friendly ordering.
    rows.sort(key=lambda r: (str(r["agent"]), str(r["route_file"]),
                             str(r["town"]), str(r["weather"]),
                             _route_id_sort(r["route_id"])))
    return rows, counters


def _route_id_sort(rid):
    """Sort RouteScenario_<n> numerically, falling back to the raw string."""
    s = str(rid)
    if "_" in s:
        tail = s.rsplit("_", 1)[1]
        if tail.isdigit():
            return (0, int(tail))
    return (1, s)


def _parse_file(abspath, counters):
    """Parse one results.json. Returns (rows, n_records, manifest, seconds of driving
    its records add up to) or None."""
    if not os.path.isfile(abspath):
        counters.files_missing += 1
        return None
    try:
        with open(abspath) as f:
            data = json.load(f)
    except Exception:
        counters.files_corrupt += 1
        return None
    if not isinstance(data, dict) or not isinstance(data.get("_checkpoint"), dict):
        counters.files_corrupt += 1
        return None

    # We build rows from a synthetic empty job here (job fields are re-applied by
    # the caller per referencing job), so pass a stub.
    rows, n_rec = rows_from_checkpoint(data, {})
    records = data["_checkpoint"].get("records")
    driven = sum(_num(((rec.get("meta") if isinstance(rec, dict) else None) or {}).get("duration_system")) or 0.0
                 for rec in (records if isinstance(records, list) else []))
    counters.files_found += 1
    if n_rec == 0:
        counters.files_empty += 1

    try:
        with open(Path(abspath).with_name("manifest.json")) as f:
            manifest = json.load(f)
    except (OSError, ValueError):
        manifest = {}
    return rows, n_rec, manifest if isinstance(manifest, dict) else {}, driven


# =============================================================================
# Output
# =============================================================================
def write_outputs(rows, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "per_route_results.csv")
    json_path = os.path.join(out_dir, "per_route_results.json")

    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in FIELDS})

    with open(json_path, "w") as f:
        json.dump([{k: r.get(k) for k in FIELDS} for r in rows], f, indent=2)

    return csv_path, json_path


def _mean(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return (sum(xs) / len(xs)) if xs else None


def write_doubts(counters, out_dir, name="result_files_in_doubt.csv"):
    """List the result files that may not be their job's own work, or remove a stale list."""
    path = os.path.join(out_dir, name)
    if not counters.in_doubt:
        if os.path.exists(path):
            os.unlink(path)
        return None
    os.makedirs(out_dir, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=DOUBT_FIELDS)
        writer.writeheader()
        writer.writerows(sorted(counters.in_doubt, key=lambda row: row["result_file"]))
    return path


def _fmt(v):
    return "  n/a" if v is None else f"{v:6.2f}"


def earlier_output_lines(counters):
    """What a queue without a campaign id can say about output from before it."""
    if counters.queue_campaign or counters.jobs_finished == 0:
        return []
    if counters.queue_first_start is None:
        lines = ["This queue has no campaign id and no start time on record: output that an "
                 "earlier queue left at the same paths cannot be told from its own by time."]
    else:
        fate = "kept: --all-campaigns" if counters.all_campaigns else "left out"
        lines = [
            "This queue has no campaign id: its output is told from older output by time",
            f"  first attempt on record                   : {stamp(counters.queue_first_start)}",
            f"  result files written before it            : {counters.older_sources} "
            f"with {counters.older_records} route records ({fate})",
        ]
    if counters.older_span:
        oldest, newest = stamp(counters.older_span[0]), stamp(counters.older_span[1])
        lines.append(f"      written {oldest}" if oldest == newest else f"      written between {oldest} and {newest}")
    if counters.older_sources and not counters.all_campaigns:
        lines.append("      --all-campaigns harvests them as well, as this tool did before")
    if counters.after_record:
        lines.append(
            f"  result files newer than their attempt on record : {counters.after_record}\n"
            "      (rewritten by a later attempt that left no record, or copied since:\n"
            "       for copied files the time says nothing about who wrote them)")
    if counters.outlasting:
        lines.append(
            f"  result files holding more driving than their attempt lasted : {counters.outlasting} "
            f"with {counters.outlasting_records} route records\n"
            f"      (the routes' own durations add up to more than the attempt on record took, so\n"
            f"       another attempt wrote them; {counters.outlasting_older} of these are among the "
            f"files written before the\n       first attempt. This does not depend on file times, "
            f"and by itself leaves nothing out)")
    return lines


def print_summary(rows, counters, out_paths):
    total = len(rows)
    from_failed = sum(1 for r in rows if r.get("job_status") == "failed")
    from_completed = sum(1 for r in rows if r.get("job_status") == "completed")

    print("=" * 74)
    print("PER-ROUTE RESULTS HARVEST")
    print("=" * 74)
    print(f"Attempted jobs enumerated                   : {counters.jobs_finished}")
    print(f"Result files looked for, one per attempt    : {counters.paths_expected}")
    print(f"  found                                     : {counters.files_found}")
    print(f"  missing (normal after a failed start)     : {counters.files_missing}")
    print(f"  corrupt / no _checkpoint                  : {counters.files_corrupt}")
    print(f"  empty (0 records)                         : {counters.files_empty}")
    print(f"Job references to a different attempt       : {counters.attempt_mismatches}")
    if counters.paths_taken:
        missing = counters.paths_taken - counters.paths_taken_found
        print(f"Result paths now holding another queue's output : {counters.paths_taken}")
        print(f"  this queue's output, read from where it was moved : {counters.paths_taken_found}")
        if missing:
            print(f"  this queue's output not found                     : {missing}\n"
                  f"      (nothing was written there, or it was removed: these are not in the counts below)")
    fate = "kept: --all-campaigns" if counters.all_campaigns else "left out"
    print(f"Archived outputs of an earlier campaign     : {counters.other_campaign} ({fate})")
    for line in earlier_output_lines(counters):
        print(line)
    print(f"Records seen (pre-dedupe)                   : {counters.records_seen}")
    print(f"Duplicate route-evals dropped (resumes)     : {counters.dupes_dropped}")
    print("-" * 74)
    known = {row["route_geometry_id"] for row in rows if row.get("route_geometry_id")}
    unmatched = sum(not row.get("route_geometry_id") for row in rows)
    print(f"Distinct route geometries                  : {len(known)} ({unmatched} unmatched rows)")
    print(f"TOTAL ROUTE-EVALS HARVESTED                 : {total}")
    print("=" * 74)

    if total == 0:
        print("No route-evals harvested. (No finished jobs, or no readable "
              "results.json yet.)")
        return

    # ---- per-agent breakdown ----
    agents = sorted(set(str(r.get("agent", "")) for r in rows))
    print("\nPer-agent (route-eval count | mean score_composed | mean route completion):")
    print(f"  {'agent':14s} {'n':>5s}  {'score_composed':>14s}  {'route_completion':>16s}")
    for a in agents:
        sub = [r for r in rows if str(r.get("agent", "")) == a]
        msc = _mean([r.get("score_composed") for r in sub])
        mrc = _mean([r.get("score_route") for r in sub])
        print(f"  {a:14s} {len(sub):5d}  {_fmt(msc):>14s}  {_fmt(mrc):>16s}")

    # ---- headline: how much did we recover from queue-'failed' jobs? ----
    print("\n" + "-" * 74)
    print("RECOVERY — route-evals by originating queue-job status:")
    print(f"  from queue-'completed' jobs : {from_completed}")
    print(f"  from queue-'failed'    jobs : {from_failed}   <-- extra data the "
          f"harvester recovers")
    other = total - from_completed - from_failed
    if other:
        print(f"  from running or pending jobs: {other}")
    if total:
        pct = 100.0 * from_failed / total
        print(f"  failed-job share of all harvested route-evals : {pct:.1f}%")
    # Context: the queue records only ONE file-level aggregate per WHOLE file,
    # and only when it finishes — so the per-route harvest yields many metrics
    # where the queue would have yielded at most a handful.
    print("-" * 74)

    # ---- illumination coverage (the axis hardest-first tends to collapse) ----
    tod = {}
    for r in rows:
        t = r.get("time_of_day") or "?"
        tod[t] = tod.get(t, 0) + 1
    print("\nIllumination coverage (time-of-day of harvested route-evals):")
    for t in ("noon", "sunset", "night", "?"):
        if t in tod:
            print(f"  {t:8s}: {tod[t]}")
    if len([t for t in tod if t != "?"]) <= 1:
        print("  -> a SINGLE illumination bin: the illumination axis is UNSAMPLED, so"
              "\n     its per-model sensitivity is unidentifiable (see tools/sensitivity_matrix.py).")
    print("-" * 74)

    print(f"\nWrote {out_paths[0]}")
    print(f"Wrote {out_paths[1]}")


# =============================================================================
def main(argv):
    ap = argparse.ArgumentParser(
        description="Harvest per-route leaderboard scores from every finished "
                    "job's results.json checkpoint (completed AND failed jobs).",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queue", default=os.path.join(os.environ.get("STATE_DIR", "collection_state"), "job_queue.json"),
                    help="job queue JSON (default: collection_state/job_queue.json). "
                         "Its sibling completed_jobs.json is read automatically "
                         "for 'failed' jobs.")
    ap.add_argument("--out-dir", default="paper_artifacts",
                    help="output dir for per_route_results.csv/.json (default: paper_artifacts)")
    ap.add_argument("--dataset-dir", default=os.environ.get("DATASET_DIR", "dataset"),
                    help="dataset root where results.json live (default: dataset)")
    ap.add_argument("--routes-dir", type=directory, help="route XML directory for this campaign")
    ap.add_argument("--all-campaigns", action="store_true",
                    help="also harvest output that an earlier queue left at the same paths "
                         "(by default only what this queue's own attempts wrote is harvested)")
    args = ap.parse_args(argv)

    jobs = load_finished_jobs(args.queue)
    rows, counters = harvest(jobs, args.dataset_dir, args.routes_dir, all_campaigns=args.all_campaigns)
    # Without results, those of an earlier harvest stay: the path of the queue may be mistyped.
    out_paths = write_outputs(rows, args.out_dir) if rows else ()
    print_summary(rows, counters, out_paths)
    listing = write_doubts(counters, args.out_dir) if rows or counters.in_doubt else None
    if listing:
        print(f"Wrote {listing} (the result files counted above as older than the queue, "
              f"or as holding more driving than their attempt lasted)")
    if not rows:
        reason = f"no route results of {args.queue} under {args.dataset_dir}" if os.path.exists(args.queue) \
            else f"{args.queue} does not exist"
        print(f"error: {reason}; no harvest was written", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
