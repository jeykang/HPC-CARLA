"""Identify an execution across the queue snapshot and append-only history."""
import json
import os
import time
from calendar import timegm
from datetime import datetime
from pathlib import Path


def attempt_key(row):
    # Pre-UUID campaigns retained start times or the reservation sequence.
    return row["id"], row.get("attempt_id") or (row.get("attempts"), row.get("start_time"))


# A start time is stamped by the worker's node, a manifest by the same or
# another node, a file's modification time by a node or the file server. Their
# clocks are allowed to disagree by this much.
CLOCK_SLACK_SEC = 300.0


def epoch(stamp):
    """Seconds since 1970 for one of the scheduler's UTC stamps, or None."""
    if not isinstance(stamp, str) or not stamp:
        return None
    try:
        value = datetime.fromisoformat(stamp[:-1] if stamp.endswith("Z") else stamp)
    except ValueError:
        return None
    if value.tzinfo is not None:
        return value.timestamp()
    return timegm(value.timetuple()) + value.microsecond / 1e6


def stamp(seconds):
    """The scheduler's UTC stamp, to the second, for a time in seconds since 1970."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(int(seconds)))


class QueueRecord:
    """What a queue and its history have on record about the attempts made for it."""

    def __init__(self, rows=(), campaign_id=None, created=None):
        self.campaign_id = campaign_id
        self.created = created
        self.attempts = set()
        starts, ends, running = [], [], False
        for row in rows:
            if not isinstance(row, dict):
                continue
            self.attempts.update(row[key] for key in ("attempt_id", "previous_attempt_id") if row.get(key))
            started = epoch(row.get("start_time"))
            if started is not None:
                starts.append(started)
            ends.extend(filter(None, (epoch(row.get("end_time")), epoch(row.get("reclaimed_at")))))
            running = running or row.get("status") == "running"
        self.first_start = min(starts) if starts else None
        self.last_end = max(ends) if ends and not running else None      # None: not over yet


def archive_of(queue_path):
    """The finished attempts of a queue: `completed_jobs.json` beside `job_queue.json`, and
    `completed_jobs.<tag>.json` beside a copy of a queue called `job_queue.<tag>.json`."""
    queue_path = Path(queue_path)
    tag = queue_path.name[len("job_queue"):] if queue_path.name.startswith("job_queue") else ".json"
    return queue_path.with_name("completed_jobs" + tag)


def queue_record(queue_path):
    """Read the record of `job_queue.json` and the `completed_jobs.json` beside it."""
    queue_path = Path(queue_path)
    rows, campaign, created = [], None, None
    for path in (archive_of(queue_path), queue_path):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(data, dict):
            if path == queue_path:
                campaign, created = data.get("campaign_id") or None, epoch(data.get("created_at"))
            data = data.get("jobs")
        if isinstance(data, list):
            rows.extend(data)
    return QueueRecord(rows, campaign, created)


def metrics_root(state_root):
    """The folder that holds a queue's metrics/. `reset` moves the queue to previous_queues/<time>/, not the metrics."""
    state_root = Path(state_root).resolve()
    return state_root.parent.parent if state_root.parent.name == "previous_queues" else state_root


def written_before_queue(record, manifest, checkpoint=None, slack=CLOCK_SLACK_SEC):
    """When a run directory's output was written, if that was before the queue began.

    For a queue without a campaign id: job ids restart at 0 at every `reset` and
    the dataset tree is kept, so only time tells such a queue's output from what
    an earlier queue left at the same paths. Returns seconds since 1970, or None
    for output that is the queue's own or that nothing here can place.
    """
    if record is None or record.first_start is None:
        return None
    manifest = manifest if isinstance(manifest, dict) else {}
    if manifest.get("attempt_id"):
        # Since attempts have ids, each one starts in a directory of its own:
        # the manifest speaks for everything beside it.
        if manifest["attempt_id"] in record.attempts:
            return None
        written = epoch(manifest.get("created_at"))
    else:
        # Before that, a first attempt reused the directory it found. It rewrote
        # the manifest at once, but the checkpoint only when the evaluator got as
        # far as starting its route list, so a job that died earlier left the
        # previous checkpoint under a new manifest. The file's own time says
        # who wrote it.
        written = None
        if checkpoint is not None:
            try:
                written = os.stat(str(checkpoint)).st_mtime
            except OSError:
                pass
        if written is None:
            written = epoch(manifest.get("created_at"))
    if written is not None and written < record.first_start - slack:
        return written
    return None
