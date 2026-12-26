"""The health table: workers that paused or stopped after repeated failures stay
visible, and an operator's restart request says where it came from."""

import datetime
import importlib.util
import json
from types import SimpleNamespace

import pytest
from audit_support import ROOT, expect


@pytest.fixture
def health():
    # State paths are bound at module import.
    spec = importlib.util.spec_from_file_location("audit_health_manager", ROOT / "carla_health_manager.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def beat(health, gpu, status, age_sec, **more):
    written = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(seconds=age_sec)
    health.HEALTH_DIR.mkdir(parents=True, exist_ok=True)
    (health.HEALTH_DIR / f"node-A_gpu{gpu}.json").write_text(json.dumps({
        "node": "node-A", "gpu_id": gpu, "status": status, "message": "",
        "last_heartbeat": written.isoformat().replace("+00:00", "Z"), **more,
    }))


@pytest.fixture
def four_workers(health):
    beat(health, 0, "idle", 1)
    beat(health, 1, "idle", 600)            # stopped beating without a word
    beat(health, 2, "degraded", 600)        # pausing after repeated fast failures
    beat(health, 3, "failed", 600)          # gave up; this is its last beat
    return health


def statuses(health):
    return {entry["gpu_id"]: entry["status"] for entry in health._scan_beats(stale_after=30)}


# The worker writes 'degraded' or 'failed' once and then pauses or exits. Both
# used to age into 'stale', which is also what a finished run looks like.
def test_paused_and_stopped_workers_stay_visible(four_workers):
    expect(
        statuses(four_workers),
        {0: "idle", 1: "stale", 2: "degraded", 3: "failed"},
        "status shown for each GPU",
    )


def test_summary_counts_them(four_workers, capsys):
    four_workers._print_table(four_workers._scan_beats(stale_after=30))
    summary = [line for line in capsys.readouterr().out.splitlines() if line.startswith("Summary:")]
    expect(summary, ["Summary: busy=0 idle=1 stale=1 degraded/failed/parked=2 total=4"], "summary line")


def test_cleanup_keeps_a_pausing_worker(four_workers):
    four_workers.cmd_cleanup(SimpleNamespace(stale_after=30))
    expect(statuses(four_workers), {0: "idle", 2: "degraded"}, "heartbeats left after cleanup")


def test_recent_failure_survives_cleanup(health):
    beat(health, 0, "failed", 5)
    health.cmd_cleanup(SimpleNamespace(stale_after=30))
    expect(statuses(health), {0: "failed"}, "heartbeats left after cleanup")


# A run was cancelled while its workers paused. Three days later the table still
# counted them as pausing, and `cleanup` left their files.
@pytest.mark.parametrize("status, quiet, age, shown", [
    ("degraded", None, 3 * 86400, "stale"),      # a heartbeat of an earlier version: at most 900 s
    ("degraded", None, 1400, "degraded"),
    ("degraded", 60, 600, "degraded"),
    ("degraded", 60, 700, "stale"),
    ("degraded", 7200, 7500, "degraded"),        # FAST_FAIL_BACKOFF_MAX_SEC=7200
    ("parked", 300, 800, "parked"),              # it used to read `stale` after 30 s
    ("parked", 300, 1000, "stale"),
    ("failed", None, 3 * 86400, "failed"),       # the last word of a worker that stopped
])
def test_a_pause_ends_when_it_should_have_ended(health, status, quiet, age, shown):
    beat(health, 0, status, age, quiet_sec=quiet)
    expect(statuses(health), {0: shown}, f"status {age} s after the heartbeat")
    health.cmd_cleanup(SimpleNamespace(stale_after=300))
    expect(statuses(health), {0: shown} if shown in ("degraded", "parked") else {}, "heartbeats left after cleanup")


# A worker beats once when its job starts, and a job takes hours. The queue tells
# whether it is still running.
def test_busy_is_believed_as_long_as_the_queue_agrees(health):
    beat(health, 0, "busy", 7200)
    beat(health, 1, "busy", 7200)
    health.QUEUE_FILE.write_text(json.dumps({"jobs": [
        {"id": 1, "status": "running", "node": "node-A", "gpu": 0}, {"id": 2, "status": "pending", "gpu": 1}]}))
    expect(statuses(health), {0: "busy", 1: "stale"}, "status shown for each GPU")


# ReqNodeList and ExcNodeList are in the same output, and an excluded node was
# listed with "(no heartbeat)".
def test_nodes_are_those_the_job_runs_on(health, tmp_path, monkeypatch):
    fake = tmp_path / "scontrol"
    fake.write_text('#!/bin/bash\nif [ "$2" = hostnames ]; then echo "asked for $3" >&2; printf "%s\\n" n01 n02; exit; fi\n'
                    'printf "   Partition=gpu AllocNode:Sid=login:1\\n   ReqNodeList=(null) ExcNodeList=n09\\n"\n'
                    'printf "   NodeList=n[01-02]\\n   BatchHost=n01\\n"\n')
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    asked = []
    real = health.subprocess.check_output
    monkeypatch.setattr(health.subprocess, "check_output", lambda argv, **kw: asked.append(argv) or real(argv, **kw))
    expect(health._get_nodes_from_job("77"), ["n01", "n02"], "nodes of the job")
    expect(asked[-1], ["scontrol", "show", "hostnames", "n[01-02]"], "node list that was expanded")


def test_restart_request_says_who_asked(health):
    health.cmd_restart(SimpleNamespace(gpu_id="0", node="node-A"))
    text = (health.RESTART_DIR / "node-A_gpu0.restart").read_text()
    expect(text.rstrip().endswith("operator restart-gpu"), True, f"reason in the restart flag ({text!r})")
