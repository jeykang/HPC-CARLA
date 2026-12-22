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


def beat(health, gpu, status, age_sec):
    written = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(seconds=age_sec)
    health.HEALTH_DIR.mkdir(parents=True, exist_ok=True)
    (health.HEALTH_DIR / f"node-A_gpu{gpu}.json").write_text(json.dumps({
        "node": "node-A", "gpu_id": gpu, "status": status, "message": "",
        "last_heartbeat": written.isoformat().replace("+00:00", "Z"),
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
    expect(summary, ["Summary: busy=0 idle=1 stale=1 degraded/failed=2 total=4"], "summary line")


def test_cleanup_keeps_a_pausing_worker(four_workers):
    four_workers.cmd_cleanup(SimpleNamespace(stale_after=30))
    expect(statuses(four_workers), {0: "idle", 2: "degraded"}, "heartbeats left after cleanup")


def test_recent_failure_survives_cleanup(health):
    beat(health, 0, "failed", 5)
    health.cmd_cleanup(SimpleNamespace(stale_after=30))
    expect(statuses(health), {0: "failed"}, "heartbeats left after cleanup")


def test_restart_request_says_who_asked(health):
    health.cmd_restart(SimpleNamespace(gpu_id="0", node="node-A"))
    text = (health.RESTART_DIR / "node-A_gpu0.restart").read_text()
    expect(text.rstrip().endswith("operator restart-gpu"), True, f"reason in the restart flag ({text!r})")
