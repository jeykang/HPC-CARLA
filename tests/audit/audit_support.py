"""Oracles and offline evaluator boundary shared by the audit regression tests."""

import json
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[2]
ROUTE = "routes_town07_tiny.xml"


def expect(actual, expected, description):
    if actual != expected:
        raise AssertionError(f"{description}: expected {expected!r}, observed {actual!r}")


def spawn(argv):
    """A process of the test's own, leader of its own session.

    Popen can return just before the new command line shows up in /proc, and the
    code under test tells processes apart by it, so this waits until it is there.
    """
    child = subprocess.Popen(argv, start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    wanted, deadline = "\0".join(argv).encode(), time.monotonic() + 10
    while wanted not in Path(f"/proc/{child.pid}/cmdline").read_bytes():
        if child.poll() is not None or time.monotonic() > deadline:
            raise AssertionError(f"fixture process did not start: {argv}")
        time.sleep(0.001)
    return child


def goes_on(process):
    """Whether a process was left alone. A signal takes a moment to end one."""
    try:
        process.wait(timeout=0.2)
        return False
    except subprocess.TimeoutExpired:
        return True


def wait_until(ready, seconds=10):
    deadline = time.monotonic() + seconds
    while not ready():
        assert time.monotonic() < deadline, "timed out waiting for a fixture process"
        time.sleep(0.02)


def read_jobs(path):
    return json.loads(path.read_text())["jobs"]


def write_jobs(path, jobs):
    path.write_text(json.dumps({"jobs": jobs}))


def checkpoint(count, total, ids=None):
    records = [
        {
            "index": i,
            "route_id": f"RouteScenario_{ids[i] if ids else i}",
            "status": "Completed",
            "scores": {"score_composed": 20 * i, "score_route": 100},
        }
        for i in range(count)
    ]
    return {
        "entry_status": "Finished" if count == total else "Started",
        "_checkpoint": {"progress": [count, total], "records": records},
    }


def evaluate(manager, result, rc=0, *, after_save=None, process=None, environment=None):
    """Replace the external evaluator/RPC, retaining worker ownership, files and lifecycle.
    `environment`: a dict that is given the evaluator's."""
    from leaderboard.utils.checkpoint_tools import save_dict

    def launch(argv, *, env, **kwargs):
        if environment is not None:
            environment.update(env)
        if callable(result):
            evaluator_rc = result(env["CHECKPOINT_ENDPOINT"])
            if evaluator_rc is not None:
                return SimpleNamespace(wait=lambda timeout: evaluator_rc)
        elif result is not None:
            save_dict(env["CHECKPOINT_ENDPOINT"], result)
        if after_save:
            after_save()
        return process or SimpleNamespace(wait=lambda timeout: rc)

    with (
        patch("manage_continuous.is_port_open", return_value=True),
        patch("manage_continuous._SERVER_CHECK_SEC", float("inf")),         # a stand-in does not wait
        patch.object(manager, "_git_provenance", return_value=("fixture", False)),
        patch("manage_continuous.subprocess.Popen", side_effect=launch),
    ):
        return manager.run_next_job()


def fork_and_join(target, *args, expected_exit=0):
    """A fixture process may die at a chosen boundary. Always reap it."""
    import multiprocessing

    child = multiprocessing.get_context("fork").Process(target=target, args=args)
    child.start()
    try:
        child.join(8)
        assert child.exitcode == expected_exit, f"unexpected fixture child exit {child.exitcode}"
    finally:
        if child.is_alive():
            child.kill()
        child.join()
