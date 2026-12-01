"""Oracles and offline evaluator boundary shared by the audit regression tests."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).resolve().parents[2]
ROUTE = "routes_town07_tiny.xml"


class ContractMismatch(AssertionError):
    """Only a completed observation that disagrees with its oracle may xfail."""


def finding(number, reason):
    return pytest.mark.xfail(strict=True, raises=ContractMismatch, reason=f"Audit #{number}: {reason}")


def expect(actual, expected, description):
    if actual != expected:
        raise ContractMismatch(f"{description}: expected {expected!r}, observed {actual!r}")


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


def evaluate(manager, result, rc=0, *, after_save=None, process=None):
    """Replace the external evaluator/RPC, retaining worker ownership, files and lifecycle."""
    from leaderboard.utils.checkpoint_tools import save_dict

    def launch(argv, *, env, **kwargs):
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
        patch("manage_continuous.socket.create_connection", return_value=MagicMock()),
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
