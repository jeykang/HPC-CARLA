"""What the scheduler does with an attempt that did not complete: which failures
spend an attempt, which are retried, and when the CARLA server is replaced."""

import json

import pytest
from audit_support import ROUTE, checkpoint, evaluate, expect, read_jobs

SIM_CRASH = "Failed - Simulation crashed"
AGENT_CRASH = "Failed - Agent crashed"
NO_SETUP = "Failed - Agent couldn't be set up"


def routes(statuses, total=None, entry_status="Crashed"):
    """Evaluator checkpoint whose routes ended with the given statuses."""
    data = checkpoint(len(statuses), len(statuses) if total is None else total)
    for record, status in zip(data["_checkpoint"]["records"], statuses):
        record["status"] = status
    if any(status != "Completed" for status in statuses):
        data["entry_status"] = entry_status
    return data


def history(manager):
    return json.loads(manager.completed_file.read_text())["jobs"]


def restart_flag(manager):
    return manager.state_dir / "restart" / "node-A_gpu0.restart"


@pytest.fixture
def slow(monkeypatch):
    """The fixture evaluator returns at once; make every attempt count as having run."""
    monkeypatch.setenv("LAUNCH_FAIL_SEC", "0")


@pytest.mark.parametrize(
    "evaluator_rc,rc,statuses,total,duration,storage,expected",
    [
        (0, 0, ["Completed"], 1, 900, 0, None),
        (130, 1, ["Completed"], 2, 900, 0, "interrupted"),
        (124, 1, ["Completed"], 2, 3600, 0, "timeout"),
        (124, 1, ["Completed"], 2, 3600, 3, "storage"),
        (0, 1, ["Completed"], 1, 900, 2, "storage"),
        (255, 1, ["Completed", SIM_CRASH], 3, 900, 0, "simulator"),
        (255, 1, [SIM_CRASH, AGENT_CRASH], 2, 900, 0, "simulator"),
        (0, 1, ["Completed", AGENT_CRASH], 2, 900, 0, "agent"),
        (0, 1, [NO_SETUP], 1, 5, 0, "agent"),
        (0, 1, ["Completed"], 2, 900, 0, "incomplete"),
        (1, 1, [], 2, 5, 0, "launch"),
        (1, 1, [], 2, 900, 0, "no_result"),
        (255, 1, [], 2, 900, 0, "no_result"),
        (255, 1, ["Completed"], 2, 900, 0, "simulator"),
        (-9, 1, ["Completed"], 2, 900, 0, "killed"),
        (137, 1, ["Completed"], 2, 900, 0, "killed"),
        (1, 1, ["Completed"], 2, 900, 0, "evaluator"),
    ],
)
def test_failure_kind(evaluator_rc, rc, statuses, total, duration, storage, expected):
    from manage_continuous import _failure_kind

    records = routes(statuses, total)["_checkpoint"]
    expect(
        _failure_kind(evaluator_rc, rc, records, duration, storage),
        expected,
        f"kind for exit {evaluator_rc} after {duration}s with routes {statuses}",
    )


# An evaluator that ends within seconds and records nothing never ran the job:
# the container, the checkout or the node failed. One such worker used to mark
# every job it touched as failed.
def test_launch_failure_returns_the_job_unspent(manager):
    assert evaluate(manager, None, rc=1) == 1
    (job,) = read_jobs(manager.queue_file)
    expect(
        (job["status"], job["attempts"], job.get("launch_failures")),
        ("pending", 0, 1),
        "job after an evaluator that exited at once",
    )
    expect(history(manager), [], "attempt history after an unspent launch failure")
    expect(restart_flag(manager).exists(), False, "server restart requested for a launch failure")


def test_launch_failures_are_bounded(manager):
    for _ in range(3):
        assert evaluate(manager, None, rc=1) == 1
    (job,) = read_jobs(manager.queue_file)
    expect(
        (job["status"], job["attempts"], job.get("failure_kind")),
        ("failed", 1, "launch"),
        "job after the launch-failure budget is used up",
    )
    expect(
        [(row["status"], row.get("failure_kind")) for row in history(manager)],
        [("failed", "launch")],
        "attempt history of a job that could never start",
    )


def test_launch_budget_is_configurable(manager, monkeypatch):
    monkeypatch.setenv("JOB_MAX_LAUNCH_FAILURES", "1")
    evaluate(manager, None, rc=1)
    (job,) = read_jobs(manager.queue_file)
    expect(job["status"], "failed", "job with a launch budget of one")


def test_operator_retry_restores_the_launch_budget(manager):
    for _ in range(3):
        evaluate(manager, None, rc=1)
    manager.retry_failed(3)
    evaluate(manager, None, rc=1)
    (job,) = read_jobs(manager.queue_file)
    expect(
        (job["status"], job.get("launch_failures")),
        ("pending", 1),
        "job relaunched once after an operator retry",
    )


# Two jobs, the first fails to launch: the next reservation must not hand the
# same job straight back while an untried one is waiting.
def test_untried_jobs_go_before_one_that_failed_to_launch(tmp_path):
    from manage_continuous import ContinuousManager

    manager = ContinuousManager(tmp_path / "state")
    assert manager.reset_queue(["tcp"], [0, 1], [ROUTE]) == 2
    evaluate(manager, None, rc=1)
    assert evaluate(manager, checkpoint(1, 1)) == 0
    by_status = {job["status"]: job for job in read_jobs(manager.queue_file)}
    expect(sorted(by_status), ["completed", "pending"], "queue after one failed launch and one run")
    expect(by_status["pending"].get("launch_failures"), 1, "the job still waiting is the relaunch")


# An agent whose setup fails on every route within seconds is, as far as one
# worker can tell, the same event as a container that cannot start (a GPU that
# CUDA cannot initialise looks exactly like this). It goes back unspent; if it
# fails the same way everywhere it ends as an agent failure.
def test_agent_that_never_drove_is_handed_back(manager):
    setup_failed = routes([NO_SETUP, NO_SETUP], entry_status="Finished with agent errors")
    assert evaluate(manager, setup_failed) == 1
    (job,) = read_jobs(manager.queue_file)
    expect(
        (job["status"], job["attempts"], job.get("launch_failures")),
        ("pending", 0, 1),
        "job whose agent could not be set up on any route",
    )
    evaluate(manager, setup_failed)
    evaluate(manager, setup_failed)
    (job,) = read_jobs(manager.queue_file)
    expect(
        (job["status"], job.get("failure_kind")),
        ("failed", "agent"),
        "the same job after it failed the same way three times",
    )


def test_slow_setup_failure_is_the_agents(manager, slow):
    evaluate(manager, routes([NO_SETUP], entry_status="Finished with agent errors"))
    (job,) = read_jobs(manager.queue_file)
    expect(
        (job["status"], job["attempts"], job.get("failure_kind")),
        ("failed", 1, "agent"),
        "setup failure of an attempt that did run",
    )


def test_agent_crash_is_terminal_and_keeps_the_server(manager, slow):
    crashed = routes(["Completed", AGENT_CRASH], entry_status="Finished with agent errors")
    assert evaluate(manager, crashed) == 1
    (job,) = read_jobs(manager.queue_file)
    expect(
        (job["status"], job["attempts"], job.get("failure_kind")),
        ("failed", 1, "agent"),
        "job whose agent crashed on a route",
    )
    expect(restart_flag(manager).exists(), False, "server restart requested for an agent crash")


# The evaluator died without a result long after it started (for example its
# client timed out on a server that still accepts connections). It used to be
# terminal on the first attempt, and the same server took the next job.
def test_crash_without_a_result_is_retried_on_a_fresh_server(manager, slow):
    assert evaluate(manager, None, rc=255) == 255
    (job,) = read_jobs(manager.queue_file)
    expect((job["status"], job["attempts"]), ("pending", 1), "job after a run that left no result")
    expect(
        [(row["status"], row.get("failure_kind")) for row in history(manager)],
        [("failed", "no_result")],
        "attempt history keeps the failed attempt",
    )
    expect(restart_flag(manager).exists(), True, "server restart requested")
    assert f"job {job['id']}" in restart_flag(manager).read_text()


def test_simulator_crash_is_retried_until_attempts_run_out(manager, slow):
    crashed = routes(["Completed", SIM_CRASH], total=3)
    seen = []
    for _ in range(3):
        assert evaluate(manager, crashed, rc=255) == 255
        (job,) = read_jobs(manager.queue_file)
        seen.append((job["status"], job["attempts"]))
        expect(restart_flag(manager).exists(), True, "server restart requested after a simulator crash")
        restart_flag(manager).unlink()
    expect(
        seen,
        [("pending", 1), ("pending", 2), ("failed", 3)],
        "job across three simulator crashes with JOB_MAX_ATTEMPTS=3",
    )
    expect(
        [row.get("failure_kind") for row in history(manager)],
        ["simulator"] * 3,
        "kind recorded for every attempt",
    )


def test_killed_evaluator_is_retried(manager, slow):
    assert evaluate(manager, routes(["Completed"], total=2, entry_status="Started"), rc=-9) == -9
    (job,) = read_jobs(manager.queue_file)
    expect(
        (job["status"], history(manager)[-1].get("failure_kind")),
        ("pending", "killed"),
        "job whose evaluator was killed mid-run",
    )
    expect(restart_flag(manager).exists(), False, "server restart requested for a killed client")


def test_server_restart_can_be_switched_off(manager, slow, monkeypatch):
    monkeypatch.setenv("RESTART_SERVER_ON_SIM_FAILURE", "0")
    evaluate(manager, None, rc=255)
    expect(restart_flag(manager).exists(), False, "restart flag with RESTART_SERVER_ON_SIM_FAILURE=0")


# 2, 3 and 4 tell the worker loop "queue empty", "server down" and "scheduler
# halted". An evaluator exiting with one of them is an ordinary failure.
@pytest.mark.parametrize("evaluator_rc", [2, 3, 4])
def test_evaluator_exit_code_cannot_pose_as_a_worker_signal(manager, evaluator_rc):
    expect(evaluate(manager, None, rc=evaluator_rc), 1, f"worker-visible code for exit {evaluator_rc}")


def test_a_retry_starts_without_the_last_failure(manager, slow):
    evaluate(manager, None, rc=255)
    assert evaluate(manager, checkpoint(1, 1)) == 0
    (job,) = read_jobs(manager.queue_file)
    expect(
        (job["status"], job["attempts"], job.get("failure_kind")),
        ("completed", 2, None),
        "job that completed on its second attempt",
    )
