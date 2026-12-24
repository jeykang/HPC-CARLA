"""What the scheduler does with an attempt that did not complete: which failures
spend an attempt, which are retried, and when the CARLA server is replaced."""

import fcntl
import json
import os
import shutil
import subprocess
from contextlib import contextmanager
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest
from audit_support import ROUTE, checkpoint, evaluate, expect, fork_and_join, read_jobs, write_jobs
from hpc_metrics import utc_now

SIM_CRASH = "Failed - Simulation crashed"
AGENT_CRASH = "Failed - Agent crashed"
NO_SETUP = "Failed - Agent couldn't be set up"


def routes(statuses, total=None, entry_status="Crashed", game_seconds=60.0):
    """Evaluator checkpoint whose routes ended with the given statuses."""
    data = checkpoint(len(statuses), len(statuses) if total is None else total)
    for record, status in zip(data["_checkpoint"]["records"], statuses):
        record["status"] = status
        record["meta"] = {"duration_game": -1 if status == NO_SETUP else game_seconds}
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


def process(**attributes):
    """An evaluator that ends some other way than with an exit status."""
    return SimpleNamespace(**attributes)


def raising(error):
    def wait(timeout):
        raise error

    return wait


TIMES_OUT = process(wait=raising(subprocess.TimeoutExpired("evaluator", 1)))
INTERRUPTED = process(wait=raising(KeyboardInterrupt()))


@pytest.mark.parametrize(
    "evaluator_rc,rc,statuses,total,duration,storage,expected",
    [
        (0, 0, ["Completed"], 1, 900, 0, None),
        (130, 1, ["Completed"], 2, 900, 0, "killed"),
        (124, 1, ["Completed"], 2, 3600, 0, "timeout"),
        (124, 1, [], 2, 3600, 0, "timeout"),
        (124, 1, [NO_SETUP, NO_SETUP], 442, 3600, 0, "agent"),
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
        (69, 1, [], 2, 40, 0, "simulator"),
        (69, 1, ["Completed"], 2, 900, 0, "simulator"),
        (69, 1, ["Completed"], 2, 900, 1, "storage"),
        (78, 1, [SIM_CRASH], 10, 20, 0, "map"),
        (74, 1, [], 2, 900, 0, "storage"),
        (74, 1, ["Completed"], 2, 900, 1, "storage"),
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
    assert evaluate(manager, None, rc=1) == 5
    (job,) = read_jobs(manager.queue_file)
    expect(
        (job["status"], job["attempts"], job.get("launch_failures")),
        ("pending", 0, 1),
        "job after an evaluator that exited at once",
    )
    expect(history(manager), [], "attempt history after an unspent launch failure")
    expect(restart_flag(manager).exists(), False, "server restart requested for a launch failure")


# CARLA's image has only Town01 to Town05. A job of another town was tried three times, and
# each time a sound server was replaced.
def test_a_missing_map_is_final_and_leaves_the_server_alone(manager):
    expect(evaluate(manager, routes([SIM_CRASH], 10), rc=78), 78, "exit status")
    (job,) = read_jobs(manager.queue_file)
    expect((job["status"], job["attempts"], job["failure_kind"]), ("failed", 1, "map"), "job without its map")
    expect(restart_flag(manager).exists(), False, "server restart requested")


def test_launch_failures_are_bounded(manager):
    for _ in range(3):
        assert evaluate(manager, None, rc=1) == 5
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


# A node that can start nothing used up the three starts of the last jobs in the queue
# within minutes, while the healthy nodes were still driving theirs.
@pytest.mark.parametrize("failed_on, at_work, taken", [
    ([["node-A", 0]], ("node-B", 0), False),
    ([["node-A", 1]], ("node-B", 0), False),
    ([["node-A", 0]], ("node-A", 1), False),
    ([["node-A", 1]], ("node-A", 1), True),
    ([["node-A", 0]], None, True),
    ([["node-A", 0], ["node-B", 0]], ("node-B", 0), True),
], ids=["another-node", "its-other-gpu", "another-gpu", "not-tried-on-this-gpu", "nobody-else", "tried-there-too"])
def test_a_job_that_did_not_start_here_is_left_to_the_others(tmp_path, monkeypatch, failed_on, at_work, taken):
    manager, (waiting, other) = two_jobs(tmp_path, monkeypatch)
    waiting.update(launch_failures=len(failed_on), launch_failed_on=failed_on)
    other.update(status="completed")
    if at_work:
        other.update(running_on(*at_work))
    write_jobs(manager.queue_file, [waiting, other])
    with held(manager, other):
        expect(evaluate(manager, checkpoint(1, 1)), 0 if taken else 2, "exit status of the worker on node-A")
    (job,) = [job for job in read_jobs(manager.queue_file) if job["id"] == waiting["id"]]
    expect(job["status"], "completed" if taken else "pending", "the job")


def two_jobs(tmp_path, monkeypatch):
    from manage_continuous import ContinuousManager

    monkeypatch.setenv("GPU_ID", "0")
    manager = ContinuousManager(tmp_path / "state")
    manager.node_name = "node-A"
    assert manager.reset_queue(["tcp"], [0, 1], [ROUTE]) == 2
    return manager, read_jobs(manager.queue_file)


def running_on(node, gpu, since=0):
    start = utc_now() - timedelta(seconds=since)
    return dict(status="running", node=node, gpu=gpu, attempt_id="another", attempts=1, timeout_sec=600,
                start_time=start.isoformat() + "Z")


@contextmanager
def held(manager, job):
    """The job's lock, as its worker and its evaluator hold it."""
    with manager._attempt_lock(job["id"]) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


# The worker that a job was left to had died with its evaluation. Its row said "running" until the
# queue was empty, which it never was: the job waited for it, and the allocation for the job.
@pytest.mark.parametrize("node, gpu", [("node-B", 0), ("node-A", 1)])
def test_a_job_is_not_left_to_a_worker_that_is_gone(tmp_path, monkeypatch, node, gpu):
    manager, (waiting, other) = two_jobs(tmp_path, monkeypatch)
    waiting.update(launch_failures=1, launch_failed_on=[["node-A", 0]])
    other.update(running_on(node, gpu))
    write_jobs(manager.queue_file, [waiting, other])
    for _ in range(2):
        expect(evaluate(manager, checkpoint(1, 1)), 0, "exit status of the worker on node-A")
    expect([job["status"] for job in read_jobs(manager.queue_file)], ["completed"] * 2, "both jobs")


# Every job that was pending was still held by the evaluator of an earlier attempt. A worker
# then had nothing to do, and did not look for jobs whose worker was gone.
def test_a_job_is_taken_from_a_worker_that_is_gone_while_the_others_are_held(tmp_path, monkeypatch, capsys):
    manager, (waiting, other) = two_jobs(tmp_path, monkeypatch)
    other.update(running_on("node-B", 0))
    write_jobs(manager.queue_file, [waiting, other])
    capsys.readouterr()
    with held(manager, waiting):
        expect(evaluate(manager, checkpoint(1, 1)), 0, "exit status of the worker on node-A")
    expect([job["status"] for job in read_jobs(manager.queue_file)], ["pending", "completed"], "both jobs")
    expect(capsys.readouterr().out.count("passing over job(s) 0:"), 1, "mentions of the job that is held")


# An evaluator that nothing can end keeps its job's lock beyond the time limit.
def test_a_job_is_not_left_to_an_evaluation_that_is_beyond_its_time_limit(tmp_path, monkeypatch):
    manager, (waiting, other) = two_jobs(tmp_path, monkeypatch)
    waiting.update(launch_failures=1, launch_failed_on=[["node-A", 0]])
    other.update(running_on("node-B", 0, since=800))
    write_jobs(manager.queue_file, [waiting, other])
    with held(manager, other):
        expect(evaluate(manager, checkpoint(1, 1)), 0, "exit status of the worker on node-A")
        expect([job["status"] for job in read_jobs(manager.queue_file)], ["completed", "running"], "both jobs")


# `add` can put the same work in the queue twice. The second row waits for the first, whose
# output it would replace, also if the worker of the first is gone.
def test_the_same_work_twice_does_not_wait_for_a_worker_that_is_gone(tmp_path, monkeypatch):
    manager, (first, second) = two_jobs(tmp_path, monkeypatch)
    second.update(weather=first["weather"])
    first.update(running_on("node-B", 0))
    write_jobs(manager.queue_file, [first, second])
    with held(manager, first):
        expect(evaluate(manager, checkpoint(1, 1)), 2, "exit status while the first one is driven")
    for _ in range(2):
        expect(evaluate(manager, checkpoint(1, 1)), 0, "exit status once its worker is gone")
    expect([job["status"] for job in read_jobs(manager.queue_file)], ["completed"] * 2, "both jobs")


# Here nothing can be settled. The worker says so and tries again, as for an empty queue.
def test_a_history_that_cannot_be_read_does_not_end_the_worker(tmp_path, monkeypatch, capsys):
    manager, (waiting, other) = two_jobs(tmp_path, monkeypatch)
    waiting.update(launch_failures=1, launch_failed_on=[["node-A", 0]])
    other.update(running_on("node-B", 0))
    write_jobs(manager.queue_file, [waiting, other])
    manager.completed_file.write_text("{")
    expect(evaluate(manager, checkpoint(1, 1)), 2, "exit status of the worker on node-A")
    assert "could not take back the jobs" in capsys.readouterr().err


def test_a_failed_start_is_remembered_with_its_place_until_the_job_starts(manager, monkeypatch):
    monkeypatch.setenv("GPU_ID", "3")
    manager.node_name = "node-A"
    evaluate(manager, None, rc=1)
    (job,) = read_jobs(manager.queue_file)
    expect(job["launch_failed_on"], [["node-A", 3]], "places where the job did not start")
    manager.node_name = "node-B"
    evaluate(manager, routes(["Completed", SIM_CRASH], total=3), rc=255)
    (job,) = read_jobs(manager.queue_file)
    expect((job["status"], job.get("launch_failed_on")), ("pending", None), "job after it did start")
    for _ in range(3):
        evaluate(manager, None, rc=1)
    assert manager.retry_failed() == 1
    (job,) = read_jobs(manager.queue_file)
    expect((job["status"], job.get("launch_failed_on")), ("pending", None), "job after an operator's retry")


# An agent whose setup fails on every route is, as far as one worker can tell,
# the same event as a container that cannot start (a GPU that CUDA cannot
# initialise looks exactly like this). It goes back unspent; if it fails the same
# way everywhere it ends as an agent failure. TCP, NEAT and LAV load their network
# at the first tick, so there the same GPU shows up as a crash after 0.05 s of
# driving. How long it took does not matter: a file of twenty routes loads twenty
# worlds before it has failed on every one.
@pytest.mark.parametrize("status", [NO_SETUP, AGENT_CRASH])
@pytest.mark.parametrize("launch_window", ["120", "0"])
def test_agent_that_never_drove_is_handed_back(manager, monkeypatch, status, launch_window):
    monkeypatch.setenv("LAUNCH_FAIL_SEC", launch_window)
    setup_failed = routes([status, status], entry_status="Finished with agent errors", game_seconds=0.05)
    assert evaluate(manager, setup_failed, rc=1) == 5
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


# With hundreds of routes in the file, the time limit comes first.
def test_agent_that_never_drove_until_the_time_limit_is_handed_back(manager):
    undriven = routes([NO_SETUP] * 3, total=442, entry_status="Started")
    assert evaluate(manager, undriven, process=TIMES_OUT) == 5
    (job,) = read_jobs(manager.queue_file)
    expect((job["status"], job["attempts"], job.get("failure_kind")), ("pending", 0, "agent"), "job")


def test_agent_crash_while_driving_is_terminal(manager, slow):
    assert evaluate(manager, routes([AGENT_CRASH], entry_status="Finished with agent errors"), rc=1) == 1
    (job,) = read_jobs(manager.queue_file)
    expect((job["status"], job["attempts"], job.get("failure_kind")), ("failed", 1, "agent"), "job")


# Two launch failures, a drive that the simulator cut off, two more launch
# failures: each start has its own budget, so the job is still waiting.
def test_a_job_that_did_start_gets_its_launch_budget_back(manager, monkeypatch):
    for _ in range(2):
        assert evaluate(manager, None, rc=1) == 5
    evaluate(manager, routes(["Completed", SIM_CRASH], total=3), rc=255)
    (job,) = read_jobs(manager.queue_file)
    expect((job["status"], job["attempts"], job.get("launch_failures")), ("pending", 1, None), "job after the drive")
    for _ in range(2):
        assert evaluate(manager, None, rc=1) == 5
    (job,) = read_jobs(manager.queue_file)
    expect((job["status"], job["attempts"], job["launch_failures"]), ("pending", 1, 2), "job after two more")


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


# The queue of an older version has no difficulty scores. They were worked out for all pending jobs
# at once, before any was chosen. With one route file gone, no job was given to any worker.
@pytest.mark.parametrize("route, content", [("routes_town07_gone.xml", None), ("routes_town07_cut.xml", "<routes><rou")])
def test_a_route_without_a_score_does_not_keep_the_others_from_starting(manager, tmp_path, capsys, route, content):
    shutil.copytree(manager.routes_dir, tmp_path / "routes", ignore=lambda folder, names: set(names) - {ROUTE})
    manager.routes_dir = tmp_path / "routes"
    if content:
        (manager.routes_dir / route).write_text(content)
    good, = read_jobs(manager.queue_file)
    write_jobs(manager.queue_file, [dict(good, id=7, route=route), good])
    expect(evaluate(manager, checkpoint(3, 3)), 0, "exit status")
    expect([(job["id"], job["status"]) for job in read_jobs(manager.queue_file)], [(7, "pending"), (good["id"], "completed")], "jobs")
    assert f"no difficulty score for {route}" in capsys.readouterr().err


# 2, 3, 4, 5, 6 and 130 tell the worker loop "queue empty", "server in use", "scheduler
# halted", "job not started", "server down" and "interrupted". An evaluator exiting with
# one of them is an ordinary failure. With 130 the worker used to stop for good.
@pytest.mark.parametrize("evaluator_rc", [2, 3, 4, 5, 6, 130])
def test_evaluator_exit_code_cannot_pose_as_a_worker_signal(manager, slow, evaluator_rc):
    expect(evaluate(manager, None, rc=evaluator_rc), 1, f"worker-visible code for exit {evaluator_rc}")


def test_evaluator_ended_by_a_signal_of_its_own_is_retried(manager, slow):
    assert evaluate(manager, routes(["Completed"], total=2, entry_status="Started"), rc=130) == 1
    (job,) = read_jobs(manager.queue_file)
    expect((job["status"], history(manager)[-1]["failure_kind"]), ("pending", "killed"), "job")


# Ctrl-C reaches `run` itself. That is the one case in which the worker has to stop.
@pytest.mark.parametrize("result, status, kind", [
    (routes(["Completed"], total=2, entry_status="Started"), "failed", "interrupted"),
    (checkpoint(1, 1), "completed", None),
])
def test_interrupted_run_stops_the_worker(manager, slow, result, status, kind):
    assert evaluate(manager, result, process=INTERRUPTED) == 130
    (job,) = read_jobs(manager.queue_file)
    expect((job["status"], job.get("failure_kind")), (status, kind), "job of the interrupted run")
    expect(restart_flag(manager).exists(), False, "server restart requested")


def test_a_retry_starts_without_the_last_failure(manager, slow):
    evaluate(manager, None, rc=255)
    assert evaluate(manager, checkpoint(1, 1)) == 0
    (job,) = read_jobs(manager.queue_file)
    expect(
        (job["status"], job["attempts"], job.get("failure_kind")),
        ("completed", 2, None),
        "job that completed on its second attempt",
    )


# An evaluation that finished after its worker had gone is settled from its files.
def test_agent_failure_settled_by_reclaim_is_named(manager):
    crashed = routes(["Completed", AGENT_CRASH], entry_status="Finished with agent errors")
    fork_and_join(lambda: evaluate(manager, crashed, after_save=lambda: os._exit(75)), expected_exit=75)
    manager.reclaim_stale(0)
    (job,) = read_jobs(manager.queue_file)
    expect((job["status"], job.get("failure_kind")), ("failed", "agent"), "job settled by reclaim")


# ------------------------------------------------- an agent that cannot drive


class Campaign:
    """Two agents on the same conditions; `broken` never drives a route."""

    def __init__(self, tmp_path, broken="cilrs", weather=range(12), how=None):
        from manage_continuous import ContinuousManager

        self.manager, self.broken = ContinuousManager(tmp_path / "state"), broken
        self.how = how or (routes([NO_SETUP], entry_status="Finished with agent errors"), 1)
        assert self.manager.reset_queue([broken, "tcp"], list(weather), [ROUTE]) == 2 * len(weather)

    def turn(self):
        """The agent whose job the next free worker is given, after running it."""
        from leaderboard.utils.checkpoint_tools import save_dict

        seen = []

        def drive(path):
            seen.append(path.split("/dataset/")[1].split("/")[0])
            result, rc = self.how if seen[0] == self.broken else (checkpoint(1, 1), 0)
            if result is not None:
                save_dict(path, result)
            return rc

        evaluate(self.manager, drive)
        return seen[0]

    def let_time_pass(self, seconds):
        jobs = read_jobs(self.manager.queue_file)
        for job in jobs:
            if job.get("end_time"):
                ended = datetime.fromisoformat(job["end_time"].rstrip("Z")) - timedelta(seconds=seconds)
                job["end_time"] = ended.isoformat() + "Z"
        write_jobs(self.manager.queue_file, jobs)


# An agent without running or completed jobs is below its illumination quota, so
# its next job always came first. When its jobs fail within seconds, every worker
# gets several of them in a row and stops (FAST_FAIL_LIMIT), and the run ends with
# the other agents' jobs still pending.
@pytest.mark.parametrize("how", [
    (routes([NO_SETUP], entry_status="Finished with agent errors"), 1),
    (routes([AGENT_CRASH], entry_status="Finished with agent errors"), 1),
    (None, 1),
], ids=["setup-fails", "crashes-in-the-first-tick", "evaluator-exits"])
def test_a_broken_agent_does_not_get_every_turn(tmp_path, how):
    campaign = Campaign(tmp_path, how=how)
    turns = [campaign.turn() for _ in range(13)]
    expect(turns, ["cilrs"] + ["tcp"] * 12, "agents in the order their jobs were started")
    expect(campaign.turn(), "cilrs", "agent started when only its jobs are left")


def test_an_agent_without_its_config_file_does_not_get_every_turn(tmp_path):
    campaign = Campaign(tmp_path, weather=range(4))
    jobs = read_jobs(campaign.manager.queue_file)
    for job in jobs:
        if job["agent"] == campaign.broken:
            job["agent"] = "absent_agent"            # its file was removed after the queue had been built
    write_jobs(campaign.manager.queue_file, jobs)
    evaluate(campaign.manager, None)                  # ends before an evaluator is launched
    (failed,) = [job for job in read_jobs(campaign.manager.queue_file) if job["status"] == "failed"]
    expect((failed["agent"], failed.get("failure_kind")), ("absent_agent", "agent"), "job without a config file")
    expect([campaign.turn() for _ in range(4)], ["tcp"] * 4, "agents of the next jobs")


# Retries wait behind untried jobs. Those of a healthy agent must not wait behind
# hundreds of untried jobs that cannot run.
def test_retries_of_other_agents_go_before_a_broken_agent(tmp_path):
    campaign = Campaign(tmp_path, weather=range(3))
    campaign.turn()
    jobs = read_jobs(campaign.manager.queue_file)
    for job in jobs:
        if job["agent"] == "tcp":
            job["attempts"] = 2
    write_jobs(campaign.manager.queue_file, jobs)
    expect([campaign.turn() for _ in range(3)], ["tcp"] * 3, "agents of the next jobs")


def test_a_broken_agent_is_tried_again_after_a_while(tmp_path):
    campaign = Campaign(tmp_path)
    expect([campaign.turn() for _ in range(2)], ["cilrs", "tcp"], "first jobs")
    campaign.let_time_pass(601)
    expect([campaign.turn() for _ in range(2)], ["cilrs", "tcp"], "jobs ten minutes later")
    campaign.let_time_pass(601)
    campaign.how = (checkpoint(1, 1), 0)              # repaired
    turns = [campaign.turn() for _ in range(6)]
    assert turns.count("cilrs") >= 3, f"turns of the repaired agent: {turns}"


def test_the_rest_can_be_switched_off(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_REST_SEC", "0")
    campaign = Campaign(tmp_path)
    turns = [campaign.turn() for _ in range(6)]
    assert turns.count("cilrs") >= 3, f"turns with AGENT_REST_SEC=0: {turns}"


# A crash after other routes were driven, or a failure of the simulator, says
# nothing about whether the agent can drive.
@pytest.mark.parametrize("statuses,rc", [(["Completed", AGENT_CRASH], 1), ([SIM_CRASH], 255)])
def test_other_failures_do_not_hold_an_agent_back(tmp_path, slow, statuses, rc):
    campaign = Campaign(tmp_path, how=(routes(statuses), rc))
    turns = [campaign.turn() for _ in range(4)]
    assert turns.count("cilrs") >= 2, f"turns of the agent: {turns}"


# When every agent fails (no container, no weights at all) the order is the usual one.
def test_all_agents_resting_changes_nothing(tmp_path):
    campaign = Campaign(tmp_path)
    jobs = read_jobs(campaign.manager.queue_file)
    now = utc_now().isoformat() + "Z"
    for agent in ("cilrs", "tcp"):
        job = next(job for job in jobs if job["agent"] == agent)
        job.update(status="failed", failure_kind="agent", end_time=now, attempts=1)
    write_jobs(campaign.manager.queue_file, jobs)
    expect(sorted(campaign.turn() for _ in range(2)), ["cilrs", "tcp"], "agents of the next two jobs")


# ---------------------------------------------------------- operator retries


# Failures of the infrastructure are repeated until the attempts are used up, so
# after an outage the jobs to repeat are the ones with many attempts. `retry` left
# exactly those alone, without saying so.
def test_retry_takes_jobs_that_used_up_their_attempts(manager, slow, capsys):
    for _ in range(3):
        evaluate(manager, routes([SIM_CRASH]), rc=255)
    (job,) = read_jobs(manager.queue_file)
    expect((job["status"], job["attempts"]), ("failed", 3), "job after the outage")
    expect(manager.retry_failed(max_attempts=3), 0, "jobs reset with an explicit limit")
    assert "Left 1 failed jobs as they are" in capsys.readouterr().out
    expect(manager.retry_failed(), 1, "jobs reset without a limit")
    assert evaluate(manager, checkpoint(1, 1)) == 0
    (job,) = read_jobs(manager.queue_file)
    expect((job["status"], job["attempts"]), ("completed", 4), "job after the repair")
