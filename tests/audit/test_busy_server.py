"""A CARLA server that an earlier evaluation still drives on: `stop` ends the workers but
lets running evaluations finish. Real worker and evaluator processes, a stand-in simulator."""

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from audit_support import ROOT, ROUTE, checkpoint, expect, goes_on, read_jobs, spawn, wait_until, write_jobs
from hpc_metrics import utc_now

EVALUATOR = """\
import os, sys, time
from pathlib import Path
here, output = Path(__file__).parent, Path(sys.argv[sys.argv.index("--checkpoint") + 1])
with open(here / "started", "a") as log:
    log.write(str(output) + "\\n")
deadline = time.monotonic() + 20
while not (here / "finish").exists() and time.monotonic() < deadline:
    time.sleep(0.02)
output.write_text((here / "result.json").read_text())
"""


class Node:
    """One GPU: a listening socket for its CARLA server, and workers started by `run`."""

    def __init__(self, root, manager, server):
        self.root, self.manager, self.server, self.port = root, manager, server, server.getsockname()[1]
        (root / "leaderboard_evaluator.py").write_text(EVALUATOR)
        (root / "result.json").write_text(json.dumps(checkpoint(1, 1)))

    def run(self):
        """One turn of the worker loop in a process of its own."""
        return subprocess.Popen(
            [sys.executable, str(ROOT / "manage_continuous.py"), "--state-dir", str(self.manager.state_dir),
             "run", "--port", str(self.port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def drives(self):
        """Evaluations started so far, by output directory."""
        log = self.root / "started"
        return log.read_text().split() if log.exists() else []

    def leave_one_running(self):
        """A worker starts a job and is killed; its evaluation goes on."""
        worker = self.run()
        try:
            wait_until(self.drives)
        finally:
            worker.kill()
            worker.wait()
        (job,) = [job for job in read_jobs(self.manager.queue_file) if job["status"] == "running"]
        return job

    def finish(self):
        (self.root / "finish").touch()

    def started(self, started_job, seconds_ago):
        """Let a running job have started this long ago."""
        jobs = read_jobs(self.manager.queue_file)
        for job in jobs:
            if job["id"] == started_job["id"]:
                job["start_time"] = (utc_now() - timedelta(seconds=seconds_ago)).isoformat() + "Z"
        write_jobs(self.manager.queue_file, jobs)

    def jobs(self):
        return {job["weather"]: job for job in read_jobs(self.manager.queue_file)}


@pytest.fixture
def node(tmp_path, monkeypatch):
    import hpc_metrics
    import manage_continuous

    monkeypatch.setattr(manage_continuous, "evaluations_on_port", hpc_metrics.evaluations_on_port)
    monkeypatch.setenv("DEAD_SERVER_BACKOFF_SEC", "0")
    monkeypatch.setenv("EVAL_CMD_TEMPLATE", f'exec "{sys.executable}" "{tmp_path}/leaderboard_evaluator.py" '
                                            '--checkpoint "{CHECKPOINT}" --port "{PORT}"')
    manager = manage_continuous.ContinuousManager(tmp_path / "state")
    assert manager.reset_queue(["tcp"], [0, 1], [ROUTE]) == 2
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(64)
        port = listener.getsockname()[1]
        yield Node(tmp_path, manager, listener)
        for pid in hpc_metrics.evaluators_on_port(port):     # only this test's evaluators use its port
            os.killpg(os.getpgid(pid), signal.SIGKILL)


# The server's port answers while an evaluation runs, and that was all the
# scheduler asked: after a `stop` and a new `start` two evaluators loaded their
# maps into one simulation and both ticked it.
def test_no_job_is_started_beside_an_earlier_evaluation(node):
    node.leave_one_running()
    expect(node.manager.run_next_job(port=node.port), 3, "exit status that tells the worker to try again later")
    expect(len(node.drives()), 1, "evaluations started on the server")
    expect(sorted(job["status"] for job in node.jobs().values()), ["pending", "running"], "queue meanwhile")
    expect((node.manager.state_dir / "restart").exists(), False, "server restart requested under a running drive")
    health = json.loads((node.manager.state_dir / "health" / "node-A_gpu0.json").read_text())
    assert health["status"] == "busy" and "earlier evaluation" in health["message"]


def test_the_earlier_job_is_settled_before_the_next_one_starts(node):
    earlier = node.leave_one_running()
    node.finish()
    wait_until(lambda: not node.manager._attempt_is_live(earlier))
    expect(node.manager.run_next_job(port=node.port), 0, "exit status of the next job")
    jobs = node.jobs()
    expect([jobs[w]["status"] for w in (0, 1)], ["completed", "completed"], "both jobs")
    expect((jobs[earlier["weather"]]["attempts"], len(node.drives())), (1, 2), "attempts of the first job, drives")


def test_an_earlier_job_that_died_is_run_again(node):
    earlier = node.leave_one_running()
    import hpc_metrics

    (pid,) = hpc_metrics.evaluators_on_port(node.port)
    os.killpg(os.getpgid(pid), signal.SIGKILL)
    wait_until(lambda: not node.manager._attempt_is_live(earlier))
    node.finish()
    for _ in range(2):
        expect(node.manager.run_next_job(port=node.port), 0, "exit status of a following job")
    expect([job["status"] for job in node.jobs().values()], ["completed"] * 2, "both jobs")
    expect(node.jobs()[earlier["weather"]]["attempts"], 2, "attempts of the job that died")


# The worker that kept JOB_TIMEOUT_SEC is gone. Nothing would end a drive that
# goes on for days, and now a whole GPU waits for it.
def test_the_time_limit_still_holds_for_an_earlier_evaluation(node, monkeypatch):
    monkeypatch.setenv("JOB_TIMEOUT_SEC", "3600")
    earlier = node.leave_one_running()
    node.started(earlier, 3600)                     # its own worker would be ending it just now
    expect(node.manager.run_next_job(port=node.port), 3, "exit status while the server is in use")
    time.sleep(0.2)
    expect(node.manager._attempt_is_live(earlier), True, "evaluation at the limit left alone")
    node.started(earlier, 3800)
    expect(node.manager.run_next_job(port=node.port), 3, "exit status while the server is in use")
    wait_until(lambda: not node.manager._attempt_is_live(earlier))


# The next run can be started with another limit. `stop` promised that the running
# evaluations are left to finish, so each keeps the limit it was started with.
@pytest.mark.parametrize("first,then,allowed,late", [(14400, 3600, 14400, 14600), (600, 14400, 600, 800)],
                         ids=["shorter now", "longer now"])
def test_an_earlier_evaluation_keeps_its_own_time_limit(node, monkeypatch, first, then, allowed, late):
    monkeypatch.setenv("JOB_TIMEOUT_SEC", str(first))
    earlier = node.leave_one_running()
    monkeypatch.setenv("JOB_TIMEOUT_SEC", str(then))
    node.started(earlier, allowed)
    expect(node.manager.run_next_job(port=node.port), 3, "exit status while the server is in use")
    time.sleep(0.2)
    expect(node.manager._attempt_is_live(earlier), True, "evaluation within its own limit left alone")
    node.started(earlier, late)
    expect(node.manager.run_next_job(port=node.port), 3, "exit status while the server is in use")
    wait_until(lambda: not node.manager._attempt_is_live(earlier))


# Only a worker of the same GPU looked for it. After `stop`, the next run can have fewer
# GPUs, or its worker there can have given up; `reclaim` left the evaluation alone, because
# it still held its job's lock.
def test_reclaim_ends_an_evaluation_beyond_its_time_limit(node, monkeypatch, capsys):
    monkeypatch.setenv("JOB_TIMEOUT_SEC", "3600")
    earlier = node.leave_one_running()
    node.started(earlier, 3700)
    expect(node.manager.reclaim_stale(0), (0, 0), "jobs reclaimed at the time limit")
    expect(node.manager._attempt_is_live(earlier), True, "evaluation at the time limit")
    node.started(earlier, 3800)
    with patch.object(node.manager, "node_name", "node-B"):
        expect(node.manager.reclaim_stale(0), (0, 0), "jobs reclaimed by another node")
    expect(node.manager.reclaim_stale(0), (0, 1), "jobs reclaimed as completed and as pending")
    assert f"Job {earlier['id']} has run beyond its time limit" in capsys.readouterr().err
    expect([job["status"] for job in node.jobs().values()], ["pending"] * 2, "jobs")


# It ended by itself and was started again in the same moment: under the same directory,
# but with a time limit of its own.
def test_reclaim_does_not_end_the_next_attempt(node, monkeypatch):
    import manage_continuous

    earlier = node.leave_one_running()
    node.started(earlier, 3800)
    look = manage_continuous.evaluators_of

    def restarted_meanwhile(job_dir):
        jobs = read_jobs(node.manager.queue_file)
        for job in jobs:
            if job["id"] == earlier["id"]:
                job.update(attempt_id="the next one", start_time=utc_now().isoformat() + "Z")
        write_jobs(node.manager.queue_file, jobs)
        return look(job_dir)

    monkeypatch.setattr(manage_continuous, "evaluators_of", restarted_meanwhile)
    node.manager.reclaim_stale(0)
    expect(node.manager._attempt_is_live(earlier), True, "evaluation of the next attempt")


# At the time limit the shell around the evaluator ended with the first signal, and
# that was taken for the end of both. An evaluator that was still there kept the
# simulator, with its job back in the queue and nobody left to end it.
def test_an_evaluator_that_ignores_the_first_signal_ends_with_its_job(node, monkeypatch):
    import hpc_metrics

    (node.root / "leaderboard_evaluator.py").write_text(
        "import signal\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n" + EVALUATOR)
    monkeypatch.setenv("JOB_TIMEOUT_SEC", "1")
    expect(node.manager.run_next_job(port=node.port), 124, "exit status of a job at its time limit")
    expect(len(node.drives()), 1, "evaluations started on the server")
    wait_until(lambda: not hpc_metrics.evaluators_on_port(node.port), seconds=5)


# The evaluator waits for an answer until its client timeout is over: 10 minutes in which the
# GPU idled. The port of a server that has crashed is closed at once. A town of which the
# simulator has only some files can crash it, but not after a route in it was driven.
@pytest.mark.parametrize("routes_driven", [0, 1])
def test_an_evaluation_whose_server_has_crashed_is_ended(node, monkeypatch, capsys, routes_driven):
    import hpc_metrics

    def crash():
        wait_until(node.drives)
        Path(node.drives()[0]).write_text(json.dumps(checkpoint(routes_driven, 2)))
        node.server.close()

    monkeypatch.setattr("manage_continuous._SERVER_CHECK_SEC", 0.1)
    crashing = threading.Thread(target=crash)
    crashing.start()
    expect(node.manager.run_next_job(port=node.port), 69, "exit status of a job that lost its server")
    crashing.join()
    (job,) = [job for job in node.jobs().values() if job.get("attempts")]
    expect((job["status"], job["attempts"], job["failure_kind"], job["exit_code"]), ("pending", 1, "simulator", 69),
           "job")
    expect((node.manager.state_dir / "restart/node-A_gpu0.restart").exists(), True, "server restart requested")
    wait_until(lambda: not hpc_metrics.evaluators_on_port(node.port), seconds=5)
    log = capsys.readouterr().out
    assert f"no CARLA server on 127.0.0.1:{node.port} any more" in log
    expect("Additional towns" in log, routes_driven == 0, "hint that the town may be incomplete")


@pytest.mark.parametrize("looks, status", [("--+--+--", 0), ("+---", 69), ("--+---", 69)])
def test_a_server_is_gone_when_three_looks_in_a_row_do_not_find_it(monkeypatch, looks, status):
    import manage_continuous

    looks = iter(looks)
    answers = iter([subprocess.TimeoutExpired("evaluator", 10)] * 8)

    def wait(timeout):
        if len(waited) == 8:
            return 0
        waited.append(timeout)
        raise next(answers)

    waited = []
    monkeypatch.setattr(manage_continuous, "is_port_open", lambda *_: next(looks) == "+")
    monkeypatch.setattr(manage_continuous.os, "killpg", lambda *_: None)
    ended = manage_continuous._wait_for_evaluator(
        SimpleNamespace(pid=0, wait=wait), {"id": 1, "timeout_sec": 3600}, "127.0.0.1", 41000)
    expect(ended, status, "exit status")


# Another campaign on this machine that uses the same port: not ours to end.
def test_evaluations_of_other_campaigns_are_waited_for_but_never_ended(node, monkeypatch):
    monkeypatch.setenv("JOB_TIMEOUT_SEC", "0")
    other = spawn([sys.executable, "-c", "import time; time.sleep(60)", "leaderboard_evaluator.py",
                   "--port", str(node.port), "--checkpoint", "/elsewhere/results.json"])
    try:
        expect(node.manager.run_next_job(port=node.port), 3, "exit status while the server is in use")
        time.sleep(0.2)
        expect(goes_on(other), True, "the other campaign's evaluator left alone")
        expect([job["status"] for job in node.jobs().values()], ["pending"] * 2, "this campaign's jobs")
    finally:
        other.kill()
        other.wait()
    monkeypatch.delenv("JOB_TIMEOUT_SEC")
    node.finish()
    expect(node.manager.run_next_job(port=node.port), 0, "exit status once the server is free")


# While its container starts there are only the shells around it.
def test_an_evaluation_of_another_campaign_that_is_only_starting_is_waited_for(node, monkeypatch):
    monkeypatch.setenv("HPC_CARLA_CAMPAIGN", "/another/campaign")
    other = spawn(["bash", "-c", f"sleep 60; python3 leaderboard_evaluator.py --port '{node.port}'"])
    monkeypatch.delenv("HPC_CARLA_CAMPAIGN")
    try:
        expect(node.manager.run_next_job(port=node.port), 3, "exit status while the server is in use")
    finally:
        os.killpg(other.pid, signal.SIGKILL)
        other.wait()


# Two workers of one GPU, as after a coordinator was killed and a new run begun. Both found the
# server idle, and each took a job for it.
def test_of_two_workers_one_takes_a_job(node, monkeypatch):
    monkeypatch.setattr(node.manager, "_server_in_use", lambda *place: False)       # a moment ago
    node.leave_one_running()
    expect(node.manager.run_next_job(port=node.port), 2, "exit status of the worker that was slower")
    expect(len(node.drives()), 1, "evaluations started on the server")


# With a container that never starts there was no evaluator to be found and ended, only the
# shells around it. They held the job's lock, so the job could not be run again.
def test_an_evaluation_that_hangs_in_its_container_start_is_ended_too(node, monkeypatch):
    import hpc_metrics

    def starting():
        return [job for job in read_jobs(node.manager.queue_file) if job["status"] == "running"
                and hpc_metrics.evaluators_of(node.manager._output_dir(job))]

    monkeypatch.setenv("EVAL_CMD_TEMPLATE", f"sleep 60; {os.environ['EVAL_CMD_TEMPLATE']}")
    worker = node.run()
    try:
        wait_until(starting)
    finally:
        worker.kill()
        worker.wait()
    (job,) = starting()
    expect(hpc_metrics.evaluators_on_port(node.port), {}, "evaluators that have started")
    node.started(job, 3800)
    expect(node.manager.reclaim_stale(0), (0, 1), "jobs reclaimed as completed and as pending")


# An evaluator is not visible in /proc from another node, but its job's lock is
# held. A lock that is never released (a failed node) must not keep the GPU idle
# for the rest of the run.
def test_a_held_job_lock_is_enough_until_the_time_limit(node, monkeypatch):
    import manage_continuous

    monkeypatch.setattr(manage_continuous, "evaluations_on_port", lambda port: {})
    monkeypatch.setattr(manage_continuous, "evaluators_of", lambda job_dir: {})
    earlier = node.leave_one_running()
    expect(node.manager.run_next_job(port=node.port), 3, "exit status while the lock is held")
    expect(len(node.drives()), 1, "evaluations started on the server")
    (node.root / "leaderboard_evaluator.py").write_text(EVALUATOR.replace("time.monotonic() + 20", "0"))
    node.started(earlier, 3800)
    expect(node.manager.run_next_job(port=node.port), 0, "exit status once no evaluation can hold it any more")


# Only this GPU's jobs are settled here: other nodes' locks may not be visible.
def test_rows_of_other_gpus_are_left_alone(node):
    jobs = read_jobs(node.manager.queue_file)
    jobs[0].update(status="running", node="node-B", gpu=0, attempt_id="b", attempts=1,
                   start_time=utc_now().isoformat() + "Z")
    write_jobs(node.manager.queue_file, jobs)
    node.finish()
    expect(node.manager.run_next_job(port=node.port), 0, "exit status of this GPU's job")
    expect(sorted(job["status"] for job in node.jobs().values()), ["completed", "running"], "queue afterwards")
