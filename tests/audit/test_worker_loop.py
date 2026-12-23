"""The per-GPU worker loop (the real persistent_carla_worker.sh) around a scripted
scheduler: what it does with each exit code, and when it stops taking jobs."""

import json
import os
import shutil
import socket
import subprocess
import sys

import pytest
from audit_support import ROOT, expect, spawn

NODE = "node-A"

SCHEDULER = """\
import os, sys
from pathlib import Path
root = Path(os.environ["PROJECT_ROOT"])
if sys.argv[1] == "run":
    plan = (root / "plan").read_text().split()
    runs = root / "runs"
    taken = len(runs.read_text().split()) if runs.exists() else 0
    with runs.open("a") as handle:
        handle.write("job\\n")
    sys.exit(int(plan[min(taken, len(plan) - 1)]))
"""

SERVER_MANAGER = """\
import json, os, sys
from pathlib import Path
root = Path(os.environ["PROJECT_ROOT"])
with (root / "server_calls").open("a") as handle:
    handle.write(json.dumps(sys.argv[1:]) + "\\n")
for parked in (Path(os.environ["STATE_DIR"]) / "parked").glob("*.parked"):
    parked.unlink()          # the server came back
"""


class Worker:
    def __init__(self, root):
        self.root, self.state, self.logs = root, root / "state", root / "logs"
        shutil.copyfile(ROOT / "persistent_carla_worker.sh", root / "persistent_carla_worker.sh")
        (root / "manage_continuous.py").write_text(SCHEDULER)
        (root / "carla_server_manager.py").write_text(SERVER_MANAGER)
        for name in ("restart", "parked"):
            (self.state / name).mkdir(parents=True)

    def run(self, plan, **knobs):
        """Run the loop over the scripted exit codes; the last one repeats."""
        (self.root / "plan").write_text(plan)
        env = dict(
            os.environ, PROJECT_ROOT=str(self.root), STATE_DIR=str(self.state), LOG_DIR=str(self.logs),
            SLURMD_NODENAME=NODE, GPU_ID="0", FAST_FAIL_BACKOFF_SEC="0",
            **{key: str(value) for key, value in knobs.items()},
        )
        # A loop that never stops is the defect under test: bound it.
        done = subprocess.run(
            ["bash", str(self.root / "persistent_carla_worker.sh")],
            env=env, cwd=self.root, capture_output=True, text=True, timeout=60,
        )
        self.output = done.stdout + done.stderr
        return done.returncode

    @property
    def jobs_taken(self):
        runs = self.root / "runs"
        return len(runs.read_text().split()) if runs.exists() else 0

    @property
    def pauses(self):
        return self.output.count("pausing")

    @property
    def heartbeat(self):
        return json.loads((self.state / "health" / f"{NODE}_gpu0.json").read_text())

    @property
    def server_calls(self):
        calls = self.root / "server_calls"
        return [json.loads(line) for line in calls.read_text().splitlines()] if calls.exists() else []


@pytest.fixture
def worker(tmp_path):
    return Worker(tmp_path)


# Every job fails within seconds (broken container, checkout or GPU). The worker
# used to take the next job straight away, for as long as the queue had any.
def test_fast_failing_worker_stops_and_leaves_the_queue(worker):
    try:
        code = worker.run("1", FAST_FAIL_LIMIT=2, FAST_FAIL_MAX_BACKOFFS=2)
    except subprocess.TimeoutExpired:
        pytest.fail(f"the worker was still taking jobs after 60s ({worker.jobs_taken} taken)")
    expect(code, 75, "worker exit status after repeated fast failures")
    # two failures, a pause, one probe, a pause, one probe, stop
    expect((worker.jobs_taken, worker.pauses), (4, 2), "jobs taken and pauses before stopping")
    expect(worker.heartbeat["status"], "failed", "heartbeat left for the monitor")
    assert "failed within" in worker.heartbeat["message"]


def test_a_job_that_ran_clears_the_count(worker):
    code = worker.run("1 0 1 0 1 0 1 1 130", FAST_FAIL_LIMIT=2, FAST_FAIL_MAX_BACKOFFS=2)
    expect((code, worker.jobs_taken, worker.pauses), (130, 9, 1), "exit, jobs and pauses with failures spread out")


def test_failures_of_jobs_that_ran_are_not_counted(worker):
    # FAST_FAIL_SEC=0: no failure is quick enough to count.
    code = worker.run("1 1 1 1 1 1 130", FAST_FAIL_LIMIT=2, FAST_FAIL_SEC=0)
    expect((code, worker.jobs_taken, worker.pauses), (130, 7, 0), "exit, jobs and pauses for slow failures")


def test_unreachable_server_and_timeouts_are_not_failures_of_the_worker(worker):
    code = worker.run("1 3 3 3 124 1 124 1 130", FAST_FAIL_LIMIT=2)
    expect((code, worker.jobs_taken, worker.pauses), (130, 9, 0), "exit, jobs and pauses")


def test_back_off_can_be_switched_off(worker):
    code = worker.run("1 1 1 1 1 1 1 1 130", FAST_FAIL_LIMIT=0)
    expect((code, worker.jobs_taken, worker.pauses), (130, 9, 0), "exit, jobs and pauses with FAST_FAIL_LIMIT=0")


def test_probing_can_go_on_forever(worker):
    code = worker.run("1 1 1 1 1 1 1 1 1 130", FAST_FAIL_LIMIT=2, FAST_FAIL_MAX_BACKOFFS=0)
    expect((code, worker.jobs_taken), (130, 10), "exit and jobs with FAST_FAIL_MAX_BACKOFFS=0")
    assert worker.pauses >= 6


# The scheduler found its lock held by two processes at once and takes no jobs.
def test_halted_scheduler_stops_the_worker(worker):
    code = worker.run("4")
    expect((code, worker.jobs_taken), (76, 1), "worker exit status and jobs asked for")
    expect(worker.heartbeat["status"], "failed", "heartbeat left for the monitor")
    assert "scheduler halted" in worker.heartbeat["message"]


# A restart flag asks for the server to be REPLACED. Without --force the server
# manager keeps any server whose port still answers, which a hung one does.
def test_restart_flag_replaces_the_server(worker):
    flag = worker.state / "restart" / f"{NODE}_gpu0.restart"
    flag.write_text("2026-01-01T00:00:00Z job 7: simulator failure\n")
    worker.run("130")
    (call,) = worker.server_calls
    expect((call[0], "--force" in call), ("ensure", True), "server manager call for a restart flag")
    expect(flag.exists(), False, "restart flag after the worker handled it")
    assert "job 7: simulator failure" in worker.output


# After `stop` and a new `start`, the worker waits for the evaluations that the earlier
# run left behind. A restart request took their simulator away in mid-drive.
def test_restart_waits_for_an_earlier_evaluation_on_the_server(worker):
    flag = worker.state / "restart" / f"{NODE}_gpu0.restart"
    flag.write_text("operator restart-gpu\n")
    with socket.socket() as unused:                 # a port that no other evaluator can have
        unused.bind(("127.0.0.1", 0))
        port = unused.getsockname()[1]
        earlier = spawn([sys.executable, "-c", "import time; time.sleep(60)", "leaderboard_evaluator.py",
                         "--port", str(port), "--checkpoint", "/elsewhere/results.json"])
        try:
            worker.run("3 3 130", BASE_RPC_PORT=port)
            expect(worker.server_calls, [], "server manager calls while an evaluation uses the server")
            expect(flag.exists(), True, "restart request still on record")
        finally:
            earlier.kill()
            earlier.wait()
        worker.run("130", BASE_RPC_PORT=port)
    (call,) = worker.server_calls
    expect((call[0], "--force" in call), ("ensure", True), "server manager call after the evaluation")
    expect(flag.exists(), False, "restart flag after the worker handled it")


def test_recovery_of_a_parked_gpu_does_not_force(worker):
    (worker.state / "parked" / f"{NODE}_gpu0.parked").write_text("failed to boot")
    worker.run("130")
    (call,) = worker.server_calls
    expect((call[0], "--force" in call), ("ensure", False), "server manager call for a parked GPU")


def test_no_flag_no_server_call(worker):
    worker.run("0 130")
    expect(worker.server_calls, [], "server manager calls without a restart request")
