"""The per-node coordinator (the real continuous_collection_persistent.sh and
launch_metrics_daemon.sh) around inert workers, servers and scheduler: what it
cleans up when it exits, and when it ends a run that can no longer make progress."""

import json
import os
import shutil
import signal
import subprocess
import time

import pytest
from audit_support import ROOT, expect

NODE = "node-A"

RECORD = """\
import json, os, sys
from pathlib import Path
with (Path(os.environ["PROJECT_ROOT"]) / "{name}").open("a") as handle:
    handle.write(json.dumps(sys.argv[1:]) + "\\n")
"""

DAEMON = """\
import os, time
from pathlib import Path
Path(os.environ["PROJECT_ROOT"], "daemon_pid").write_text(str(os.getpid()))
time.sleep(120)
"""

HEALTHY = 'touch "$PROJECT_ROOT/worker_started"\nexec sleep 120\n'
GIVES_UP = "exit 75\n"   # what the worker does after repeated fast failures


def wait_for(condition, what, timeout=15):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for {what}")


def gone(pid):
    try:
        with open(f"/proc/{pid}/stat") as handle:
            return handle.read().rsplit(")", 1)[1].split()[0] == "Z"
    except OSError:
        return True


class Coordinator:
    def __init__(self, root, worker):
        self.root, self.state, self.process = root, root / "state", None
        for name in ("continuous_collection_persistent.sh", "launch_metrics_daemon.sh"):
            shutil.copyfile(ROOT / name, root / name)
        (root / "persistent_carla_worker.sh").write_text(worker)
        (root / "metrics_daemon.py").write_text(DAEMON)
        (root / "carla_server_manager.py").write_text(RECORD.format(name="server_calls"))
        (root / "manage_continuous.py").write_text(RECORD.format(name="scheduler_calls"))
        self.state.mkdir()
        self.queue(pending=1)

    def queue(self, pending=0, running_here=0):
        jobs = [{"status": "pending"}] * pending + [{"status": "running", "node": NODE}] * running_here
        scratch = self.state / "job_queue.json.new"
        scratch.write_text(json.dumps({"jobs": jobs}))
        os.replace(scratch, self.state / "job_queue.json")

    def start(self, **extra):
        env = dict(
            os.environ, PROJECT_ROOT=str(self.root), STATE_DIR=str(self.state), LOG_DIR=str(self.root / "logs"),
            SLURMD_NODENAME=NODE, SLURM_NODEID="0", GPUS_PER_NODE="2", WATCHDOG_ENABLED="0",
            COORDINATOR_POLL_SEC="0.1", **{key: str(value) for key, value in extra.items()},
        )
        with open(self.root / "coordinator.out", "w") as out:
            self.process = subprocess.Popen(
                ["bash", str(self.root / "continuous_collection_persistent.sh")],
                env=env, cwd=self.root, stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
            )
        return self

    def started(self):
        wait_for(lambda: (self.root / "worker_started").exists() and (self.root / "daemon_pid").exists(),
                 "the workers and the metrics daemon")
        return self

    def exit_status(self, timeout=15):
        try:
            return self.process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            pytest.fail(f"the coordinator was still running after {timeout}s:\n{self.output}")

    @property
    def running(self):
        return self.process.poll() is None

    @property
    def output(self):
        return (self.root / "coordinator.out").read_text()

    @property
    def daemon(self):
        return int((self.root / "daemon_pid").read_text())

    def calls(self, name):
        path = self.root / name
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def server_commands(self):
        return [" ".join(call[:2]) if call[0] == "stop" else call[0] for call in self.calls("server_calls")]

    def markers(self, directory):
        return sorted(path.name for path in (self.state / directory).glob("*"))

    def kill(self):
        if self.process is not None:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)   # this fixture's own session only
            except ProcessLookupError:
                pass
            self.process.wait()


@pytest.fixture
def coordinator(tmp_path):
    made = []

    def make(worker=HEALTHY):
        made.append(Coordinator(tmp_path, worker))
        return made[-1]

    yield make
    for instance in made:
        instance.kill()


# ---------------------------------------------------------------- what is left behind


# A local run is inside no scheduler job that would reap it: its CARLA servers
# and metrics daemon used to keep running (and holding GPUs) after it finished.
def test_finished_run_stops_its_servers_and_metrics_daemon(coordinator):
    run = coordinator().start().started()
    daemon = run.daemon
    run.queue()                                      # drained
    expect(run.exit_status(), 0, "exit status of a drained run")
    expect(run.server_commands(), ["start", "stop --idle-only"], "server manager calls")
    wait_for(lambda: gone(daemon), "the metrics daemon to end")
    expect(run.markers(".") .count(f"metrics_daemon_{NODE}.pid"), 0, "metrics pid file left behind")


def test_servers_can_be_kept_for_the_next_run(coordinator):
    run = coordinator().start(KEEP_CARLA_SERVERS=1).started()
    run.queue()
    expect(run.exit_status(), 0, "exit status of a drained run")
    expect(run.server_commands(), ["start"], "server manager calls with KEEP_CARLA_SERVERS=1")


@pytest.mark.parametrize("sig,status", [(signal.SIGTERM, 143), (signal.SIGINT, 130), (signal.SIGHUP, 129)])
def test_stop_request_cleans_up_like_a_finished_run(coordinator, sig, status):
    run = coordinator().start().started()
    daemon = run.daemon
    os.kill(run.process.pid, sig)
    expect(run.exit_status(), status, f"exit status after signal {sig}")
    expect(run.server_commands(), ["start", "stop --idle-only"], "server manager calls")
    wait_for(lambda: gone(daemon), "the metrics daemon to end")


# `start --local` waits for a coordinator that names itself as ending, and refuses
# beside one that does not. What an earlier coordinator wrote says nothing about
# this one, which may have been given the same process number.
def test_coordinator_says_that_it_is_ending(coordinator):
    run = coordinator()
    note = run.state / f"coordinator_{NODE}.ending"
    note.write_text("an earlier one\n")
    run.start().started()
    expect(note.exists(), False, "note while the run goes on")
    run.queue()                                      # drained: it ends by itself
    wait_for(note.exists, "the note")
    expect(run.exit_status(), 0, "exit status of a drained run")
    expect(note.read_text().split(), [str(run.process.pid)], "coordinator named in the note")


# `start --local` says "Started" when it reads this line. A coordinator that cannot
# read the queue ends before it has started anything.
@pytest.mark.parametrize("queue_is_readable", [True, False])
def test_coordinator_is_ready_once_it_has_read_the_queue(coordinator, queue_is_readable):
    run = coordinator()
    if queue_is_readable:
        run.start().started()
    else:
        (run.root / "manage_continuous.py").write_text("raise SystemExit('job_queue.json cannot be read')")
        expect(run.start().exit_status(), 1, "exit status")
    expect("[coordinator] ready" in run.output, queue_is_readable, "reported as ready")
    expect((run.root / "worker_started").exists(), queue_is_readable, "workers started")


def test_job_markers_last_as_long_as_the_node_serves_the_job(coordinator):
    run = coordinator()
    (run.state / "slurm_jobs").mkdir()
    (run.state / "slurm_jobs" / "77.submitted").touch()          # written by `start` at submission
    run.start(SLURM_JOB_ID=77, SLURM_JOB_NUM_NODES=1).started()
    expect(run.markers("slurm_jobs"), ["77.node-A", "77.submitted"], "markers while the job runs")
    expect((run.state / "current_slurm_job.txt").read_text().strip(), "77", "latest job on record")
    run.queue()
    run.exit_status()
    expect(run.markers("slurm_jobs"), [], "markers after the node left the job")


# ------------------------------------------------------------------ giving up


# Every worker stopped itself after repeated fast failures. With jobs still
# pending the coordinator used to wait for a drain that could never come,
# holding the allocation idle until its time limit.
def test_run_ends_when_no_worker_is_left(coordinator):
    run = coordinator(GIVES_UP).start()
    expect(run.exit_status(), 1, "exit status with jobs pending and no worker left")
    assert "every worker of this allocation stopped" in run.output
    expect(run.markers("gave_up"), [f"local-{NODE}.{NODE}"], "record of the node giving up")
    expect(run.server_commands(), ["start", "stop --idle-only"], "server manager calls")


def test_one_node_giving_up_does_not_end_a_multi_node_job(coordinator):
    run = coordinator(GIVES_UP).start(SLURM_JOB_ID=77, SLURM_JOB_NUM_NODES=2)
    wait_for(lambda: run.markers("gave_up") == ["77.node-A"], "this node to record that it gave up")
    time.sleep(0.8)                                  # several polls
    expect(run.running, True, "coordinator alive while the other node still works")
    (run.state / "gave_up" / "77.node-B").touch()
    expect(run.exit_status(), 1, "exit status once every node gave up")


def test_markers_of_an_earlier_start_of_the_same_job_do_not_count(coordinator):
    run = coordinator()
    (run.state / "gave_up").mkdir()
    for node in ("node-A", "node-B"):
        (run.state / "gave_up" / f"77.{node}").touch()           # before the job was requeued
    (run.state / "gave_up" / "78.node-A").touch()                # another allocation's
    run.start(SLURM_JOB_ID=77, SLURM_JOB_NUM_NODES=2).started()
    time.sleep(0.8)
    expect(run.running, True, "coordinator of the restarted job")
    expect(run.markers("gave_up"), ["78.node-A"], "markers after the restart")
    run.queue()
    expect(run.exit_status(), 0, "exit status of the drained run")


# Rows still marked running here belong to an evaluator that outlived its
# worker or to one that died with it. They are reclaimed, not abandoned.
def test_rows_still_running_here_are_reclaimed_before_giving_up(coordinator):
    run = coordinator(GIVES_UP)
    run.queue(pending=0, running_here=1)
    run.start()
    wait_for(lambda: len(run.calls("scheduler_calls")) >= 3, "reclaim calls for the orphaned row")
    expect(run.running, True, "coordinator while a row is still running here")
    expect(run.markers("gave_up"), [], "give-up markers while a row is still running here")
    expect({tuple(call) for call in run.calls("scheduler_calls")}, {("reclaim", "--stale-hours", "0")}, "scheduler calls")
    run.queue(pending=1)                             # reclaim returned it to the queue
    expect(run.exit_status(), 1, "exit status once only pending jobs are left")


def test_finished_queue_is_a_clean_exit_even_without_workers(coordinator):
    run = coordinator(GIVES_UP)
    run.queue()
    expect(run.start().exit_status(), 0, "exit status with nothing left to do")
    expect(run.markers("gave_up"), [], "give-up markers")


# ------------------------------------------------------- scheduler lock found broken


def test_no_start_while_a_lock_overlap_is_on_record(coordinator):
    run = coordinator()
    (run.state / "lock_violation.json").write_text("{}")
    (run.state / "slurm_jobs").mkdir()
    (run.state / "slurm_jobs" / "77.submitted").touch()
    expect(run.start(SLURM_JOB_ID=77).exit_status(), 1, "exit status with a lock overlap on record")
    expect((run.root / "worker_started").exists(), False, "workers started")
    expect(run.calls("server_calls"), [], "server manager calls")
    expect(run.markers("slurm_jobs"), [], "job markers left behind")
    assert "fs_lock_selftest.py" in run.output


def test_run_stops_when_a_lock_overlap_is_recorded(coordinator):
    run = coordinator().start().started()
    (run.state / "lock_violation.json").write_text("{}")
    expect(run.exit_status(), 1, "exit status after a lock overlap was recorded")
    expect(run.server_commands(), ["start", "stop --idle-only"], "server manager calls")
    assert "not to be exclusive" in run.output
