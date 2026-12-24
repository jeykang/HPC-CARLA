"""The per-node coordinator (the real continuous_collection_persistent.sh and
launch_metrics_daemon.sh) around inert workers, servers and scheduler: what it
cleans up when it exits, and when it ends a run that can no longer make progress."""

import json
import os
import shutil
import signal
import subprocess
import sys
import time

import pytest
from audit_support import ROOT, expect, spawn

NODE = "node-A"

RECORD = """\
import json, os, sys, time
from pathlib import Path
root = Path(os.environ["PROJECT_ROOT"])
with (root / "{name}").open("a") as handle:
    handle.write(json.dumps(sys.argv[1:]) + "\\n")
(root / "gpus_{name}").write_text(os.environ.get("GPUS_PER_NODE", "not told"))
if sys.argv[1] in ("ensure", "run"):                    # booting a server, driving a job
    scratch = root / (sys.argv[1] + "_pid.new")
    scratch.write_text(str(os.getpid()))
    os.replace(scratch, scratch.with_suffix(""))
    time.sleep(120)
sys.exit((root / "fails").exists())
"""

DAEMON = """\
import os, time
from pathlib import Path
scratch = Path(os.environ["PROJECT_ROOT"], "daemon_pid.new")
scratch.write_text(str(os.getpid()))
os.replace(scratch, scratch.with_suffix(""))
time.sleep(120)
"""

HEALTHY = 'touch "$PROJECT_ROOT/worker_started"\nexec sleep 120\n'
GIVES_UP = "exit 75\n"   # what the worker does after repeated fast failures
RECLAIM = ["reclaim", "--stale-hours", "0", "--quiet"]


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


def heed_signals():
    """Bash cannot trap a signal that was ignored when it started. `nohup pytest` and a script that runs
    pytest in the background would hand such signals on."""
    for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, signal.SIG_DFL)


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

    def queue(self, pending=0, running_here=0, since=0, node=NODE):
        """`since`: for how many seconds the running ones have been running, with a limit of 600.
        None if the record does not tell."""
        started = since if since is None else time.strftime("%Y-%m-%dT%H:%M:%S.5Z", time.gmtime(time.time() - since))
        jobs = [{"status": "pending"}] * pending + [
            {"status": "running", "node": node, "start_time": started, "timeout_sec": 600}] * running_here
        scratch = self.state / "job_queue.json.new"
        scratch.write_text(json.dumps({"jobs": jobs}))
        os.replace(scratch, self.state / "job_queue.json")

    def start(self, **extra):
        self.process = self.launch(**extra)
        return self

    def launch(self, **extra):
        settings = dict(
            PROJECT_ROOT=self.root, STATE_DIR=self.state, LOG_DIR=self.root / "logs",
            SLURMD_NODENAME=NODE, SLURM_NODEID=0, GPUS_PER_NODE=2, WATCHDOG_ENABLED=0, COORDINATOR_POLL_SEC=0.1,
        )
        settings.update(extra)
        env = dict(os.environ, **{key: str(value) for key, value in settings.items()})
        with open(self.root / "coordinator.out", "a") as out:
            return subprocess.Popen(
                ["bash", str(self.root / "continuous_collection_persistent.sh")],
                env=env, cwd=self.root, stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
                preexec_fn=heed_signals,
            )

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


# SLURM ends a job with SIGTERM when it puts it back in its queue, and starts it again
# under the same number. Without a marker, `stop` did not find it in between. The script of
# a batch job can also call `start --local`, which was taken for an interactive session.
@pytest.mark.parametrize("by_hand", [{}, {"COORDINATOR_ALONE": 1}], ids=["batch job", "start --local"])
def test_job_marker_outlives_a_stop_signal(coordinator, by_hand):
    run = coordinator()
    (run.state / "slurm_jobs").mkdir()
    (run.state / "slurm_jobs" / "77.submitted").touch()
    run.start(SLURM_JOB_ID=77, SLURM_JOB_NUM_NODES=1, **by_hand).started()
    os.kill(run.process.pid, signal.SIGTERM)
    expect(run.exit_status(), 143, "exit status after the signal")
    expect(run.markers("slurm_jobs"), ["77.node-A", "77.submitted"], "markers after the signal")


# The scheduler, the workers and the servers of the run carry its name, however it was
# started. `stop` finds them by it if the coordinator has been killed.
def test_everything_the_run_starts_carries_its_name(coordinator):
    run = coordinator().start().started()
    worker = int((run.root / "daemon_pid").read_text())
    environment = open(f"/proc/{worker}/environ", "rb").read().split(b"\0")
    expect(f"HPC_CARLA_CAMPAIGN={run.state.resolve()}".encode() in environment, True, "the name in a process of the run")


# The run was over while one worker was still starting a server. That process went on,
# took the stop of its server for a failed boot, and started another one, which stayed.
# (What records a job that still drives has to go on.)
@pytest.mark.parametrize("child, script, goes_on", [
    ("ensure", "carla_server_manager.py", False), ("run", "manage_continuous.py", True)])
def test_no_server_is_started_after_the_run(coordinator, child, script, goes_on):
    run = coordinator(f'python3 "$PROJECT_ROOT/{script}" {child} --gpu $GPU_ID | cat\nsleep 120\n')
    run.start(GPUS_PER_NODE=1)
    wait_for((run.root / f"{child}_pid").exists, "the worker's child")
    pid = int((run.root / f"{child}_pid").read_text())
    try:
        run.queue()                                  # drained
        expect(run.exit_status(), 0, "exit status of a drained run")
        time.sleep(0.3)
        expect(not gone(pid), goes_on, f"`{child}` still running after the run")
    finally:
        if not gone(pid):
            os.kill(pid, signal.SIGKILL)


# The number of GPUs came from LOCAL_GPUS and stayed in the script. The server manager
# assumed 8, and spread them over the devices in another way than the workers.
def test_every_part_is_told_the_number_of_gpus(coordinator):
    run = coordinator().start(GPUS_PER_NODE="", LOCAL_GPUS=2).started()
    ((_, _, gpus, *_),) = run.calls("server_calls")
    expect(gpus, "0,1", "GPUs to start servers for")
    expect((run.root / "gpus_server_calls").read_text(), "2", "GPUS_PER_NODE seen by the server manager")


# ------------------------------------------------- faults that must not end the run


# Each of these ended the coordinator, and with it every worker of the node.
@pytest.mark.parametrize("fault", ["metrics daemon", "log", "one reclaim", "one look at the queue"])
def test_run_goes_on_after_a_fault_beside_it(coordinator, fault):
    run = coordinator()
    if fault == "metrics daemon":
        (run.root / "launch_metrics_daemon.sh").write_text("exit 1\n")
    elif fault == "log":
        (run.root / "logs").mkdir()
        (run.root / "logs" / f"coordinator_{NODE}.log").symlink_to("/dev/full")
    run.start()
    wait_for((run.root / "worker_started").exists, "the workers")
    if fault == "one reclaim":                       # the last jobs run, and the queue cannot be read
        (run.root / "fails").touch()
        run.queue(running_here=1)
        wait_for(lambda: len(run.calls("scheduler_calls")) >= 3, "reclaim calls")
    elif fault == "one look at the queue":
        (run.state / "job_queue.json").write_text("{")
    time.sleep(0.5)
    expect(run.running, True, f"coordinator after a fault of the {fault}")
    run.queue()
    expect(run.exit_status(), 0, "exit status of the drained run")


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


# `start --local` inside a job of two nodes: the other one has no coordinator. A run that
# no worker could go on with waited for it to give up, too, until the job's time limit.
def test_a_run_started_by_hand_does_not_wait_for_the_other_nodes_of_its_job(coordinator):
    run = coordinator(GIVES_UP).start(SLURM_JOB_ID=77, SLURM_JOB_NUM_NODES=2, COORDINATOR_ALONE=1)
    expect(run.exit_status(), 1, "exit status with jobs pending and no worker left")
    expect((run.markers("gave_up"), run.markers("slurm_jobs")), ([f"local-{NODE}.{NODE}"], []),
           "record of the node giving up, marker of the job")


# SLURM starts a job that it had put back in its queue under the same number, and
# sets SLURM_RESTART_COUNT. (Where that does not arrive, the markers are old ones.)
@pytest.mark.parametrize("counted", [True, False])
def test_markers_of_an_earlier_start_of_the_same_job_do_not_count(coordinator, counted):
    run = coordinator()
    (run.state / "gave_up").mkdir()
    for node in ("node-A", "node-B"):
        marker = run.state / "gave_up" / f"77.{node}"            # before the job was requeued
        marker.touch()
        if not counted:
            os.utime(marker, (time.time() - 3600,) * 2)
    (run.state / "gave_up" / "78.node-A").touch()                # another allocation's
    (run.state / "gave_up" / "770.node-A").touch()
    run.start(SLURM_JOB_ID=77, SLURM_JOB_NUM_NODES=2, SLURM_RESTART_COUNT=1 if counted else "").started()
    time.sleep(0.8)
    expect(run.running, True, "coordinator of the restarted job")
    expect(run.markers("gave_up"), ["770.node-A", "78.node-A"], "markers after the restart")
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
    expect({tuple(call[:3]) for call in run.calls("scheduler_calls")}, {("reclaim", "--stale-hours", "0")}, "scheduler calls")
    run.queue(pending=1)                             # reclaim returned it to the queue
    expect(run.exit_status(), 1, "exit status once only pending jobs are left")


# While jobs are pending, that is left to a worker that finds none to start. Without a
# worker nobody would have done it, and the run does not end while the row is there.
def test_rows_running_here_are_reclaimed_beside_pending_jobs_if_no_worker_is_left(coordinator):
    run = coordinator(GIVES_UP)
    run.queue(pending=1, running_here=1)
    run.start()
    wait_for(lambda: RECLAIM in run.calls("scheduler_calls"), "a reclaim call")
    expect((run.running, run.markers("gave_up")), (True, []), "run while a row is still running here")
    run.queue(pending=2)
    expect(run.exit_status(), 1, "exit status once only pending jobs are left")


def parked(run, gpu, seconds, last_try=0, reason="CARLA failed to boot 3x on rpc 2000"):
    """GPU without a server for so many seconds, the last failed start of one `last_try` seconds ago."""
    (run.state / "parked").mkdir(exist_ok=True)
    (run.state / "parked" / f"{NODE}_gpu{gpu}.parked").write_text(json.dumps({
        "reason": reason, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - last_try)),
        "since": time.time() - seconds}))


# With an image or a driver that cannot start CARLA, every GPU is parked and its worker
# tries again every five minutes. That never counted as giving up.
def test_run_ends_when_no_gpu_has_had_a_server_for_long(coordinator):
    run = coordinator().start().started()
    parked(run, 0, 3000)
    time.sleep(0.5)
    expect((run.running, run.markers("gave_up")), (True, []), "run while the other GPU works")
    parked(run, 1, 60)
    time.sleep(0.5)
    expect((run.running, run.markers("gave_up")), (True, []), "run while the other GPU is parked for a minute")
    parked(run, 1, 3000)
    expect(run.exit_status(), 1, "exit status with no server on any GPU for 50 minutes")
    assert "no usable CARLA server on gpu 0 1" in run.output


# SLURM can suspend the job, or its filesystem can hang. After an hour of that every GPU
# seemed to have had no server for so long, although its worker was just about to try.
def test_a_parked_gpu_gets_its_next_try_after_a_standstill(coordinator):
    run = coordinator().start(GPUS_PER_NODE=1).started()
    parked(run, 0, 3000, last_try=2900)
    time.sleep(0.5)
    expect(run.running, True, "run before the next try")
    parked(run, 0, 3000)
    expect(run.exit_status(), 1, "exit status after it has failed, too")


# A server that starts, but dies before each job. Its worker has tried nine times, over half
# an hour, when it says so. It stopped then, and the GPU was lost for the rest of the run.
def test_a_gpu_whose_servers_die_does_not_count(coordinator):
    run = coordinator()
    (run.state / "parked").mkdir()
    for gpu in (0, 1):                               # of an earlier run
        (run.state / "parked" / f"{NODE}_gpu{gpu}.dying").touch()
    run.start(PARK_GIVE_UP_SEC=0).started()
    time.sleep(0.5)
    expect((run.running, run.markers("parked")), (True, []), "run and marks after a new start")
    (run.state / "parked" / f"{NODE}_gpu0.dying").touch()
    time.sleep(0.5)
    expect(run.running, True, "run while the other GPU works")
    (run.state / "parked" / f"{NODE}_gpu1.dying").touch()
    run.queue(pending=1, running_here=1)
    time.sleep(0.5)
    expect(run.running, True, "run while such a GPU drives a job after all")
    run.queue(pending=2)
    expect(run.exit_status(), 1, "exit status")
    assert "no usable CARLA server on gpu 0 1" in run.output


@pytest.mark.parametrize("patience, ends", [("0", False), ("100", True), ("45m", False)])
def test_how_long_to_wait_for_a_server(coordinator, patience, ends):
    run = coordinator().start(GPUS_PER_NODE=1, PARK_GIVE_UP_SEC=patience).started()
    parked(run, 0, 600)
    if ends:
        expect(run.exit_status(), 1, f"exit status with PARK_GIVE_UP_SEC={patience}")
    else:
        time.sleep(0.5)
        expect(run.running, True, f"coordinator with PARK_GIVE_UP_SEC={patience}")


# A node says that it gave up while the others still work. If its GPU then starts a
# server after all, it is back in the run.
def test_a_gpu_that_comes_back_counts_again(coordinator):
    run = coordinator().start(GPUS_PER_NODE=1, SLURM_JOB_ID=77, SLURM_JOB_NUM_NODES=2).started()
    parked(run, 0, 3000)
    wait_for(lambda: run.markers("gave_up") == ["77.node-A"], "this node to record that it gave up")
    (run.state / "parked" / f"{NODE}_gpu0.parked").unlink()
    wait_for(lambda: run.markers("gave_up") == [], "this node to take that back")
    expect(run.running, True, "coordinator")


# The records of an earlier run said nothing about this one, but would have ended it.
def test_a_new_run_gives_every_gpu_a_new_chance(coordinator):
    run = coordinator()
    parked(run, 0, 90000)
    parked(run, 1, 90000)
    run.start().started()
    time.sleep(0.5)
    expect((run.running, run.markers("parked")), (True, []), "run and parked GPUs after a new start")


# The nodes of a job end together, once each has said that it cannot go on. One whose
# coordinator had failed said nothing, and the others waited for the time limit.
@pytest.mark.parametrize("fault", ["queue cannot be read", "node taken by another run"])
def test_a_node_that_fails_does_not_keep_the_others_waiting(coordinator, fault):
    run = coordinator()
    if fault == "queue cannot be read":
        (run.root / "fails").touch()
        run.start(SLURM_JOB_ID=77, SLURM_JOB_NUM_NODES=2)
        expect(run.exit_status(), 1, "exit status")
    else:
        run.start(SLURM_JOB_ID=76).started()
        expect(run.launch(SLURM_JOB_ID=77, SLURM_JOB_NUM_NODES=2).wait(timeout=15), 1, "exit status of the second")
        expect(run.running, True, "first coordinator")
    expect(run.markers("gave_up"), ["77.node-A"], "record of the node that failed")


# A second `start --local` on the same node must not end the first run.
def test_a_second_local_run_leaves_the_first_alone(coordinator):
    run = coordinator().start().started()
    expect(run.launch().wait(timeout=15), 1, "exit status of the second coordinator")
    time.sleep(0.5)
    expect((run.running, run.markers("gave_up")), (True, []), "first run after the second start")


# Only node 0 looked for jobs whose process was gone. With its coordinator gone as well,
# the others waited for such a job until the time limit.
def test_every_node_looks_after_the_last_jobs(coordinator):
    run = coordinator()
    run.queue(pending=1)
    run.start(SLURM_JOB_ID=77, SLURM_JOB_NUM_NODES=2, SLURM_NODEID=1).started()
    expect(run.calls("scheduler_calls"), [], "scheduler calls while jobs are pending")
    run.queue(running_here=1, node="node-B")
    wait_for(lambda: run.calls("scheduler_calls"), "a reclaim call from node 1")
    expect(run.calls("scheduler_calls")[0], RECLAIM, "scheduler call")


# `stop` leaves an evaluation that is running. If it hangs, and the next run has no worker
# on its GPU, nothing ended it at its time limit.
def test_an_evaluation_beyond_its_time_limit_is_looked_after(coordinator):
    run = coordinator()
    run.queue(pending=1, running_here=1, since=700)
    run.start().started()
    time.sleep(0.5)
    expect(len(run.calls("scheduler_calls")), 1, "calls while its worker may still be ending it")
    run.queue(pending=1, running_here=1, since=800, node="node-B")
    time.sleep(0.5)
    expect(len(run.calls("scheduler_calls")), 1, "calls about an evaluation on another node")
    run.queue(pending=1, running_here=1, since=800)
    wait_for(lambda: RECLAIM in run.calls("scheduler_calls"), "a reclaim call")


# A row whose start time cannot be read would never be late.
def test_an_evaluation_without_a_start_time_is_looked_after(coordinator):
    run = coordinator().start().started()
    run.queue(pending=1, running_here=1, since=None)
    wait_for(lambda: RECLAIM in run.calls("scheduler_calls"), "a reclaim call")


# Without workers and without a readable queue there was nothing to wait for either.
def test_run_ends_when_the_queue_stays_unreadable_and_no_worker_is_left(coordinator):
    run = coordinator(GIVES_UP)
    run.start()
    (run.state / "job_queue.json").write_text("{")
    expect(run.exit_status(), 1, "exit status")


# Neither was there when the rows that are left cannot be settled, because the disk of the
# state directory is full, or the history of the campaign cannot be read.
def test_run_ends_when_the_last_rows_cannot_be_reclaimed_and_no_worker_is_left(coordinator):
    run = coordinator(GIVES_UP)
    run.queue(running_here=1)
    evaluation = spawn([sys.executable, "-c", "import time; time.sleep(60)", "leaderboard_evaluator.py", "--port", "41100"])
    try:
        run.start(BASE_RPC_PORT=41000)
        wait_for(lambda: RECLAIM in run.calls("scheduler_calls"), "a reclaim call")
        (run.root / "fails").touch()
        time.sleep(1.5)
        expect((run.running, run.markers("gave_up")), (True, []), "run while an evaluation goes on here")
    finally:
        evaluation.kill()
        evaluation.wait()
    expect(run.exit_status(), 1, "exit status")
    assert "0 job(s) are still pending and 1 marked running" in run.output


# An evaluator that hangs in the kernel cannot be ended. It keeps its job, which every
# worker then passed over, and the allocation waited for that job until its time limit.
def test_run_ends_when_nothing_moves_any_more(coordinator):
    run = coordinator().start(PARK_GIVE_UP_SEC=1.5).started()
    for _ in range(12):                              # work goes on
        run.queue(pending=1)
        time.sleep(0.2)
    expect(run.running, True, "run while the queue changes")
    run.queue(pending=1, running_here=1, since=600)
    time.sleep(2.5)
    expect(run.running, True, "run while a job within its time limit is driven")
    before = time.monotonic()
    run.queue(pending=1, running_here=1, since=800)
    expect(run.exit_status(), 1, "exit status")
    assert time.monotonic() - before > 1.2, "the run ended at once"
    assert "no job has started or ended for 1.5s or more" in run.output


# Of the time between two looks only a part counts, see below. With long pauses between
# them that was far less than had passed, and the run ended hours later than it should.
def test_a_long_pause_between_two_looks_counts_in_full(coordinator):
    run = coordinator().start(PARK_GIVE_UP_SEC=1.5, COORDINATOR_POLL_SEC=1).started()
    expect(run.exit_status(), 1, "exit status")
    expect(run.output.count("pending=1 running=0") <= 3, True, "three looks at most, one second apart")


# Everything on a node can stand still for longer than that: SLURM has suspended the job, or
# a shared filesystem hangs. All jobs are over their time limit then. The coordinator took
# the whole time for one in which nothing had moved, and ended the run while its workers
# were about to go on.
def test_run_goes_on_after_a_standstill_of_the_node(coordinator):
    def looks():
        return run.output.count("pending=1 running=1")

    run = coordinator().start(PARK_GIVE_UP_SEC=4).started()
    run.queue(pending=1, running_here=1, since=718)          # over its limit in two seconds
    wait_for(looks, "a look at the running job")
    os.killpg(run.process.pid, signal.SIGSTOP)
    time.sleep(5)
    before = looks()
    os.killpg(run.process.pid, signal.SIGCONT)
    wait_for(lambda: not run.running or looks() > before + 1, "two looks after the standstill")
    run.queue(pending=1)                                     # its worker has put the job back
    time.sleep(1)
    expect(run.running, True, f"run after the standstill ({run.output[-300:]})")
    run.queue()
    expect(run.exit_status(), 0, "exit status of the drained run")


def test_run_waits_for_ever_if_told_so(coordinator):
    run = coordinator().start(PARK_GIVE_UP_SEC=0).started()
    time.sleep(1)
    expect(run.running, True, "run with PARK_GIVE_UP_SEC=0")


# The GPU has its own time, counted from when it lost its server.
def test_a_gpu_that_waits_for_a_server_is_given_its_time(coordinator):
    run = coordinator().start(PARK_GIVE_UP_SEC=1).started()
    parked(run, 1, -2, last_try=-2)                  # in two seconds
    time.sleep(2)
    expect(run.running, True, "run while a GPU still waits for a server")
    expect(run.exit_status(), 1, "exit status")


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
