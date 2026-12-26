"""The operator CLI: which campaign it addresses, what `stop` is allowed to signal
and cancel, and what `start` does with filters on an existing queue."""

import argparse
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from audit_support import ROOT, ROUTE, expect, goes_on, read_jobs, spawn, wait_until

SLEEPER = "import time; time.sleep(120)"


def reap(*children):
    for child in children:
        try:
            os.killpg(child.pid, signal.SIGKILL)     # its own session: this takes its children too
        except ProcessLookupError:
            pass
        child.wait()


def no_scheduler(*args, **kwargs):
    raise FileNotFoundError("no SLURM here")


@pytest.fixture
def cli(tmp_path):
    from continuous_cli import ContinuousCLI

    instance = ContinuousCLI(tmp_path)
    instance.coordinator_script.write_text("echo '[coordinator] ready'\nsleep 120\n")
    return instance


def coordinator(cli):
    """A process that really is this campaign's coordinator script."""
    return spawn(["bash", str(cli.coordinator_script)])


def record(cli, process, **changes):
    (cli.state_dir / "coordinator.pid").write_text(str(process.pid))
    meta = {"pid": process.pid, "host": os.uname().nodename, "start_ticks": cli._proc_start_ticks(process.pid),
            "script": str(cli.coordinator_script)}
    meta.update(changes)
    (cli.state_dir / "coordinator.meta.json").write_text(json.dumps(meta))


def records(cli):
    return sorted(p.name for p in cli.state_dir.glob("coordinator.*"))


# ------------------------------------------------------------ which campaign


# The worker, watchdog and coordinator follow STATE_DIR/LOG_DIR/DATASET_DIR.
# The two command-line tools computed a default from the project directory and
# so addressed a different campaign than the one that was running.
def test_command_line_follows_the_campaign_of_the_environment(tmp_path, monkeypatch):
    import continuous_cli

    seen = {}
    monkeypatch.setattr(continuous_cli.ContinuousCLI, "status",
                        lambda self: seen.update(state=self.state_dir, logs=self.log_dir, data=self.dataset_dir))
    monkeypatch.setattr(sys, "argv", ["continuous_cli.py", "status"])
    with pytest.raises(SystemExit):
        continuous_cli.main()
    expect(
        seen,
        {"state": tmp_path / "state", "logs": tmp_path / "logs", "data": tmp_path / "dataset"},
        "directories addressed without --project-root",
    )
    other = tmp_path / "other"
    monkeypatch.setattr(sys, "argv", ["continuous_cli.py", "--project-root", str(other), "status"])
    with pytest.raises(SystemExit):
        continuous_cli.main()
    expect(
        seen,
        {"state": other / "collection_state", "logs": other / "logs", "data": other / "dataset"},
        "directories addressed with an explicit --project-root",
    )


# Checking a configuration needs no campaign. It made one: state and log directories,
# in whatever directory it was called from.
def test_checking_a_configuration_leaves_no_directories(tmp_path, monkeypatch):
    import continuous_cli

    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")           # Python's own files do not count
    for name in ("STATE_DIR", "LOG_DIR", "DATASET_DIR", "PROJECT_ROOT"):
        monkeypatch.delenv(name, raising=False)
    project = tmp_path / "project"
    configs = project / "leaderboard/team_code/configs"
    configs.mkdir(parents=True)
    for part in ("tools", "leaderboard/leaderboard", "leaderboard/team_code/tcp",
                 "leaderboard/team_code/pipeline_engine.py", "leaderboard/team_code/pipeline_modules.py"):
        (project / part).symlink_to(ROOT / part)
    shutil.copy(ROOT / "leaderboard/team_code/configs/tcp.yaml", configs)
    before = set(project.rglob("*"))
    for command, new in ((["validate-config", str(configs / "tcp.yaml")], set()),
                         (["new-agent", "mine"], {configs / "mine.yaml"})):
        monkeypatch.setattr(sys, "argv", ["continuous_cli.py", "--project-root", str(project), *command])
        with pytest.raises(SystemExit) as ended:
            continuous_cli.main()
        expect(set(project.rglob("*")) - before, new, f"files made by {command[0]}")
        expect(ended.value.code, 0, "exit status")


def test_scheduler_command_follows_state_dir(manager, tmp_path, monkeypatch, capsys):
    import manage_continuous

    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path / "checkout"))   # no campaign there
    monkeypatch.setattr(sys, "argv", ["manage_continuous.py", "status"])
    manage_continuous.main()
    lines = [line.split() for line in capsys.readouterr().out.splitlines()]
    expect(["total", ":", "1"] in lines, True, "status of the campaign in $STATE_DIR")


# ------------------------------------------------------------- stop: the PID


# The pid file outlives the coordinator. `stop` used to signal whatever process
# had that number by then.
def test_stop_does_not_signal_a_stranger_with_the_recorded_pid(cli):
    stranger = spawn([sys.executable, "-c", SLEEPER])
    try:
        (cli.state_dir / "coordinator.pid").write_text(str(stranger.pid))   # as older runs left it
        with patch("continuous_cli.subprocess.run", side_effect=no_scheduler):
            assert cli.stop()
        time.sleep(0.2)
        expect(goes_on(stranger), True, "the unrelated process left alone")
        expect(records(cli), [], "stale coordinator records")
    finally:
        reap(stranger)


@pytest.mark.parametrize("force,expected", [(False, -signal.SIGTERM), (True, -signal.SIGKILL)])
def test_stop_signals_the_coordinator_it_recorded(cli, force, expected):
    process = coordinator(cli)
    try:
        record(cli, process)
        with patch("continuous_cli.subprocess.run", side_effect=no_scheduler):
            assert cli.stop(force=force)
        expect(process.wait(timeout=10), expected, "exit status of the coordinator")
        expect(records(cli), [], "coordinator records after the stop")
    finally:
        reap(process)


# A plain `stop` lets a running evaluation finish, but it ended everything in the coordinator's
# process group, and with that what records the job: it stayed "running" until the next start.
@pytest.mark.parametrize("force", [False, True])
def test_a_plain_stop_leaves_what_records_a_running_job(cli, force):
    note = cli.project_root / "job"
    cli.coordinator_script.write_text(
        f"{sys.executable} -c '{SLEEPER}' manage_continuous.py run & echo $! > {note}; wait\n")
    process = coordinator(cli)
    try:
        wait_until(lambda: note.exists() and note.read_text().endswith("\n"))
        recording = int(note.read_text())
        record(cli, process)
        with patch("continuous_cli.subprocess.run", side_effect=no_scheduler):
            assert cli.stop(force=force)
        process.wait(timeout=10)
        time.sleep(0.2)
        expect(running(recording), not force, "what records the job goes on")
    finally:
        reap(process)


def running(pid):
    try:
        with open(f"/proc/{pid}/stat") as stat:
            return stat.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


# A coordinator that was killed (out of memory, `kill -9`) leaves its workers behind, and they go on
# taking jobs. `stop` said that it was not running, or that there was nothing to stop.
@pytest.mark.parametrize("force", [False, True])
@pytest.mark.parametrize("coordinator_is", ["killed", "at work"])
def test_workers_without_a_coordinator_are_ended(cli, force, coordinator_is):
    folder = cli.project_root / "scripts"
    folder.mkdir()
    worker = f"""{sys.executable} -c '{SLEEPER}' manage_continuous.py run &
{sys.executable} -c '{SLEEPER}' carla_server_manager.py ensure &
echo $$ $! $(jobs -p) > "$0.$1.pids"
wait
"""
    (folder / "persistent_carla_worker.sh").write_text(worker)
    (folder / "continuous_collection_persistent.sh").write_text(
        f"bash {folder}/persistent_carla_worker.sh $1 &\nwait\n")
    groups = {}
    try:
        for campaign in ("ours", "theirs"):
            state = cli.state_dir if campaign == "ours" else cli.project_root / "another"
            with patch.dict(os.environ, HPC_CARLA_CAMPAIGN=str(state.resolve())):
                groups[campaign] = spawn(["bash", str(folder / "continuous_collection_persistent.sh"), campaign])
            wait_until(lambda: len(pids(folder, campaign)) >= 3)
            if coordinator_is == "killed":
                os.kill(groups[campaign].pid, signal.SIGKILL)
                groups[campaign].wait()
        with patch("continuous_cli.subprocess.run", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")):
            expect(cli.stop(force=force), True, "result of `stop`")
        time.sleep(0.3)
        shell, ensure, run = pids(folder, "ours")[:3]
        left = coordinator_is == "at work"
        expect((running(shell), running(ensure), running(run)), (left, left, left or not force),
               "worker, the start of its server, and what records its job")
        expect([running(pid) for pid in pids(folder, "theirs")[:3]], [True] * 3, "the workers of another campaign")
    finally:
        for process in groups.values():
            reap(process)


def pids(folder, campaign):
    """The worker, what starts its server, and what records its job."""
    note = folder / f"persistent_carla_worker.sh.{campaign}.pids"
    if not note.exists() or not note.read_text().endswith("\n"):
        return []
    worker, ensure, *children = map(int, note.read_text().split())
    return [worker, ensure, *(pid for pid in children if pid != ensure)]


# The server of an evaluation that was left to finish. The next `stop` said that there was nothing
# to stop, and only `stop --force` freed the GPU.
@pytest.mark.parametrize("coordinator_is", ["gone", "at work"])
def test_another_stop_ends_the_servers_that_are_idle_by_then(cli, capsys, coordinator_is):
    commands = []

    def run(args, **kwargs):
        commands.append((args[2:], kwargs["env"]["SLURMD_NODENAME"]))
        return SimpleNamespace(returncode=0)

    with patch("hpc_metrics.servers_of_campaign", return_value={41: 2000}), \
            patch("continuous_cli.subprocess.run", side_effect=run), \
            open(cli.state_dir / "coordinator_node-A.lock", "w") as node_lock:
        if coordinator_is == "at work":
            fcntl.flock(node_lock, fcntl.LOCK_EX)
        expect(cli.stop(), True, "result")
    idle = coordinator_is == "gone"
    expect(commands, [(["stop", "--idle-only"], "node-A")] if idle else [], "calls of the server manager")
    expect("Nothing to stop" in capsys.readouterr().out, not idle, "said that there is nothing to stop")


def test_same_program_under_a_reused_pid_is_not_signalled(cli):
    process = coordinator(cli)
    try:
        record(cli, process, start_ticks=cli._proc_start_ticks(process.pid) - 1000)
        with patch("continuous_cli.subprocess.run", side_effect=no_scheduler):
            assert cli.stop()
        time.sleep(0.2)
        expect(goes_on(process), True, "the later process left alone")
    finally:
        reap(process)


def test_coordinator_on_another_host_is_reported_not_signalled(cli, capsys):
    process = coordinator(cli)       # same number, but the record is from another machine
    try:
        record(cli, process, host="login-elsewhere")
        with patch("continuous_cli.subprocess.run", side_effect=no_scheduler):
            expect(cli.stop(), False, "result of a stop that could not reach the coordinator")
        time.sleep(0.2)
        expect(goes_on(process), True, "the local process with that number left alone")
        assert "login-elsewhere" in capsys.readouterr().out
        expect(records(cli), ["coordinator.meta.json", "coordinator.pid"], "records kept for a stop on that host")
    finally:
        reap(process)


def test_record_of_a_coordinator_that_is_gone_is_cleared(cli):
    process = coordinator(cli)
    try:
        record(cli, process)
    finally:
        reap(process)
    with patch("continuous_cli.subprocess.run", side_effect=no_scheduler):
        assert cli.stop()
    expect(records(cli), [], "coordinator records")


def test_local_start_records_what_stop_checks(cli):
    assert start_locally(cli)
    pid = int((cli.state_dir / "coordinator.pid").read_text())
    try:
        meta = json.loads((cli.state_dir / "coordinator.meta.json").read_text())
        # Inside a job of several nodes, the other ones have no coordinator to wait for.
        with open(f"/proc/{pid}/environ") as environment:
            assert "COORDINATOR_ALONE=1" in environment.read().split("\0")
        expect(
            (meta["pid"], meta["host"], meta["start_ticks"]),
            (pid, os.uname().nodename, cli._proc_start_ticks(pid)),
            "identity recorded for the coordinator",
        )
        expect(cli._coordinator_check(pid)[0], "ours", "verdict on the coordinator just started")
        with patch("continuous_cli.subprocess.run", side_effect=no_scheduler):
            assert cli.stop()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and os.waitpid(pid, os.WNOHANG) == (0, 0):
            time.sleep(0.02)
        expect(cli._coordinator_check(pid)[0], "gone", "verdict after the stop")
    finally:
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


# ------------------------------------------------- start: did it really start


def start_locally(cli):
    (cli.state_dir / "job_queue.json").write_text('{"jobs": []}')
    with patch.object(cli, "check_prerequisites", return_value=True), patch.object(cli, "_setup_eval_env"):
        return cli.start(use_slurm=False)


# A local run started eight workers unless it was told the number of GPUs. In an interactive job
# with one GPU, a list of one device then seemed too short to be meant for them and was ignored,
# so that seven servers went to GPUs that belonged to the jobs of others.
@pytest.mark.parametrize("environment, nvidia_smi, expected", [
    ({"GPUS_PER_NODE": "2", "CUDA_VISIBLE_DEVICES": "5"}, "", "2"),
    ({"LOCAL_GPUS": "3"}, "", "3"),
    ({"CUDA_VISIBLE_DEVICES": "5", "SLURM_GPUS_ON_NODE": "1"}, "GPU 0\nGPU 1", "1"),
    ({"CUDA_VISIBLE_DEVICES": "GPU-12ab, GPU-34cd"}, "", "2"),
    ({"CUDA_VISIBLE_DEVICES": "NoDevFiles", "SLURM_GPUS_ON_NODE": "4"}, "", "4"),
    ({}, "GPU 0: A100 (UUID: GPU-1)\n  MIG 1g.5gb\nGPU 1: A100 (UUID: GPU-2)", "2"),
    ({}, "", "8")], ids=["told so", "told so in the older way", "one device of a shared node", "by name", "in a job",
                       "nvidia-smi", "nobody says"])
def test_a_local_run_uses_the_gpus_that_it_has(cli, monkeypatch, tmp_path, capsys, environment, nvidia_smi, expected):
    tools = tmp_path / "bin"
    tools.mkdir()
    (tools / "nvidia-smi").write_text(f"#!/bin/bash\necho '{nvidia_smi}'\nexit {0 if nvidia_smi else 9}\n")
    (tools / "nvidia-smi").chmod(0o755)
    monkeypatch.setenv("PATH", f"{tools}:{os.environ['PATH']}")
    monkeypatch.delenv("GPUS_PER_NODE")
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    cli.coordinator_script.write_text(f"echo $GPUS_PER_NODE > {tmp_path}/gpus\necho '[coordinator] ready'\nsleep 120\n")
    assert start_locally(cli)
    pid = int((cli.state_dir / "coordinator.pid").read_text())
    os.killpg(pid, signal.SIGKILL)
    os.waitpid(pid, 0)
    expect((tmp_path / "gpus").read_text().strip(), expected, "number of GPUs that the coordinator was given")
    assert f"Using {expected} GPU" in capsys.readouterr().out


# A coordinator ends at once while another one owns the node. After a second
# `start` by mistake, `start` said "Started" all the same and recorded the PID of
# the process that had ended, so that `stop` no longer found the run that went on.
def test_start_fails_while_another_coordinator_owns_the_node(cli, capsys):
    running = coordinator(cli)
    try:
        record(cli, running)
        before = {path.name: path.read_text() for path in cli.state_dir.glob("coordinator.*")}
        cli.coordinator_script.write_text((ROOT / "continuous_collection_persistent.sh").read_text())
        with open(cli.state_dir / "coordinator_node-A.lock", "w") as node_lock:
            fcntl.flock(node_lock, fcntl.LOCK_EX)
            expect(start_locally(cli), False, "result of a start beside a running coordinator")
        said = capsys.readouterr()
        assert "Started" not in said.out
        assert "Not started" in said.err and "A coordinator already owns node-A" in said.err
        assert "Another run owns this machine" in said.err
        after = {name: (cli.state_dir / name).read_text() for name in before}
        expect(after, before, "records of the coordinator that is running")
        expect(cli._coordinator_check(running.pid)[0], "ours", "verdict `stop` would come to")
    finally:
        reap(running)


def own_the_node(cli, seconds):
    """A coordinator that still has its node's lock for a while. The one that `start`
    launches gets the lock like the real script and then only waits."""
    script = (ROOT / "continuous_collection_persistent.sh").read_text()
    owned = script.index("\n", script.index('echo "[coordinator] node='))
    cli.coordinator_script.write_text(script[:owned] + "\necho '[coordinator] ready'\nsleep 120\n")
    lock = cli.state_dir / "coordinator_node-A.lock"
    ending = subprocess.Popen(["bash", "-c", f'exec 9>"{lock}"; flock 9; sleep {seconds}', cli.coordinator_script.name],
                              start_new_session=True)
    wait_until(lambda: subprocess.run(["flock", "-n", str(lock), "true"]).returncode != 0)
    return ending


# A coordinator that was told to stop still owns the node while it shuts its CARLA
# servers down, so `stop` followed by `start` left nothing running. One whose queue
# is done does the same by itself, and is still on record then.
@pytest.mark.parametrize("on_record", [False, True], ids=["after stop", "queue done"])
def test_start_waits_for_a_coordinator_that_is_shutting_down(cli, on_record, capsys):
    ending = own_the_node(cli, 1)
    try:
        if on_record:
            record(cli, ending)
            (cli.state_dir / "coordinator_node-A.ending").write_text(f"{ending.pid}\n")
        began = time.monotonic()
        assert start_locally(cli)
        expect(0.3 < time.monotonic() - began < 8, True, "start returned once the coordinator owned the node")
        assert "Waiting for an earlier coordinator" in capsys.readouterr().out
        pid = int((cli.state_dir / "coordinator.pid").read_text())
        expect((pid != ending.pid, cli._coordinator_check(pid)[0]), (True, "ours"), "coordinator on record")
        os.killpg(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
    finally:
        reap(ending)


# While `start` waited, `stop` found nothing on record and said so, and the run began
# a little later all the same. It was never on record if the terminal was closed.
def test_stop_ends_a_start_that_is_still_waiting(cli):
    ending = own_the_node(cli, 60)
    try:
        with ThreadPoolExecutor() as pool:
            waiting = pool.submit(start_locally, cli)
            wait_until(lambda: len(records(cli)) == 2)
            pid = int((cli.state_dir / "coordinator.pid").read_text())
            expect(cli._coordinator_check(pid)[0], "ours", "verdict on the coordinator that waits")
            with patch("continuous_cli.subprocess.run", side_effect=no_scheduler):
                assert cli.stop()
            expect(waiting.result(timeout=10), False, "result of the start")
        expect((cli._coordinator_check(pid)[0], records(cli)), ("gone", []), "coordinator and records")
    finally:
        reap(ending)


# With a queue that cannot be read the coordinator ends right after it has the node.
# Reading it several times takes a while, and `start` said that it was waiting for an
# earlier coordinator, and in the end that another run might own the machine.
def test_start_fails_if_the_coordinator_ends_after_taking_the_node(cli, capsys):
    cli.coordinator_script.write_text("echo '[coordinator] node=here'\nsleep 2.5\necho 'no queue' >&2\nexit 1\n")
    expect(start_locally(cli), False, "result of the start")
    said = capsys.readouterr()
    assert "Started" not in said.out and "no queue" in said.err
    assert "earlier coordinator" not in said.out and "Another run" not in said.err
    expect(records(cli), [], "coordinator records")


# Ctrl-C while `start` waits must not leave a coordinator that starts by itself later.
def test_interrupted_start_leaves_no_coordinator(cli):
    launched = []
    cli.coordinator_script.write_text("sleep 120\n")

    def interrupt(process, *args):
        launched.append(process)
        raise KeyboardInterrupt

    with patch.object(cli, "_coordinator_gave_up", side_effect=interrupt), pytest.raises(KeyboardInterrupt):
        start_locally(cli)
    expect(launched[0].wait(timeout=10), -signal.SIGTERM, "exit status of the coordinator")
    expect(records(cli), [], "coordinator records")


# The example job script looked for the queue in collection_state/ whatever
# $STATE_DIR said, found none, and built a smoke queue: with the command that
# follows $STATE_DIR, and so over the queue that was there.
@pytest.mark.parametrize("state,queue,expected", [
    ("run1", True, ["start --local"]),
    ("run1", False, ["reset --smoke", "start --local"]),
    (None, True, ["start --local"]),
])
def test_example_job_script_uses_the_queue_of_the_campaign(tmp_path, monkeypatch, state, queue, expected):
    project = tmp_path / "project"
    project.mkdir()
    (project / "continuous_cli.py").write_text(
        "import os, sys\nfrom pathlib import Path\n"
        "state = Path(os.environ.get('STATE_DIR') or 'collection_state')\n"
        "with open('calls', 'a') as f: f.write(' '.join(sys.argv[1:]) + '\\n')\n"
        "if 'start' in sys.argv: (state / 'coordinator.pid').write_text(str(2 ** 22 + 1))\n")   # ended already
    directory = tmp_path / state if state else project / "collection_state"
    directory.mkdir()
    monkeypatch.delenv("STATE_DIR")
    if state:
        monkeypatch.setenv("STATE_DIR", str(directory))
    if queue:
        (directory / "job_queue.json").write_text("{}")
    monkeypatch.setenv("SLURM_SUBMIT_DIR", str(project))
    result = subprocess.run(["bash", str(ROOT / "examples" / "example_slurm_job.sh")], cwd=project,
                            capture_output=True, text=True, timeout=20)
    expect((result.returncode, result.stderr), (0, ""), "exit status and messages")
    expect((project / "calls").read_text().splitlines(), expected, "commands run by the script")


# ------------------------------------------------------- stop: the SLURM jobs


def scheduler(replies, state="R 0"):
    """Stands in for scancel, and for squeue: the state of a job, and how often SLURM has started it again.
    `state` can also be a dict with the replies about single jobs."""
    cancelled = []

    def run(args, **kwargs):
        if args[0] == "squeue":
            says = state.get(args[3], "R 0") if isinstance(state, dict) else state
            if says == "unknown job":
                return SimpleNamespace(returncode=1, stdout="", stderr="slurm_load_jobs error: Invalid job id specified")
            return SimpleNamespace(returncode=1 if says == "" else 0, stdout=says + "\n", stderr="")
        assert args[0] == "scancel", args
        cancelled.append(args[1])
        code, message = replies.get(args[1], (0, ""))
        return SimpleNamespace(returncode=code, stdout="", stderr=message)

    return cancelled, run


@pytest.fixture
def three_jobs(cli):
    """A campaign served by three allocations; only the last is in current_slurm_job.txt."""
    (cli.state_dir / "current_slurm_job.txt").write_text("303\n")
    markers = cli.state_dir / "slurm_jobs"
    markers.mkdir()
    for name in ("101.node-a", "101.node-b", "202.submitted", "303.node-c", "README"):
        (markers / name).touch()
    return markers


# Only the most recently recorded job used to be cancelled; earlier allocations
# of the same campaign kept running and taking jobs.
def test_stop_cancels_every_job_of_the_campaign(cli, three_jobs):
    cancelled, run = scheduler({"202": (1, "scancel: error: Kill job error on job id 202: Invalid job id specified")})
    with patch("continuous_cli.subprocess.run", side_effect=run):
        expect(cli.stop(), True, "result when every job is cancelled or already over")
    expect(cancelled, ["303", "101", "202"], "jobs cancelled, latest first")
    expect(sorted(p.name for p in three_jobs.iterdir()), ["README"], "markers left")
    expect((cli.state_dir / "current_slurm_job.txt").exists(), False, "record of the latest job")


# SLURM 23.11 keeps jobs that are over for some minutes, and its scancel reports success for them as
# well as for numbers that it does not know. `stop` said that it had cancelled them, and then left
# out that the coordinator goes on elsewhere.
@pytest.mark.parametrize("squeue_says", [" ", "unknown job"])
def test_a_job_that_is_over_is_not_said_to_be_cancelled(cli, three_jobs, capsys, squeue_says):
    record(cli, SimpleNamespace(pid=2 ** 22 + 1), host="workstation-7")
    cancelled, run = scheduler({}, {name: squeue_says for name in ("101", "202", "303")})
    with patch("continuous_cli.subprocess.run", side_effect=run):
        expect(cli.stop(), False, "result while the coordinator goes on")
    said = capsys.readouterr().out
    expect(sorted(cancelled), ["101", "202", "303"], "jobs a cancel was attempted for all the same")
    expect([f"SLURM job {name} has already ended" in said for name in cancelled], [True] * 3, "said about them")
    assert "Cancelled" not in said and "Run `continuous_cli.py stop` on workstation-7" in said, said
    expect(sorted(p.name for p in three_jobs.iterdir()), ["README"], "markers left")


def test_one_failed_cancel_does_not_stop_the_rest(cli, three_jobs):
    cancelled, run = scheduler({"303": (1, "scancel: error: Unable to contact slurm controller")})
    with patch("continuous_cli.subprocess.run", side_effect=run):
        expect(cli.stop(), False, "result when a job could not be cancelled")
    expect(cancelled, ["303", "101", "202"], "jobs a cancel was attempted for")
    expect(sorted(p.name for p in three_jobs.iterdir()), ["303.node-c", "README"], "markers kept for a retry")
    expect((cli.state_dir / "current_slurm_job.txt").read_text().strip(), "303", "record of the job still running")


# `start --local` typed in an `salloc` session, or in a job of one's own. The run was over
# long ago, and a later `stop` cancelled the session: current_slurm_job.txt still named it.
def test_stop_leaves_an_allocation_alone_that_no_longer_serves_the_campaign(cli):
    (cli.state_dir / "current_slurm_job.txt").write_text("5555\n")
    (cli.state_dir / "slurm_jobs").mkdir()                       # its marker went with the run
    cancelled, run = scheduler({})
    with patch("continuous_cli.subprocess.run", side_effect=run):
        expect(cli.stop(), True, "result")
    expect(cancelled, [], "jobs cancelled")
    expect((cli.state_dir / "current_slurm_job.txt").exists(), True, "record of the job, which reports read")


# While the run went on, `stop` ended the coordinator and then cancelled the session around
# it, with whatever else was going on there. Only that way can it be stopped from another
# machine, and with other nodes of the same job in the campaign. A batch job whose script calls
# `start --local` begins the run again when SLURM has put it back in its queue: `stop` let that go on.
@pytest.mark.parametrize("state, slurm_says", [
    ("running", "R 1"), ("ended", "R 1"), ("ended", "S 1"), ("ended", ""), ("from elsewhere", "R 1"), ("two nodes", "R 1"),
    ("ended", "PD 1"), ("ended", "R 2")], ids=["running", "ended", "suspended", "SLURM does not answer", "from elsewhere",
                                              "two nodes", "put back", "started again"])
def test_stop_leaves_the_session_alone_in_which_the_run_was_started(cli, monkeypatch, capsys, state, slurm_says):
    monkeypatch.setenv("SLURMD_NODENAME", "node-A.cluster")      # not what the other terminal calls it
    monkeypatch.setenv("SLURM_JOB_ID", "5555")
    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")
    markers = cli.state_dir / "slurm_jobs"
    markers.mkdir()
    process = coordinator(cli)
    try:
        cli._record_coordinator(process.pid)
        if state == "from elsewhere":
            record(cli, process, host="compute-7", node="node-A.cluster", slurm_job="5555")
        (cli.state_dir / "current_slurm_job.txt").write_text("5555\n")          # as the coordinator does
        (markers / "5555.node-A.cluster").touch()
        if state == "two nodes":
            (markers / "5555.node-B.cluster").touch()
        if state == "ended":
            reap(process)
        monkeypatch.delenv("SLURMD_NODENAME")
        monkeypatch.delenv("SLURM_JOB_ID")
        monkeypatch.delenv("SLURM_RESTART_COUNT")
        cancelled, run = scheduler({}, slurm_says)
        with patch("continuous_cli.subprocess.run", side_effect=run):
            expect((cli.stop(), cli.stop()), (True, True), "results of two calls")
        alone = state in ("running", "ended") and slurm_says not in ("PD 1", "R 2")
        expect(cancelled, [] if alone else ["5555"], "jobs cancelled")
        expect((list(markers.iterdir()), records(cli)), ([], []), "markers and records left")
        expect((cli.state_dir / "current_slurm_job.txt").exists(), alone, "record of the job, which reports read")
        expect("SLURM job 5555, in which it was started, goes on" in capsys.readouterr().out, alone, "said")
        if state != "from elsewhere":
            process.wait(timeout=10)
    finally:
        reap(process)


# The coordinator on record ran on a compute node. Once its job has been cancelled there is
# nothing left to stop, but every later `stop` on the login node reported a failure.
@pytest.mark.parametrize("reply", [(0, ""), (1, "scancel: error: Kill job error on job id 303: Invalid job id specified")])
def test_a_coordinator_ends_with_its_job(cli, three_jobs, capsys, reply):
    process = coordinator(cli)
    try:
        record(cli, process, host="compute-7", slurm_job="303")
        _, run = scheduler({"303": reply})
        with patch("continuous_cli.subprocess.run", side_effect=run):
            expect(cli.stop(), True, "result of the first `stop`")
            assert "It ran in SLURM job 303" in capsys.readouterr().out
            expect(records(cli), [], "records of the coordinator")
            expect(cli.stop(), True, "result of the second `stop`")
        expect(goes_on(process), True, "a process of this machine that has the same number left alone")
    finally:
        reap(process)


def test_stop_with_nothing_recorded_says_so(cli, capsys):
    with patch("continuous_cli.subprocess.run", side_effect=no_scheduler):
        assert cli.stop()
    assert "Nothing to stop" in capsys.readouterr().out


def test_stop_reports_its_result_as_exit_status(cli, three_jobs, monkeypatch):
    import continuous_cli

    _, run = scheduler({"101": (1, "scancel: error: something else")})
    monkeypatch.setattr(sys, "argv", ["continuous_cli.py", "--project-root", str(cli.project_root), "stop"])
    with patch("continuous_cli.subprocess.run", side_effect=run), pytest.raises(SystemExit) as stopped:
        continuous_cli.main()
    expect(stopped.value.code, 1, "exit status of a stop that left a job running")


# -------------------------------------------------- stop --force on this host


def test_forced_stop_ends_what_this_host_still_runs(cli):
    node = os.environ["SLURMD_NODENAME"]
    daemon = spawn([sys.executable, "-c", SLEEPER, "metrics_daemon.py"])
    try:
        (cli.state_dir / f"carla_servers_{node}.json").write_text('{"servers": {}}')
        (cli.state_dir / f"metrics_daemon_{node}.pid").write_text(str(daemon.pid))
        commands = []

        def run(args, **kwargs):
            commands.append(args[1:])
            return SimpleNamespace(returncode=0)

        with patch("continuous_cli.subprocess.run", side_effect=run):
            expect(cli._stop_local_processes(node), True, "result")
        expect(
            commands,
            [[str(cli.project_root / "carla_server_manager.py"), "stop", "--kill-clients"]],
            "server manager call of a forced stop",
        )
        expect(daemon.wait(timeout=10), -signal.SIGTERM, "exit status of this host's metrics daemon")
        expect((cli.state_dir / f"metrics_daemon_{node}.pid").exists(), False, "metrics pid file")
    finally:
        reap(daemon)


# With CARLA_ADOPT_SERVERS=1 the campaign can use a server that was started by hand. None is on
# record then, and its evaluations went on after a forced stop. The same goes for one whose
# container is only starting, and for a server on the ports of an earlier run.
@pytest.mark.parametrize("command", [
    [sys.executable, "-c", SLEEPER, "leaderboard_evaluator.py", "--port", "1"],
    ["bash", "-c", "sleep 60; python3 leaderboard_evaluator.py --port 1"],
    [sys.executable, "-c", SLEEPER, "-carla-rpc-port=1"]], ids=["driving", "starting", "server"])
def test_forced_stop_ends_what_is_not_on_record(cli, monkeypatch, command):
    monkeypatch.setenv("STATE_DIR", str(cli.state_dir))
    children = []
    for campaign in (cli.state_dir.resolve(), "/another/campaign"):
        with patch.dict(os.environ, HPC_CARLA_CAMPAIGN=str(campaign)):
            children.append(spawn(command))
    ours, theirs = children
    (cli.project_root / "carla_server_manager.py").write_text(
        f"import runpy, sys; sys.path.insert(0, {str(ROOT)!r})\n"
        f"runpy.run_path({str(ROOT / 'carla_server_manager.py')!r}, run_name='__main__')\n")
    try:
        expect(cli._stop_local_processes("node-A"), True, "result")
        expect(-ours.wait(timeout=10) in (signal.SIGKILL, signal.SIGTERM), True, "what is this campaign's was ended")
        expect(goes_on(theirs), True, "what is another campaign's left alone")
    finally:
        for child in children:
            reap(child)


# A server that could not be ended still holds its GPU, and `stop --force` said nothing.
def test_forced_stop_reports_a_server_that_is_still_there(cli):
    (cli.state_dir / f"carla_servers_{os.environ['SLURMD_NODENAME']}.json").write_text('{"servers": {}}')
    with patch("continuous_cli.subprocess.run", side_effect=lambda args, **kwargs: SimpleNamespace(returncode=1)):
        expect(cli.stop(force=True), False, "result")


def test_forced_stop_on_the_login_node_touches_nothing(cli):
    stranger = spawn([sys.executable, "-c", SLEEPER])
    try:
        (cli.state_dir / f"metrics_daemon_{os.environ['SLURMD_NODENAME']}.pid").write_text(str(stranger.pid))
        with patch("continuous_cli.subprocess.run", side_effect=AssertionError("nothing is recorded for this host")):
            cli._stop_local_processes(os.environ["SLURMD_NODENAME"])
        expect(goes_on(stranger), True, "an unrelated process named by a stale pid file left alone")
    finally:
        reap(stranger)


# ---------------------------------------------------------------------- start


@pytest.fixture
def queued(manager):
    """CLI on the fixture campaign: one job, agent tcp, weather 0, one route file."""
    from continuous_cli import ContinuousCLI

    return ContinuousCLI(None)


@pytest.mark.parametrize(
    "filters,matches",
    [
        ({}, True),
        ({"agents": ["tcp"]}, True),
        ({"agents": ["tcp"], "weather": [0], "routes": [ROUTE]}, True),
        ({"agents": ["cilrs"]}, False),
        ({"agents": ["tcp", "cilrs"]}, False),
        ({"weather": [0, 1]}, False),
        ({"agents": ["tcp"], "routes": ["routes_town01_short.xml"]}, False),
    ],
)
def test_filters_are_compared_with_the_existing_queue(queued, filters, matches):
    given = {"agents": None, "weather": None, "routes": None, **filters}
    expect(queued._filters_match_queue(**given), matches, f"filters {filters} describe the queue")


# `start --agents cilrs` on an existing queue used to run that queue as it was,
# every other agent included, without a word.
def test_start_refuses_filters_the_queue_would_ignore(queued, manager, capsys):
    before = manager.queue_file.read_bytes()
    with (
        patch.object(queued, "check_prerequisites", return_value=True),
        patch.object(queued, "_setup_eval_env"),
        patch("continuous_cli.subprocess.run", side_effect=AssertionError("nothing may be submitted")),
        patch("continuous_cli.subprocess.Popen", side_effect=AssertionError("nothing may be started")),
    ):
        expect(queued.start(use_slurm=False, agents=["cilrs"]), False, "result of the start")
    expect(manager.queue_file.read_bytes() == before, True, "queue left as it was")
    message = capsys.readouterr().err
    assert "--reset" in message and "cilrs" in message and "tcp" in message


def test_start_refuses_while_a_lock_overlap_is_on_record(queued, manager, capsys):
    manager.lock_violation_file.write_text("{}")
    with (
        patch.object(queued, "check_prerequisites", return_value=True),
        patch("continuous_cli.subprocess.run", side_effect=AssertionError("nothing may be submitted")),
        patch("continuous_cli.subprocess.Popen", side_effect=AssertionError("nothing may be started")),
    ):
        expect(queued.start(use_slurm=False), False, "result of the start")
    assert "fs_lock_selftest.py" in capsys.readouterr().err


# A job on a damaged queue ends as soon as it has its nodes, for which it can have waited for
# hours. `start` submitted it without a word.
@pytest.mark.parametrize("name", ["job_queue.json", "completed_jobs.json", ".terminal-commit.json"])
@pytest.mark.parametrize("use_slurm", [True, False])
def test_start_refuses_damaged_records(queued, manager, monkeypatch, capsys, name, use_slurm):
    monkeypatch.setattr("manage_continuous.time.sleep", lambda seconds: None)     # between two reads of the queue
    (manager.state_dir / name).write_text('{"jobs": [')
    with (
        patch.object(queued, "check_prerequisites", return_value=True),
        patch.object(queued, "_setup_eval_env"),
        patch("continuous_cli.shutil.which", return_value="/usr/bin/sbatch"),
        patch("continuous_cli.subprocess.run", side_effect=AssertionError("nothing may be submitted")),
        patch("continuous_cli.subprocess.Popen", side_effect=AssertionError("nothing may be started")),
    ):
        expect(queued.start(use_slurm=use_slurm), False, "result of the start")
    said = capsys.readouterr().err
    assert str(manager.state_dir / name) in said and "--reset" in said, said
    expect(list(queued.log_dir.glob("slurm_submission*")), [], "scripts left behind")


# It looked at them under the scheduler's lock. As long as anything held that, `start` waited
# without a word: a process that hangs, or a node that is gone and whose lock its file server keeps.
def test_start_does_not_wait_for_the_scheduler(queued, manager):
    answers = []
    look = threading.Thread(target=lambda: answers.append(queued._records_are_readable()), daemon=True)
    with open(manager.state_dir / ".scheduler.lock", "a+") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        look.start()
        look.join(timeout=10)
        expect(answers, [True], "answer while somebody holds the lock")


def test_submission_is_recorded_for_stop(queued, manager):
    from continuous_cli import SLURMConfig

    def sbatch(args, **kwargs):
        assert args[0] == "sbatch"
        return SimpleNamespace(returncode=0, stdout="Submitted batch job 4242\n", stderr="")

    with (
        patch.object(queued, "check_prerequisites", return_value=True),
        patch.object(queued, "_setup_eval_env"),
        patch("continuous_cli.shutil.which", return_value="/usr/bin/sbatch"),
        patch("continuous_cli.subprocess.run", side_effect=sbatch),
    ):
        assert queued.start(use_slurm=True, slurm_config=SLURMConfig())
    expect(queued._recorded_slurm_jobs(), ["4242"], "jobs `stop` would cancel")
    expect(len(read_jobs(manager.queue_file)), 1, "existing queue kept")


def test_failure_handling_knobs_reach_the_compute_nodes(cli, monkeypatch):
    from continuous_cli import SLURMConfig

    knobs = {"JOB_MAX_LAUNCH_FAILURES": "5", "LAUNCH_FAIL_SEC": "30", "RESTART_SERVER_ON_SIM_FAILURE": "0",
             "FAST_FAIL_LIMIT": "4", "FAST_FAIL_SEC": "90", "FAST_FAIL_BACKOFF_SEC": "10",
             "FAST_FAIL_BACKOFF_MAX_SEC": "100", "FAST_FAIL_MAX_BACKOFFS": "3", "CARLA_HOME_MODE": "bind",
             "COORDINATOR_POLL_SEC": "5", "AGENT_REST_SEC": "60",
             # These used to end at the login node, without a word.
             "COVERAGE_QUOTA": "3", "WATCHDOG_ENABLED": "0", "WATCHDOG_INTERVAL": "60", "WATCHDOG_STALL": "900",
             "WATCHDOG_COOLDOWN": "120", "METRICS_INTERVAL": "10", "HPC_CARLA_COLLECT_DATA": "0",
             "COLLECT_DATA": "0", "DISABLE_DATA_COLLECTION": "1", "HPC_CARLA_RUN_ID": "a", "HPC_CARLA_RUN_TAG": "b",
             "PORT_SPACING": "50", "TM_OFFSET": "3000", "PARK_GIVE_UP_SEC": "600", "CARLA_ADOPT_SERVERS": "1"}
    for name, value in knobs.items():
        monkeypatch.setenv(name, value)
    script = cli.generate_slurm_script(SLURMConfig()).read_text()
    missing = [name for name, value in knobs.items() if f"export {name}={value}\n" not in script]
    expect(missing, [], "knobs not carried into the generated job script")


# JOB_TIMEOUT_SEC=2h, or a comma: the value reached the compute nodes, where bash and Python
# stumbled over it in the middle of the run. (AGENT_GPU_OFFSET may point the other way.)
@pytest.mark.parametrize("name, value, usable", [
    ("JOB_TIMEOUT_SEC", "2h", False), ("JOB_TIMEOUT_SEC", "7200", True), ("JOB_TIMEOUT_SEC", "7200.5", False),
    ("FAST_FAIL_SEC", "0120", False), ("FAST_FAIL_LIMIT", "-1", False), ("AGENT_GPU_OFFSET", "-1", True),
    ("LAUNCH_FAIL_SEC", "7.5", True), ("PARK_RETRY_SEC", "5m", False), ("COORDINATOR_POLL_SEC", "0,5", False),
    ("RUN_SEED", "", True), ("GPUS_PER_NODE", "eight", False),
])
def test_start_refuses_a_setting_that_is_not_a_number(cli, monkeypatch, capsys, name, value, usable):
    started = []
    monkeypatch.setenv(name, value)
    monkeypatch.setattr(cli, "check_prerequisites", lambda: True)
    monkeypatch.setattr(cli, "_setup_eval_env", lambda *args, **kwargs: None)
    monkeypatch.setattr("continuous_cli.shutil.which", lambda command: "/usr/bin/sbatch")
    monkeypatch.setattr("continuous_cli.subprocess.run", lambda args, **kwargs: started.append(args[0]) or
                        SimpleNamespace(returncode=0, stdout="Submitted batch job 1\n", stderr=""))
    result = cli.start(use_slurm=True, routes=[ROUTE], agents=["tcp"], weather=[0])
    expect((result, "sbatch" in started), (usable, usable), "result of `start`, and whether it submitted a job")
    if not usable:
        expect(cli.start(use_slurm=False), False, "result of `start --local`")
        assert f"{name}={value} is " in capsys.readouterr().err


# Two campaigns on shared nodes need ports of their own. The generated script fixed them
# at 2000 whatever was exported.
def test_the_ports_of_a_job_start_where_the_campaign_says(cli, monkeypatch):
    from continuous_cli import SLURMConfig

    def ports(nodes):
        configuration = SLURMConfig()
        configuration.nodes, configuration.gpus_per_node = nodes, 8
        script = cli.generate_slurm_script(configuration).read_text()
        lines = [line.strip() for line in script.splitlines() if "RPC_PORT=" in line]
        given = {}
        for node in range(int(nodes)):
            out = subprocess.run(["bash", "-c", "\n".join(lines) + "\necho $BASE_RPC_PORT"], capture_output=True, text=True,
                                 env={"SLURM_NODEID": str(node), "NODE_ID": str(node), "PATH": os.environ["PATH"]})
            given[node] = int(out.stdout)
        return given

    expect(ports("3"), {0: 2000, 1: 3000, 2: 4000}, "first port of each node")
    monkeypatch.setenv("BASE_RPC_PORT", "16400")
    expect(ports("3"), {0: 16400, 1: 17400, 2: 18400}, "first port of each node with BASE_RPC_PORT=16400")
    expect(ports("1"), {0: 16400}, "first port of a single node")
    monkeypatch.setenv("BASE_RPC_PORT", "60000")
    with pytest.raises(ValueError, match="65535"):
        ports("2")


# argparse took the next `--constraint=...` for an option of its own and refused the
# command that the help text shows.
def test_extra_scheduler_options_reach_the_job_script(cli, monkeypatch):
    import continuous_cli

    seen = []
    monkeypatch.setattr(continuous_cli.ContinuousCLI, "start",
                        lambda self, use_slurm, agents, weather, routes, slurm, *rest, **more: seen.append(slurm) or True)
    monkeypatch.setattr(sys, "argv", ["continuous_cli.py", "--project-root", str(cli.project_root), "start",
                                      "--slurm-extra=--constraint=v100", "--slurm-extra=--gres-flags=enforce-binding"])
    try:
        continuous_cli.main()
    except SystemExit as done:
        expect(done.code in (0, None), True, "accepted")
    script = cli.generate_slurm_script(seen[0]).read_text()
    for option in ("--constraint=v100", "--gres-flags=enforce-binding"):
        assert f"#SBATCH {option}\n" in script


def slurm_options(*given):
    from continuous_cli import SLURMConfig, add_slurm_arguments

    parser = argparse.ArgumentParser()
    add_slurm_arguments(parser)
    return SLURMConfig.from_args(parser.parse_args(given))


# The cluster guide says to give --gres as an extra option to a SLURM that takes nothing
# else. The script then asked for the GPUs twice, in both ways. A type can consist of digits
# (`start` ended with a TypeError), and SLURM reads only the last of several --gres lines.
@pytest.mark.parametrize("given, directives, workers", [
    (["--slurm-gpus=4"], ["--gpus-per-node=4"], 4),
    (["--slurm-gpus=4", "--slurm-extra=--gres=gpu:4"], ["--gres=gpu:4"], 4),
    (["--slurm-extra=--gres=gpu:l40s:2"], ["--gres=gpu:l40s:2"], 2),
    (["--slurm-extra=--gres=gpu:3090:4"], ["--gres=gpu:3090:4"], 4),
    (["--slurm-extra=--gres=gpu:a100"], ["--gres=gpu:a100"], 1),
    (["--slurm-extra=--gres=gpu:a100:2,gpu:3090:1,nvme:9"], ["--gres=gpu:a100:2,gpu:3090:1,nvme:9"], 3),
    (["--slurm-extra=--gres=gpu:4", "--slurm-extra=--gres=nvme:1"], ["--gres=gpu:4,nvme:1"], 4),
    (["--slurm-extra=--gres=nvme:1"], ["--gres=nvme:1,gpu:8"], 8),
    (["--slurm-gpus=4", "--slurm-extra=--gres=nvme:1"], ["--gres=nvme:1", "--gpus-per-node=4"], 4),
    (["--slurm-extra=--gpus-per-node=3090:4"], ["--gpus-per-node=3090:4"], 4),
    (["--slurm-gpus=4", "--slurm-extra=--gres gpu:4"], ["--gres=gpu:4"], 4),
    ([], ["--gres=gpu:8"], 8),
], ids=lambda value: " ".join(value).replace("--slurm-", "").replace("extra=--", "") or "nothing" if isinstance(value, list) else "")
def test_gpus_are_asked_for_once(cli, given, directives, workers):
    script = cli.generate_slurm_script(slurm_options(*given)).read_text()
    asked = [line for line in script.splitlines() if line.startswith(("#SBATCH --gres", "#SBATCH --gpus"))]
    expect(asked, [f"#SBATCH {directive}" for directive in directives], "GPUs asked for")
    assert f"export GPUS_PER_NODE={workers}\n" in script


# `start --slurm` typed in an interactive job with one GPU: that job's count arrived in the
# new one, which has eight, and seven of them had no worker. (SLURM sets the variable anew
# only for a job that asks with --gpus-per-node.)
@pytest.mark.parametrize("slurm_says, workers", [
    ({"SLURM_GPUS_PER_NODE": "1", "SLURM_GPUS_ON_NODE": "4"}, 4),
    ({"SLURM_GPUS_PER_NODE": "1"}, 4),
    ({"SLURM_GPUS_ON_NODE": "2"}, 2),            # submitted again by hand, with fewer
    ({"SLURM_GPUS_ON_NODE": "8"}, 4),            # an exclusive node: all of its GPUs
    ({"SLURM_GPUS_ON_NODE": ""}, 4),
])
def test_job_starts_a_worker_for_each_gpu_it_asked_for(cli, slurm_says, workers):
    cli.coordinator_script.write_text('echo "workers: $GPUS_PER_NODE of $NUM_GPUS"\n')
    script = cli.generate_slurm_script(slurm_options("--slurm-extra=--gres=gpu:4"))
    done = subprocess.run(["bash", str(script)], capture_output=True, text=True, env=dict(
        os.environ, SLURM_JOB_ID="77", SLURM_NNODES="1", **slurm_says))
    assert f"workers: {workers} of {workers}\n" in done.stdout, done.stdout + done.stderr


# With the SLURM_NTASKS of the interactive job, `srun` started one coordinator for all nodes of
# the new one, and SLURM_MEM_PER_CPU contradicts --mem. Outside of a job, such a variable is a
# setting of the user or of the cluster.
@pytest.mark.parametrize("inside_a_job", [True, False])
def test_submitted_job_does_not_inherit_the_settings_of_the_one_around_it(cli, monkeypatch, tmp_path, inside_a_job):
    sbatch = tmp_path / "bin" / "sbatch"
    sbatch.parent.mkdir()
    sbatch.write_text('#!/bin/bash\nenv > "$STATE_DIR/environment"\necho "Submitted batch job 78"\n')
    sbatch.chmod(0o755)
    monkeypatch.setenv("PATH", f"{sbatch.parent}:{os.environ['PATH']}")
    of_the_job = dict(SLURM_GPUS_PER_NODE=1, SLURM_GPUS_ON_NODE=1, SLURM_RESTART_COUNT=2)
    settings = dict(SLURM_NTASKS=1, SLURM_MEM_PER_CPU=4000, CUDA_VISIBLE_DEVICES=3)
    how_to_reach_slurm = dict(SLURM_CONF="/etc/s", SLURM_CLUSTERS="c", SLURM_JWT="t")
    for name, value in dict(of_the_job, **settings, **how_to_reach_slurm).items():
        monkeypatch.setenv(name, str(value))
    if inside_a_job:
        monkeypatch.setenv("SLURM_JOB_ID", "77")
    with patch.object(cli, "check_prerequisites", return_value=True), patch.object(cli, "reset", return_value=True):
        assert cli.start(use_slurm=True, slurm_config=slurm_options())
    given = dict(line.split("=", 1) for line in (cli.state_dir / "environment").read_text().splitlines() if "=" in line)
    kept = how_to_reach_slurm if inside_a_job else dict(settings, **how_to_reach_slurm)
    expect({name: value for name, value in given.items() if name.startswith(("SLURM_", "CUDA_"))},
           {name: str(value) for name, value in kept.items()}, "SLURM's variables")


# The queue had been replaced by then.
def test_contradicting_requests_are_refused_before_a_reset(queued, manager, capsys):
    before = manager.queue_file.read_text()
    with patch.object(queued, "check_prerequisites", return_value=True), \
            patch("continuous_cli.shutil.which", return_value="/usr/bin/sbatch"):
        assert not queued.start(use_slurm=True, reset_queue=True,
                                slurm_config=slurm_options("--slurm-gpus=8", "--slurm-extra=--gres=gpu:4"))
    assert "--slurm-gpus asks for 8 GPU(s) per node; --gres=gpu:4 asks for 4" in capsys.readouterr().err
    expect(manager.queue_file.read_text(), before, "the queue")


# total_runtime of a GPU holds its failed attempts as well. Divided by the number of
# completed jobs, a GPU with failures looked slow.
def test_summary_averages_the_completed_jobs(cli, capsys):
    (cli.state_dir / "job_queue.json").write_text('{"jobs": []}')
    (cli.state_dir / "gpu_status.json").write_text(json.dumps({"nodes": {"node-A": {
        "0": {"jobs_completed": 2, "total_runtime": 9000}, "1": {"jobs_completed": 1, "total_runtime": 100}}}}))
    (cli.state_dir / "completed_jobs.json").write_text(json.dumps({"jobs": [
        {"status": "completed", "node": "node-A", "gpu": 0, "duration": 600},
        {"status": "completed", "node": "node-A", "gpu": 0, "duration": 1200},
        {"status": "failed", "node": "node-A", "gpu": 0, "duration": 7200}]}))
    cli.summary()
    out = capsys.readouterr().out
    assert "node-A GPU 0: 2 jobs, avg 0:15:00" in out, out


# `retry` used to pass a limit of three attempts of its own accord, which is what
# a job has used up when an outage fails it.
@pytest.mark.parametrize("arguments,expected", [([], ["pending"] * 2), (["--max-attempts", "3"], ["pending", "failed"])])
def test_retry_resets_every_failed_job_unless_limited(tmp_path, arguments, expected):
    from manage_continuous import ContinuousManager

    manager = ContinuousManager(tmp_path / "state")
    assert manager.reset_queue(["tcp"], [0, 1], [ROUTE]) == 2
    jobs = read_jobs(manager.queue_file)
    for job, attempts in zip(jobs, (1, 3)):
        job.update(status="failed", attempts=attempts)
    for script in ("continuous_cli.py", "manage_continuous.py"):
        manager.queue_file.write_text(json.dumps({"jobs": jobs}))
        subprocess.run([sys.executable, str(ROOT / script), "retry", *arguments], check=True, capture_output=True)
        expect([job["status"] for job in read_jobs(manager.queue_file)], expected, f"queue after {script} retry")


def queue_command(state, *arguments):
    """The command line for a queue of its own; what it said and its exit status."""
    env = dict(os.environ, STATE_DIR=str(state), LOG_DIR=str(state / "logs"), DATASET_DIR=str(state / "dataset"))
    done = subprocess.run([sys.executable, "-W", "ignore", "continuous_cli.py", *arguments], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=60)
    return done.returncode, done.stdout + done.stderr


# A name that does not exist made a queue that lacks it, or one whose jobs can only fail.
@pytest.mark.parametrize("wrong, message", [
    (["--agents", "tcp", "tpc"], "no such agent: tpc. There are: tcp"),
    (["--routes", ROUTE, "routes_town02_p2"], "no such route file: routes_town02_p2. There are: routes_town02_p2.xml"),
    (["--weather", "0", "21"], "Weather indices must be in the range 0 through 20"),
])
def test_a_mistyped_name_builds_no_queue(tmp_path, wrong, message):
    status, said = queue_command(tmp_path, "reset", *wrong)
    assert status == 1 and message in said and "Traceback" not in said, said
    assert not (tmp_path / "job_queue.json").exists()

    status, said = queue_command(tmp_path, "reset", "--agents", "tcp", "tcp", "--weather", "0", "0", "--routes", ROUTE, ROUTE)
    assert status == 0, said
    before = (tmp_path / "job_queue.json").read_bytes()
    expect(len(json.loads(before)["jobs"]), 1, "jobs of a queue whose names were given twice")
    status, said = queue_command(tmp_path, "add", *(wrong[-1:] if wrong[0] == "--agents" else ["tcp", *wrong]))
    assert status == 1 and message in said and "Traceback" not in said, said
    assert (tmp_path / "job_queue.json").read_bytes() == before


# These ended with status 0, some of them after the traceback of a missing file.
@pytest.mark.parametrize("command", [["retry"], ["add", "tcp"], ["cancel"], ["optimize"], ["analyze"], ["reclaim"]], ids=" ".join)
def test_a_command_without_a_queue_says_so(tmp_path, command):
    status, said = queue_command(tmp_path, *command)
    assert status == 1 and "There is no queue in" in said and "Traceback" not in said, said


# A file that was cut off, for example on a full disk: thirty lines of a traceback, or status 0.
@pytest.mark.parametrize("name, not_read_by", [
    ("job_queue.json", ["export", "optimize"]),
    ("completed_jobs.json", ["status", "retry", "cancel", "add tcp"]),
    (".terminal-commit.json", ["status", "summary", "analyze"]),
    ("runtime_estimates.json", ["status", "summary", "export", "reclaim", "analyze", "optimize", "retry", "cancel", "add tcp"]),
])
def test_every_command_names_a_damaged_file(tmp_path, name, not_read_by):
    commands = ["status", "summary", "export", "reclaim", "analyze", "optimize", "retry", "cancel", "add tcp"]
    first = tmp_path / "first"
    assert queue_command(first, "reset", "--agents", "tcp", "--weather", "0", "--routes", ROUTE)[0] == 0
    (first / "completed_jobs.json").write_text(json.dumps({"jobs": [
        {"id": 1, "agent": "tcp", "route": ROUTE, "status": "failed", "attempts": 1, "duration": 5}]}))
    (first / name).write_text('{"jobs": [{"id": ')

    def one(command):
        state = tmp_path / command.replace(" ", "_")
        shutil.copytree(first, state)
        output = ["--output", str(state / "out.json")] if command == "export" else []
        return queue_command(state, *command.split(), *output)

    with ThreadPoolExecutor(4) as pool:
        for command, (status, said) in zip(commands, pool.map(one, commands)):
            assert "Traceback" not in said, said
            expect(status, 0 if command in not_read_by else 1, f"exit status of `{command}`")
            expect(name in said, command not in not_read_by, f"file named by `{command}`: {said}")


# The attempts of a job are in the logs of different workers. `logs --job` wanted to be told the
# GPU, looked at the last node only, and showed fifty lines, of the next job as well.
def test_the_log_of_a_job_is_found_wherever_it_ran(cli, capsys):
    def heading(job):
        return f"{'=' * 42}\n[GPU 0] Starting Job #{job}\nAgent: tcp\n{'=' * 42}\n"

    first, second = (cli.log_dir / f"worker_node-{node}.log" for node in ("A_gpu0", "B_gpu1"))
    first.write_text(heading(1) + "first try\n" + heading(10) + "another job\n")
    second.write_text(heading(2) + "another job\n" + heading(1) + "second try\n" * 60)
    os.utime(first, (1, 1))
    expect(cli.logs(job_id=1), True, "result")
    said = capsys.readouterr().out
    assert said.index("worker_node-A_gpu0.log") < said.index("first try") < said.index("worker_node-B_gpu1.log")
    expect((said.count("second try"), "another job" in said), (60, False), "lines of the second attempt, and of other jobs")
    expect((cli.logs(job_id=1, gpu_id=1), "first try" in capsys.readouterr().out), (True, False), "one GPU")
    expect(cli.logs(job_id=3), False, "result for a job that has not run")
    assert "Job 3 not found" in capsys.readouterr().out


# Apptainer runs an unpacked image as well.
@pytest.mark.parametrize("unpacked", [True, False])
def test_the_image_may_be_a_directory(tmp_path, monkeypatch, capsys, unpacked):
    from continuous_cli import ContinuousCLI

    image = tmp_path / "carla.sif"
    image.mkdir() if unpacked else image.touch()
    monkeypatch.setenv("CARLA_SIF", str(image))
    for name, value in (("PROJECT_ROOT", ROOT), ("STATE_DIR", tmp_path / "state"), ("LOG_DIR", tmp_path / "logs")):
        monkeypatch.setenv(name, str(value))
    cli = ContinuousCLI()
    expect(cli.check_prerequisites(), True, "start with this image")
    monkeypatch.setenv("CARLA_SIF", str(tmp_path / "other.sif"))
    expect(cli.check_prerequisites(), False, "start with an image that is not there")
    assert str(tmp_path / "other.sif") in capsys.readouterr().out
