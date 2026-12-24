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
    continuous_cli.main()
    expect(
        seen,
        {"state": tmp_path / "state", "logs": tmp_path / "logs", "data": tmp_path / "dataset"},
        "directories addressed without --project-root",
    )
    other = tmp_path / "other"
    monkeypatch.setattr(sys, "argv", ["continuous_cli.py", "--project-root", str(other), "status"])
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


def scheduler(replies):
    cancelled = []

    def run(args, **kwargs):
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
# machine, and with other nodes of the same job in the campaign.
@pytest.mark.parametrize("state", ["running", "ended", "from elsewhere", "two nodes"])
def test_stop_leaves_the_session_alone_in_which_the_run_was_started(cli, monkeypatch, capsys, state):
    monkeypatch.setenv("SLURMD_NODENAME", "node-A.cluster")      # not what the other terminal calls it
    monkeypatch.setenv("SLURM_JOB_ID", "5555")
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
        cancelled, run = scheduler({})
        with patch("continuous_cli.subprocess.run", side_effect=run):
            expect((cli.stop(), cli.stop()), (True, True), "results of two calls")
        alone = state in ("running", "ended")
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
            expect(cli._stop_local_processes(), True, "result")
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
        expect(cli._stop_local_processes(), True, "result")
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
            cli._stop_local_processes()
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
