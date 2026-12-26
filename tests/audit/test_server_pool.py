"""CARLA server pool and evaluator launch: per-GPU HOME, device selection, the
driver-library bind, forced restarts and stopping servers with clients attached."""

import json
import os
import signal
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from audit_support import ROOT, expect, goes_on, spawn, wait_until

SLEEPER = "import time; time.sleep(120)"


def evaluator(port, spelling="split"):
    port_args = ["--port", str(port)] if spelling == "split" else [f"--port={port}"]
    return spawn([sys.executable, "-c", SLEEPER, "/workspace/leaderboard/leaderboard_evaluator.py"] + port_args)


def reap(children):
    for child in children:
        try:
            os.killpg(child.pid, signal.SIGKILL)     # its own session: this takes its children too
        except ProcessLookupError:
            pass
        child.wait()


# ------------------------------------------------------------ device selection


@pytest.mark.parametrize(
    "inherited,ordinal,expected",
    [
        (None, 3, "3"),                      # nothing inherited: ordinal is the index
        ("", 2, "2"),
        ("0,1,2,3", 2, "2"),                 # renumbered from zero (device cgroup, whole node)
        ("4,5,6,7", 0, "4"),                 # physical indices on a shared node
        ("4,5,6,7", 3, "7"),
        ("4, 5", 1, "5"),
        ("GPU-8a1b2c3d-0000-1111-2222-333344445555,GPU-9a1b2c3d-0000-1111-2222-333344445555", 1,
         "GPU-9a1b2c3d-0000-1111-2222-333344445555"),
        ("4,5", 2, "2"),                     # more workers than devices listed: unchanged behaviour
        ("all", 0, "0"),                     # not a device list
        ("NoDevFiles", 1, "1"),
    ],
)
def test_worker_ordinal_selects_the_inherited_device(inherited, ordinal, expected):
    from hpc_metrics import visible_gpu_device

    env = {} if inherited is None else {"CUDA_VISIBLE_DEVICES": inherited}
    expect(visible_gpu_device(ordinal, env), expected, f"device for worker {ordinal} of {inherited!r}")


# A list shorter than the node's worker count is not the list for these workers
# (a value carried over from a login shell, say). Mapping only the ordinals it
# covers would put two workers on one device.
@pytest.mark.parametrize(
    "env,expected",
    [
        ({"CUDA_VISIBLE_DEVICES": "4,5,6,7", "GPUS_PER_NODE": "4"}, ["4", "5", "6", "7"]),
        ({"CUDA_VISIBLE_DEVICES": "4,5,6,7", "LOCAL_GPUS": "4", "GPUS_PER_NODE": "8"}, ["4", "5", "6", "7"]),
        ({"CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7", "LOCAL_GPUS": "4"}, ["0", "1", "2", "3"]),
        ({"CUDA_VISIBLE_DEVICES": "1", "GPUS_PER_NODE": "4"}, ["0", "1", "2", "3"]),
        ({"CUDA_VISIBLE_DEVICES": "4,5", "LOCAL_GPUS": "4"}, ["0", "1", "2", "3"]),
        ({"CUDA_VISIBLE_DEVICES": "4,5", "GPUS_PER_NODE": "not a number"}, ["4", "5", "2", "3"]),
    ],
    ids=["exact", "worker-count-of-this-node", "more-devices", "leaked-single", "too-short", "count-unknown"],
)
def test_device_list_must_cover_the_workers_of_the_node(env, expected):
    from hpc_metrics import visible_gpu_device

    expect([visible_gpu_device(i, env) for i in range(4)], expected, f"devices for workers 0-3 with {env}")
    expect(len(set(expected)), 4, "distinct devices in the expectation itself")


def test_ignored_device_list_is_reported_once(capsys):
    import hpc_metrics

    env = {"CUDA_VISIBLE_DEVICES": "3", "GPUS_PER_NODE": "2"}
    hpc_metrics._SHORT_LIST_REPORTED.discard("3")
    for ordinal in (0, 1, 0):
        hpc_metrics.visible_gpu_device(ordinal, env)
    lines = [line for line in capsys.readouterr().err.splitlines() if "CUDA_VISIBLE_DEVICES=3" in line]
    expect(len(lines), 1, "warnings for three lookups against the same list")
    assert "runs 2 workers" in lines[0], lines[0]


def test_server_container_is_given_the_inherited_device(server, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6,7")
    monkeypatch.setenv("CARLA_HOME_MODE", "bind")
    env = server._container_env_for_gpu(1)
    expect(
        (env["SINGULARITYENV_CUDA_VISIBLE_DEVICES"], env["SINGULARITYENV_NVIDIA_VISIBLE_DEVICES"]),
        ("5", "5"),
        "device handed to the CARLA server of worker 1",
    )


def launch(manager):
    """Run one job up to the evaluator launch; return what would have been executed."""
    seen = {}

    def popen(argv, *, env, **kwargs):
        seen.update(argv=argv, env=env)
        return SimpleNamespace(wait=lambda timeout: 1)

    with (
        patch("manage_continuous.is_port_open", return_value=True),
        patch.object(manager, "_git_provenance", return_value=("fixture", False)),
        patch("manage_continuous.subprocess.Popen", side_effect=popen),
    ):
        manager.run_next_job()
    return seen


def test_evaluator_is_given_the_inherited_device(manager, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6,7")
    env = launch(manager)["env"]
    expect(
        (env["CUDA_VISIBLE_DEVICES"], env["SINGULARITYENV_CUDA_VISIBLE_DEVICES"]),
        ("4", "4"),
        "device handed to the evaluator of worker 0",
    )


# --------------------------------------------------------- driver-library bind


def real_template(tmp_path):
    from continuous_cli import ContinuousCLI

    with patch.dict(os.environ):
        ContinuousCLI(tmp_path)._setup_eval_env()
        return os.environ["EVAL_CMD_TEMPLATE"]


# The launcher runs on the login node; the library's name carries the compute
# node's driver version. A path fixed at submit time broke every evaluator on a
# node with another driver.
def test_launcher_fixes_no_driver_library_path(tmp_path):
    from continuous_cli import ContinuousCLI

    with patch.dict(os.environ):
        os.environ.pop("SINGULARITY_BINDPATH", None)
        ContinuousCLI(tmp_path)._setup_eval_env()
        template = os.environ["EVAL_CMD_TEMPLATE"]
        binds = os.environ["SINGULARITY_BINDPATH"]
    expect(binds, f"{tmp_path.resolve()}:/workspace", "binds fixed at submit time")
    assert "{GPUCOMP_BIND}" in template
    expect("libnvidia-gpucomp" in template + binds, False, "driver library named at submit time")


@pytest.mark.parametrize(
    "library", ["/usr/lib/x86_64-linux-gnu/libnvidia-gpucomp.so.575.57.08", "/opt/nv libs/libnvidia-gpucomp.so.1", None]
)
def test_evaluator_binds_the_library_found_on_its_node(manager, tmp_path, monkeypatch, library):
    monkeypatch.setenv("EVAL_CMD_TEMPLATE", real_template(tmp_path))
    with patch("manage_continuous.find_gpucomp", return_value=library):
        seen = launch(manager)
    script = seen["argv"][-1]
    checked = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True)
    expect(checked.returncode, 0, f"shell syntax of the rendered launch command: {checked.stderr}")
    words = subprocess.run(
        ["bash", "-c", 'eval "set -- ${1%%\\"\\$\\{CARLA_SIF\\}\\"*}"; printf "%s\\n" "$@"', "_", script.replace("\\\n", " ")],
        text=True, capture_output=True,
    ).stdout.split("\n")[:-1]
    bind = [words[i + 1] for i, word in enumerate(words) if word == "-B"]
    expect(bind, [f"{library}:{library}"] if library else [], "driver library bound on the command line")
    in_env = [b for b in seen["env"].get("SINGULARITY_BINDPATH", "").split(",") if "gpucomp" in b]
    expect(in_env, [f"{library}:{library}"] if library else [], "driver library bound through the environment")


# DATASET_DIR on a scratch filesystem, HPC_CARLA_STAGE_ROOT on a local disk. The container
# shows the project tree and nothing else of the host, so the agent wrote its results to a
# directory that went away with the container.
def test_evaluator_sees_the_directories_it_writes_to(manager, tmp_path, monkeypatch):
    import manage_continuous

    dataset, stage = tmp_path / "scratch" / "dataset", tmp_path / "local" / "stage"
    monkeypatch.setenv("DATASET_DIR", str(dataset))
    monkeypatch.setenv("HPC_CARLA_STAGE_ROOT", str(stage))
    monkeypatch.setenv("SINGULARITY_BINDPATH", "/site/data,/opt")
    with patch("manage_continuous.find_gpucomp", return_value=None):
        env = launch(manager)["env"]
    wanted = [f"{dataset}:{dataset}", f"{stage}:{stage}"]
    expect(env["SINGULARITY_BINDPATH"].split(","), ["/site/data", "/opt"] + wanted, "binds for Singularity")
    expect(env["APPTAINER_BINDPATH"].split(","), wanted, "binds for Apptainer")
    expect((dataset.is_dir(), stage.is_dir()), (True, True), "directories to bind exist")
    expect(env["SINGULARITYENV_HPC_CARLA_STAGE_ROOT"], str(stage), "stage root inside")
    expect(manage_continuous._dirs_outside(tmp_path, str(dataset), None), [], "directories to bind inside the project")


# `stop --force` finds the campaign's evaluations by it, also those that run inside a container.
def test_evaluator_carries_the_name_of_its_campaign(manager):
    with patch("manage_continuous.find_gpucomp", return_value=None):
        env = launch(manager)["env"]
    names = [prefix + "HPC_CARLA_CAMPAIGN" for prefix in ("", "SINGULARITYENV_", "APPTAINERENV_")]
    expect([env.get(name) for name in names], [str(manager.state_dir.resolve())] * 3, "campaign")


# The default has the user's id in it, which can be another one in the container
# (`--fakeroot`). Scheduler and watchdog would look for the frames in the wrong place.
def test_evaluator_is_told_the_default_stage_root(manager, monkeypatch):
    from team_code.sensor_stager import node_stage_root

    monkeypatch.delenv("HPC_CARLA_STAGE_ROOT")
    with patch("manage_continuous.find_gpucomp", return_value=None):
        env = launch(manager)["env"]
    expect(env["SINGULARITYENV_HPC_CARLA_STAGE_ROOT"], node_stage_root(), "stage root inside")
    assert "hpc_carla_stage" not in env.get("SINGULARITY_BINDPATH", ""), "/dev/shm is there anyway"


@pytest.mark.parametrize(
    "configured,exists,expected",
    [("", False, None), ("/site/libnvidia-gpucomp.so.1", True, "/site/libnvidia-gpucomp.so.1"),
     ("/login-node-only/libnvidia-gpucomp.so.1", False, "/found/on/this/node")],
)
def test_configured_library_must_exist_on_the_node(monkeypatch, configured, exists, expected):
    import manage_continuous

    monkeypatch.setenv("HPC_CARLA_GPUCOMP_LIB", configured)
    with (
        patch("manage_continuous.os.path.exists", return_value=exists),
        patch("manage_continuous.find_gpucomp", return_value="/found/on/this/node"),
    ):
        expect(manage_continuous._evaluator_gpucomp(), expected, f"library for HPC_CARLA_GPUCOMP_LIB={configured!r}")


# ---------------------------------------------------------------- per-GPU HOME


def runtime(server, *, rc=0, mounts_home=True, raises=None):
    """Stand-in for `singularity exec --home SRC:/carla_home IMAGE sh -c ...`."""
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        if raises:
            raise raises
        assert argv[:3] == ["singularity", "exec", "--home"], argv
        source, destination = argv[3].split(":")
        assert destination == "/carla_home" and 'test "$HOME" = /carla_home' in argv[-1]
        if rc == 0 and mounts_home:
            (Path(source) / f".home_check_{os.getpid()}").touch()
        return SimpleNamespace(returncode=rc, stdout="", stderr="FATAL: home directory not permitted\n")

    return calls, run


def home_args(server):
    with patch.object(server, "_find_gpucomp", return_value=None):
        args = server._build_run_args(0, 2000, 7000)
    home = f"{server._gpu_home(0)}:/carla_home"
    flags = [args[i - 1] for i, value in enumerate(args) if value == home]
    return flags, server._container_env_for_gpu(0)


# Binding the directory at /carla_home never made it HOME: the runtime refuses
# the SINGULARITYENV_HOME override, so every server shared ~/.config/Epic.
def test_home_flag_is_used_once_the_runtime_is_seen_to_honour_it(server):
    calls, run = runtime(server)
    with patch.object(server.subprocess, "run", side_effect=run):
        flags, env = home_args(server)
        home_args(server)
    expect(flags, ["--home"], "how the per-GPU directory is mounted")
    expect(
        [key for key in env if key.endswith("ENV_HOME")], [], "HOME overrides the runtime would refuse"
    )
    expect(env["SINGULARITYENV_XDG_CACHE_HOME"], "/carla_home/.cache", "shader cache location")
    expect(len(calls), 1, "runtime checks per process")
    expect(list(server._gpu_home(0).glob(".home_check_*")), [], "check files left in the server's home")


@pytest.mark.parametrize(
    "outcome",
    [dict(rc=255), dict(rc=0, mounts_home=False), dict(raises=FileNotFoundError("singularity")),
     dict(raises=subprocess.TimeoutExpired("singularity", 120))],
    ids=["refused", "not-mounted", "no-runtime", "hangs"],
)
def test_launch_is_unchanged_when_the_home_flag_cannot_be_confirmed(server, outcome):
    calls, run = runtime(server, **outcome)
    with patch.object(server.subprocess, "run", side_effect=run):
        flags, env = home_args(server)
    expect(flags, ["-B"], "how the per-GPU directory is mounted")
    expect(env.get("SINGULARITYENV_HOME"), "/carla_home", "legacy environment kept as it was")


@pytest.mark.parametrize("mode,expected", [("flag", ["--home"]), ("bind", ["-B"])])
def test_home_mode_can_be_forced_without_a_check(server, monkeypatch, mode, expected):
    monkeypatch.setenv("CARLA_HOME_MODE", mode)
    calls, run = runtime(server, raises=AssertionError("the runtime must not be probed"))
    with patch.object(server.subprocess, "run", side_effect=run):
        flags, _ = home_args(server)
    expect((flags, calls), (expected, []), f"mount and checks with CARLA_HOME_MODE={mode}")


# The check above shows that the runtime honours --home, not that CARLA boots
# with it. A boot that fails with --home is repeated with the launch that ran
# before, and that launch keeps all of its attempts.
@pytest.fixture
def boots(server, monkeypatch):
    """Drive ensure() without a simulator: record each launch; `healthy` decides its fate."""
    launches = []
    fate = {"healthy": lambda mode: True}
    monkeypatch.setenv("CARLA_BOOT_ATTEMPTS", "3")
    monkeypatch.setattr(server, "is_port_open", lambda host, port: False)
    monkeypatch.setattr(server, "_kill_gpu_server", lambda gpu, rpc: True)
    monkeypatch.setattr(server, "_find_gpucomp", lambda: None)

    def popen(argv, **kwargs):
        launches.append("--home" if "--home" in argv else "-B")
        return SimpleNamespace(pid=4000 + len(launches))

    monkeypatch.setattr(server.subprocess, "Popen", popen)
    monkeypatch.setattr(server, "_wait_healthy", lambda rpc, pid, timeout: fate["healthy"](launches[-1]))
    _, run = runtime(server)                      # the runtime honours --home
    monkeypatch.setattr(server.subprocess, "run", run)
    return launches, fate


def boot_events(server):
    log = server.STATE_DIR / "metrics" / "servers" / server.NODE_NAME / "carla_pool.jsonl"
    if not log.exists():
        return []
    events = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    return [(e["home_mode"], e["listening"]) for e in events if e.get("event") == "boot"]


def test_boot_with_home_flag_needs_one_launch(server, boots):
    launches, _ = boots
    expect(server.ensure(0, 2000, 100, 5000), 0, "ensure")
    expect(launches, ["--home"], "launches")
    expect(boot_events(server), [("flag", True)], "boot telemetry")


def test_failed_home_boot_is_repeated_with_the_previous_launch(server, boots, capsys):
    launches, fate = boots
    fate["healthy"] = lambda mode: mode == "-B"
    expect(server.ensure(0, 2000, 100, 5000), 0, "ensure where only the previous launch boots")
    expect(launches, ["--home", "-B"], "launches")
    expect(boot_events(server), [("flag", False), ("bind", True)], "boot telemetry")
    assert "repeating it with the shared-HOME launch" in capsys.readouterr().err
    expect(server._park_path(0).exists(), False, "GPU parked")
    # Same process: this GPU stays on the launch that booted, another GPU still tries --home.
    del launches[:]
    server.ensure(0, 2000, 100, 5000)
    server.ensure(1, 2000, 100, 5000)
    expect(launches, ["-B", "--home", "-B"], "later launches of gpu 0, then gpu 1")


def test_previous_launch_keeps_all_its_attempts(server, boots):
    launches, fate = boots
    fate["healthy"] = lambda mode: False
    expect(server.ensure(0, 2000, 100, 5000), 3, "ensure where nothing boots")
    expect(launches, ["--home", "-B", "-B", "-B"], "launches with CARLA_BOOT_ATTEMPTS=3")
    expect(server._park_path(0).exists(), True, "GPU parked")


def test_single_attempt_still_reaches_the_previous_launch(server, boots, monkeypatch):
    launches, fate = boots
    monkeypatch.setenv("CARLA_BOOT_ATTEMPTS", "1")
    fate["healthy"] = lambda mode: mode == "-B"
    expect(server.ensure(0, 2000, 100, 5000), 0, "ensure with one attempt")
    expect(launches, ["--home", "-B"], "launches")


@pytest.mark.parametrize("mode,flag", [("flag", "--home"), ("bind", "-B")])
def test_forced_home_mode_is_not_switched(server, boots, monkeypatch, mode, flag):
    launches, fate = boots
    monkeypatch.setenv("CARLA_HOME_MODE", mode)
    fate["healthy"] = lambda mode: False
    expect(server.ensure(0, 2000, 100, 5000), 3, "ensure where nothing boots")
    expect(launches, [flag] * 3, f"launches with CARLA_HOME_MODE={mode}")


def test_unconfirmed_home_flag_adds_no_launch(server, boots, monkeypatch):
    launches, fate = boots
    _, run = runtime(server, rc=255)              # the runtime refuses --home
    monkeypatch.setattr(server.subprocess, "run", run)
    fate["healthy"] = lambda mode: False
    expect(server.ensure(0, 2000, 100, 5000), 3, "ensure where nothing boots")
    expect(launches, ["-B"] * 3, "launches")
    expect(boot_events(server), [("bind", False)] * 3, "boot telemetry")


# ------------------------------------------------------------- forced restart


@pytest.fixture
def listening(server, monkeypatch):
    """A server whose RPC port answers and whose process looks healthy."""
    actions = []
    monkeypatch.setattr(server, "_servers_on_port", lambda gpu, rpc: ([1], {}))
    monkeypatch.setattr(server, "is_port_open", lambda host, port: port == 2000)
    monkeypatch.setattr(server, "_wedged_pid_on_port", lambda rpc: None)
    monkeypatch.setattr(server, "_kill_gpu_server", lambda gpu, rpc: actions.append(("kill", gpu, rpc)))
    monkeypatch.setattr(server, "start_one", lambda gpu, rpc, tm: actions.append(("start", gpu, rpc, tm)) or 4242)
    monkeypatch.setattr(server, "_wait_healthy", lambda rpc, pid, timeout: True)
    return actions


# A hung server keeps accepting connections, so "the port answers" kept it in
# place whatever asked for a restart (restart-gpu, the watchdog, a failed job).
def test_restart_request_replaces_a_server_that_still_listens(server, listening):
    expect(server.ensure(0, 2000, 100, 5000), 0, "ensure on a listening server")
    expect(listening, [], "actions without a restart request")
    expect(server.ensure(0, 2000, 100, 5000, force=True), 0, "forced ensure")
    expect(listening, [("kill", 0, 2000), ("start", 0, 2000, 7000)], "actions on a restart request")


def test_force_reaches_ensure_from_the_command_line(server, monkeypatch):
    seen = {}
    monkeypatch.setattr(server, "ensure", lambda *args, **kwargs: seen.update(args=args, **kwargs) or 0)
    for extra, expected in (([], False), (["--force"], True)):
        monkeypatch.setattr(sys, "argv", ["carla_server_manager.py", "ensure", "--gpu", "2"] + extra)
        server.main()
        expect(seen["force"], expected, f"force with arguments {extra}")


# ------------------------------------------------- servers with clients attached


def test_evaluators_are_matched_by_their_own_rpc_port(server):
    children = {
        "split": evaluator(2000),
        "equals": evaluator(2000, "equals"),
        "next_gpu": evaluator(2100),
        "prefix": evaluator(20000),
        "tm_port": spawn([sys.executable, "-c", SLEEPER, "leaderboard_evaluator.py", "--trafficManagerPort", "2000"]),
        "wrapper": spawn(["bash", "-c", "sleep 120; : python leaderboard_evaluator.py --port 2000"]),
        "other": spawn([sys.executable, "-c", SLEEPER, "--port", "2000"]),
    }
    try:
        ours = {child.pid: name for name, child in children.items()}
        matched = sorted(ours[pid] for pid in server._evaluator_pids_on_port(2000) if pid in ours)
        expect(matched, ["equals", "split"], "processes taken for the evaluator on port 2000")
    finally:
        reap(children.values())


# A new run finds the server of an evaluation that is still going on. It stays up,
# and the log says why this GPU takes no job for now.
def test_a_server_with_an_evaluator_is_kept_and_reported(server, monkeypatch, capsys):
    monkeypatch.setattr(server, "is_port_open", lambda *_: True)
    monkeypatch.setattr(server, "_wedged_pid_on_port", lambda rpc: None)
    monkeypatch.setattr(server, "ensure", lambda *_: pytest.fail("the server was started again"))
    monkeypatch.setattr(server, "_evaluator_pids_on_port", lambda rpc: [41] if rpc == 2000 else [])
    monkeypatch.setattr(server, "_servers_on_port", lambda gpu, rpc: ([1 + gpu], {}))
    started = server.start_pool([0, 1], 2000, 100, 5000)
    expect([started[gpu].get("in_use_by") for gpu in "01"], [[41], None], "evaluators reported per GPU")
    assert "gpu0: evaluator pid(s) [41] of an earlier run" in capsys.readouterr().out


@pytest.fixture
def pool(server, monkeypatch):
    """Two servers on record. These tests end the evaluators they find on the ports, so
    the ports must be ones that no real evaluation on this machine can have."""
    held = [socket.socket() for _ in range(3)]
    for unused in held:
        unused.bind(("127.0.0.1", 0))
    ports, stopped = [unused.getsockname()[1] for unused in held], []
    server._write_state({"servers": {
        str(gpu): {"gpu": gpu, "rpc_port": ports[gpu], "tm_port": 1, "pid": 1 + gpu} for gpu in (0, 1)}})
    monkeypatch.setattr(server, "_servers_on_port", lambda gpu, rpc, adopted=True: ([1 + gpu], {}))
    monkeypatch.setattr(server, "_kill_gpu_server", lambda gpu, rpc, adopted=True: stopped.append(gpu) or True)
    yield SimpleNamespace(stopped=stopped, second=ports[1], outside=ports[2])
    for unused in held:
        unused.close()


# A local run is in no scheduler job that reaps it: its servers have to be
# stopped when it ends, but not under an evaluation that is still running.
def test_idle_only_stop_leaves_the_server_that_is_in_use(server, pool):
    client = evaluator(pool.second)
    try:
        server.stop_pool(idle_only=True)
        expect(pool.stopped, [0], "servers stopped while gpu 1 has a client")
        expect(goes_on(client), True, "the client left alone")
    finally:
        reap([client])
    server.stop_pool(idle_only=True)
    expect(pool.stopped, [0, 0, 1], "servers stopped once the client is gone")


def test_forced_stop_ends_the_clients_first(server, pool):
    client, bystander = evaluator(pool.second), evaluator(pool.outside)
    try:
        server.stop_pool(kill_clients=True)
        expect(client.wait(timeout=10), -9, "exit status of the client on a pool port")
        expect(sorted(pool.stopped), [0, 1], "servers stopped")
        expect(goes_on(bystander), True, "an evaluator on a port outside this pool left alone")
    finally:
        reap([client, bystander])


def test_plain_stop_is_what_it_was(server, pool):
    client = evaluator(pool.second)
    try:
        server.stop_pool()
        expect(sorted(pool.stopped), [0, 1], "servers stopped")
        expect(goes_on(client), True, "the client left alone")
    finally:
        reap([client])


# `stop` said STOPPED whatever had happened, and so did `continuous_cli.py stop --force`.
# A port can also stay open because another program has taken it: that server is gone.
@pytest.mark.parametrize("outcome, left, status, said", [
    (lambda gpu: True, [], 0, "STOPPED\n"),
    (lambda gpu: gpu != 1, [os.getpid()], 1, "NOT STOPPED: the server of gpu 1"),
    (lambda gpu: 1 // gpu, [os.getpid()], 1, "NOT STOPPED: the server of gpu 0"),
    (lambda gpu: gpu != 1, [], 0, "STOPPED\n"),
], ids=["stopped", "still-there", "error", "port-of-another-program"])
def test_stop_says_whether_the_servers_are_gone(server, pool, monkeypatch, capsys, outcome, left, status, said):
    signalled = set()
    monkeypatch.setattr(server, "_kill_gpu_server", lambda gpu, rpc, adopted: signalled.add(gpu) or outcome(gpu))
    monkeypatch.setattr(server, "_servers_on_port",
                        lambda gpu, rpc, adopted=True: (left if gpu in signalled else [1 + gpu], {}))
    monkeypatch.setattr(sys, "argv", ["carla_server_manager.py", "stop"])
    returned = server.main()
    out = capsys.readouterr()
    assert said in out.out + out.err
    expect(returned, status, "exit status")


# ------------------------------------------------------------------ boots


# A server that dies stays a zombie of the process that started it, and signal 0 reaches
# a zombie. Each failed boot therefore took the full CARLA_BOOT_TIMEOUT_SEC, and with a
# broken image an eight-GPU node took an hour before its first worker started.
def test_a_dead_server_is_noticed_at_once(server):
    dead = subprocess.Popen(["true"])
    wait_until(lambda: server._proc_state(dead.pid) == "Z")
    try:
        with socket.socket() as unused:
            unused.bind(("127.0.0.1", 0))
            begin = time.monotonic()
            expect(server._wait_healthy(unused.getsockname()[1], dead.pid, 6), False, "healthy")
            assert time.monotonic() - begin < 3, "waited for a server that was dead"
    finally:
        dead.wait()


# A request left over from an earlier run replaced the new server before its first job.
# One that arrives during the boot is about the new server, and stays.
def test_a_new_server_answers_the_requests_made_before_it(server, boots):
    _, fate = boots
    flag = server.STATE_DIR / "restart" / f"{server.NODE_NAME}_gpu0.restart"
    flag.parent.mkdir(parents=True)
    flag.write_text("operator restart-gpu\n")
    expect(server.ensure(0, 2000, 100, 5000), 0, "ensure")
    expect(flag.exists(), False, "request made before the boot")
    fate["healthy"] = lambda mode: flag.write_text("job 7\n") or True
    expect(server.ensure(0, 2000, 100, 5000), 0, "ensure")
    expect(flag.exists(), True, "request made during the boot")


def test_boot_time_leaves_the_home_check_out(server, boots, monkeypatch):
    check = server.subprocess.run
    monkeypatch.setattr(server.subprocess, "run", lambda *args, **kwargs: time.sleep(0.5) or check(*args, **kwargs))
    server.ensure(0, 2000, 100, 5000)
    log = server.STATE_DIR / "metrics" / "servers" / server.NODE_NAME / "carla_pool.jsonl"
    seconds = json.loads(log.read_text().splitlines()[0])["ready_seconds"]
    assert seconds < 0.4, f"boot time on record: {seconds}"


# The coordinator ends a run whose GPUs have had no server for long enough. Each failed
# recovery wrote the record anew.
def test_park_record_keeps_the_time_it_began(server, boots, monkeypatch):
    _, fate = boots
    fate["healthy"] = lambda mode: False
    record = server._park_path(0)
    clock = [1000.0]
    monkeypatch.setattr(server.time, "time", lambda: clock[0])
    for clock[0] in (1000.0, 1400.0):
        expect(server.ensure(0, 2000, 100, 5000), 3, "ensure without a healthy boot")
    expect(json.loads(record.read_text())["since"], 1000.0, "parked since")
    fate["healthy"] = lambda mode: True
    expect((server.ensure(0, 2000, 100, 5000), record.exists()), (0, False), "ensure and park record after a boot")
    fate["healthy"] = lambda mode: False
    clock[0] = 9000.0
    server.ensure(0, 2000, 100, 5000)
    expect(json.loads(record.read_text())["since"], 9000.0, "parked since, after a server in between")


# ---------------------------------------------- two campaigns on one machine


SINGULARITY = """\
#!{python}
import socket, sys
port = [int(a.split("=")[1]) for a in sys.argv if a.startswith("-carla-rpc-port=")]
if not port:
    sys.exit(1)
listener = socket.socket()
listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
listener.bind(("127.0.0.1", port[0]))
listener.listen(50)
while True:
    listener.accept()[0].close()
"""


@pytest.fixture
def machine(tmp_path):
    """Runs the real server manager for any campaign on a free port, with a stand-in for CARLA."""
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "singularity").write_text(SINGULARITY.format(python=sys.executable))
    (tmp_path / "bin" / "singularity").chmod(0o755)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    def manage(campaign, *command, **more):
        env = dict(os.environ, STATE_DIR=str(tmp_path / campaign), LOG_DIR=str(tmp_path / "logs"),
                   PATH=f"{tmp_path / 'bin'}:{os.environ['PATH']}", CARLA_HOME_MODE="bind", CARLA_BOOT_ATTEMPTS="1",
                   CARLA_BOOT_TIMEOUT_SEC="10", BASE_RPC_PORT=str(port), TM_OFFSET="0" if port > 60000 else "3", **more)
        done = subprocess.run([sys.executable, str(ROOT / "carla_server_manager.py"), *command],
                              env=env, capture_output=True, text=True, timeout=60)
        return done.returncode, done.stdout + done.stderr

    def servers():
        out = subprocess.run(["pgrep", "-f", f"carla-rpc-port={port}"], capture_output=True, text=True).stdout
        return [int(pid) for pid in out.split()]

    yield SimpleNamespace(manage=manage, servers=servers, port=port, root=tmp_path)
    for pid in servers():
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


# Two campaigns with their own STATE_DIR take the same ports on a machine they share.
# The second one drove its agents in the simulator of the first, and both evaluations
# ticked it. `restart-gpu` and `stop --force` of the one ended the other's server.
def test_a_campaign_leaves_the_servers_of_another_alone(machine):
    expect(machine.manage("first", "ensure", "--gpu", "0")[0], 0, "first campaign's server")
    (owner,) = machine.servers()
    for command in (["ensure", "--gpu", "0"], ["ensure", "--gpu", "0", "--force"]):
        status, out = machine.manage("second", *command)
        expect(status, 3, f"`{' '.join(command)}` of the second campaign")
        assert f"belongs to the campaign in {machine.root / 'first'}" in out and "BASE_RPC_PORT" in out, out
    (parked,) = (machine.root / "second" / "parked").iterdir()
    assert "belongs to the campaign" in json.loads(parked.read_text())["reason"]
    assert '"listening": false' in machine.manage("second", "start", "--gpus", "0")[1]
    (machine.root / "second" / "carla_servers_node-A.json").write_text(json.dumps(       # an old record
        {"servers": {"0": {"gpu": 0, "rpc_port": machine.port, "tm_port": 1, "pid": 1}}}))
    machine.manage("second", "stop", "--kill-clients")
    expect(machine.servers(), [owner], "servers after everything the second campaign tried")
    expect(machine.manage("first", "stop")[0], 0, "`stop` of the first campaign")
    expect(machine.servers(), [], "servers after that")


# The campaign had run on these ports before, so its record of the server that it had then
# made any listener its own: it drove its agents there, and ended it afterwards.
def test_a_record_does_not_make_a_later_server_ours(machine):
    expect(machine.manage("first", "ensure", "--gpu", "0")[0], 0, "first campaign's server")
    expect(machine.manage("first", "stop")[0], 0, "`stop`")
    by_hand = spawn([str(machine.root / "bin" / "singularity"), f"-carla-rpc-port={machine.port}"])
    try:
        wait_until(lambda: is_listening(machine.port))
        assert '"listening": false' in machine.manage("first", "start", "--gpus", "0")[1]
        for command in (["ensure", "--gpu", "0"], ["ensure", "--gpu", "0", "--force"]):
            status, out = machine.manage("first", *command)
            expect(status, 3, f"`{' '.join(command)}` on a port that somebody else has")
            assert "a program that this campaign did not start" in out, out
        assert "did not start" in machine.manage("first", "health")[1]
        for how in ([], ["--idle-only"], ["--kill-clients"]):
            expect(machine.manage("first", "stop", *how)[0], 0, f"exit status of `stop {how}`")
        expect(goes_on(by_hand), True, "the server that was started by hand left alone")
        expect(machine.manage("first", "ensure", "--gpu", "0", CARLA_ADOPT_SERVERS="1")[0], 0, "`ensure` when told to")
    finally:
        by_hand.kill()
        by_hand.wait()


# An allowed server is not ours to end when the run is over, whatever the record says.
def test_stop_leaves_an_adopted_server_up(machine):
    by_hand = spawn([str(machine.root / "bin" / "singularity"), f"-carla-rpc-port={machine.port}"])
    try:
        wait_until(lambda: is_listening(machine.port))
        (machine.root / "first").mkdir()
        (machine.root / "first" / "carla_servers_node-A.json").write_text(json.dumps(       # an old record
            {"servers": {"0": {"gpu": 0, "rpc_port": machine.port, "tm_port": 1, "pid": 1}}}))
        for command in (["ensure", "--gpu", "0"], ["stop"], ["stop", "--kill-clients"]):
            expect(machine.manage("first", *command, CARLA_ADOPT_SERVERS="1")[0], 0, " ".join(command))
            expect(goes_on(by_hand), True, f"the server that was started by hand left alone by `{' '.join(command)}`")
        # A restart is asked for when it hangs. Going on takes a new one then.
        expect(machine.manage("first", "ensure", "--gpu", "0", "--force", CARLA_ADOPT_SERVERS="1")[0], 0, "restart")
        expect(by_hand.wait(timeout=10), -signal.SIGTERM, "exit status of the server that was started by hand")
        expect(len(machine.servers()), 1, "servers")
    finally:
        by_hand.kill()
        by_hand.wait()


# The container can come without the environment of the program that starts it. All of a server's
# processes are one process group, and one that says whose it is speaks for the others.
@pytest.mark.parametrize("speaker", [10, 11])
@pytest.mark.parametrize("says, expected", [("this", ([10, 11], {})), ("/other", ([], {10: "/other", 11: "/other"}))])
def test_one_process_speaks_for_its_server(server, monkeypatch, says, expected, speaker):
    says = server.THIS_CAMPAIGN if says == "this" else says
    monkeypatch.setattr(server, "_pids_on_port", lambda rpc: [10, 11])
    monkeypatch.setattr(server.os, "getpgid", lambda pid: 10)
    monkeypatch.setattr(server, "campaign_of", lambda pid: says if pid == speaker else None)
    expect(server._servers_on_port(0, 2000), expected, "this campaign's processes and those of others")


# `stop --force` ended every evaluation on the ports of its record. The campaign next door has one
# there when its server has just crashed: nothing on the port says whose it is then.
@pytest.mark.parametrize("server_of", [None, "another program"])
def test_forced_stop_leaves_the_evaluations_of_others(server, pool, monkeypatch, server_of):
    marked = {}
    for whose in (server.THIS_CAMPAIGN, "/another/campaign", None):
        with monkeypatch.context() as environment:
            if whose:
                environment.setenv(server.CAMPAIGN_ENV, whose)
            marked[whose] = evaluator(pool.second)
    monkeypatch.setattr(server, "_servers_on_port", lambda gpu, rpc, adopted=True: ([], {1: None} if server_of else {}))
    try:
        server.stop_pool(kill_clients=True)
        expect(marked.pop(server.THIS_CAMPAIGN).wait(timeout=10), -9, "exit status of this campaign's evaluation")
        # One that does not say belongs to the server it drives on.
        unknown = marked.pop(None)
        if server_of is None:
            expect(unknown.wait(timeout=10), -9, "exit status of one that does not say whose it is")
        else:
            expect(goes_on(unknown), True, "one on the server of another program left alone")
        expect(goes_on(marked["/another/campaign"]), True, "another campaign's evaluation left alone")
    finally:
        reap(marked.values())
        if server_of:
            reap([unknown])


# It takes a server minutes to open its port. Until then it was taken for a dead one of ours.
def test_a_server_that_somebody_is_starting_is_left_alone(machine):
    (machine.root / "slow.py").write_text("import time\ntime.sleep(60)\n")
    by_hand = spawn([sys.executable, str(machine.root / "slow.py"), f"-carla-rpc-port={machine.port}"])
    try:
        expect(machine.manage("first", "ensure", "--gpu", "0")[0], 3, "`ensure`")
        expect(goes_on(by_hand), True, "the server that is starting left alone")
    finally:
        by_hand.kill()
        by_hand.wait()


def test_a_port_is_not_free_while_somebody_is_starting_a_server_there(server, monkeypatch):
    monkeypatch.setattr(server, "_servers_on_port", lambda gpu, rpc, adopted=True: ([], {7: None}))
    monkeypatch.setattr(server, "is_port_open", lambda host, port: False)
    expect(server._kill_gpu_server(0, 2000), False, "port free")


# The run before this one had other ports. Its record of the server that one of its evaluations
# still drives on is overwritten by now: `stop --force` ended the evaluation, said that all was
# stopped, and left that server on its GPU.
@pytest.mark.parametrize("how", [["--kill-clients"], ["--idle-only"], []], ids=" ".join)
def test_stop_finds_the_servers_of_an_earlier_run_with_other_ports(machine, how):
    expect(machine.manage("first", "ensure", "--gpu", "0")[0], 0, "server of the earlier run")
    expect(machine.manage("second", "stop", *how)[0], 0, "`stop` of another campaign")
    expect(len(machine.servers()), 1, "servers after that")
    record = machine.root / "first" / "carla_servers_node-A.json"
    record.write_text('{"servers": {}}')
    evaluation = spawn_for(machine.root / "first", machine.port)
    try:
        status, out = machine.manage("first", "stop", *how)
        expect(status, 0, "exit status")
        if how == ["--idle-only"]:
            assert f"STOPPED, except the server of port {machine.port} (in use)" in out, out
            expect((len(machine.servers()), goes_on(evaluation)), (1, True), "server and its evaluation")
            reap([evaluation])
            assert machine.manage("first", "stop", *how)[1].endswith("STOPPED\n")
        expect(machine.servers(), [], "servers")
        expect(goes_on(evaluation), how == [], "the evaluation goes on")
    finally:
        reap([evaluation])


def spawn_for(campaign, port):
    with patch.dict(os.environ, HPC_CARLA_CAMPAIGN=str(campaign.resolve())):
        return evaluator(port)


# The coordinator before this one was killed, and its workers go on. They would take jobs for the
# GPUs of the new workers.
def test_a_new_run_ends_the_workers_of_a_coordinator_that_is_gone(machine):
    script = machine.root / "persistent_carla_worker.sh"
    script.write_text("sleep 120\n")
    workers = {}
    try:
        for campaign in ("first", "second"):
            with patch.dict(os.environ, HPC_CARLA_CAMPAIGN=str((machine.root / campaign).resolve())):
                workers[campaign] = spawn(["bash", str(script)])
        status, out = machine.manage("first", "start", "--gpus", "0")
        expect(status, 0, "exit status")
        assert f"ended workers whose coordinator is gone (process group {workers['first'].pid})" in out, out
        expect(workers["first"].wait(timeout=10), -signal.SIGTERM, "exit status of the worker")
        expect(goes_on(workers["second"]), True, "the worker of another campaign goes on")
    finally:
        reap(workers.values())


# A plain `stop` takes no server away from an evaluation. In the seconds in which its container
# starts there are only the shells around it, whose command line is one long word.
@pytest.mark.parametrize("campaign", ["first", "second", None])
def test_an_evaluation_that_is_only_starting_keeps_its_server(machine, campaign):
    expect(machine.manage("first", "ensure", "--gpu", "0")[0], 0, "server")
    name = {} if campaign is None else {"HPC_CARLA_CAMPAIGN": str((machine.root / campaign).resolve())}
    with patch.dict(os.environ, name):
        starting = spawn(["bash", "-c", f"sleep 60; python3 leaderboard_evaluator.py --port \"{machine.port}\" --x 1"])
        next_gpu = spawn(["bash", "-c", f"sleep 60; python3 leaderboard_evaluator.py --port \"{machine.port}1\""])
    try:
        expect(machine.manage("first", "stop", "--idle-only")[0], 0, "exit status")
        # A shell that no campaign has started can be anybody's, for example `watch` or an editor.
        expect(len(machine.servers()), int(campaign is not None), "servers while an evaluation is starting")
        reap([starting])
        machine.manage("first", "stop", "--idle-only")
        expect(machine.servers(), [], "servers after that")
    finally:
        reap([starting, next_gpu])


# Nodes that are only simulated share a machine. Each looks after its own servers when its
# coordinator ends; a forced stop is for all of them. A server that was started without a node's
# name (outside SLURM) belongs to the machine's own name.
@pytest.mark.parametrize("node", ["node-B", ""])
def test_the_servers_of_other_nodes_are_left_to_them(machine, node):
    expect(machine.manage("first", "ensure", "--gpu", "0", SLURMD_NODENAME=node)[0], 0, "the other node's server")
    for how, left in ([], 1), (["--idle-only"], 1), (["--kill-clients"], 0):
        expect(machine.manage("first", "stop", *how)[0], 0, f"exit status of `stop {how}` on node-A")
        expect(len(machine.servers()), left, f"servers after `stop {how}` on node-A")


# No GPU is known for such a server, so none is taken out of use when it cannot be ended.
def test_a_server_without_a_record_is_named_by_its_port(server, monkeypatch, capsys):
    stubborn = spawn([sys.executable, "-c", SLEEPER])
    monkeypatch.setattr(server, "servers_of_campaign", lambda state_dir: {stubborn.pid: 2000})
    monkeypatch.setattr(server, "_servers_on_port", lambda gpu, rpc, adopted=True: ([stubborn.pid], {}))
    kill = server._kill_gpu_server
    monkeypatch.setattr(server, "_kill_gpu_server", lambda gpu, rpc, adopted: kill(gpu, rpc, 0.1, adopted))
    monkeypatch.setattr(sys, "argv", ["carla_server_manager.py", "stop"])
    try:
        expect(server.main(), 1, "exit status")
    finally:
        reap([stubborn])
    assert "NOT STOPPED: the server of port 2000 is still there" in capsys.readouterr().err
    expect(list(server.STATE_DIR.glob("parked/*")), [], "GPUs taken out of use")


# A server from before they carried the name of their campaign: the record tells its process group.
def test_a_server_without_a_mark_is_known_by_the_record_of_its_process_group(machine):
    earlier = spawn([str(machine.root / "bin" / "singularity"), f"-carla-rpc-port={machine.port}"])
    try:
        wait_until(lambda: is_listening(machine.port))
        (machine.root / "first").mkdir()
        (machine.root / "first" / "carla_servers_node-A.json").write_text(json.dumps(
            {"servers": {"0": {"gpu": 0, "rpc_port": machine.port, "tm_port": 1, "pid": earlier.pid}}}))
        expect(machine.manage("first", "ensure", "--gpu", "0")[0], 0, "`ensure`")
        expect(goes_on(earlier), True, "the server left alone")
        expect(machine.manage("first", "stop")[0], 0, "`stop`")
        expect(earlier.wait(timeout=10), -signal.SIGTERM, "exit status of the server")
    finally:
        earlier.kill()
        earlier.wait()


# Ending takes a crashed simulator a moment, in which it has no command line any more, but still
# its port. That is not a stranger, for whom the GPU would be left alone for five minutes.
def test_a_server_that_is_just_ending_is_waited_for(machine):
    ending = subprocess.Popen([sys.executable, "-c", f"""if True:
        import socket, time
        listener = socket.create_server(("127.0.0.1", {machine.port}))
        time.sleep(2)"""])
    try:
        wait_until(lambda: is_listening(machine.port))
        expect(machine.manage("first", "ensure", "--gpu", "0", "--force")[0], 0, "`ensure`")
        expect(len(machine.servers()), 1, "servers")
    finally:
        ending.kill()
        ending.wait()


def is_listening(port):
    try:
        socket.create_connection(("127.0.0.1", port), timeout=1).close()
    except OSError:
        return False
    return True


# KEEP_CARLA_SERVERS=1 leaves the servers up for the next run of the same campaign.
def test_a_campaign_finds_its_own_servers_again(machine):
    machine.manage("first", "ensure", "--gpu", "0")
    kept = machine.servers()
    expect(machine.manage("first", "ensure", "--gpu", "0")[0], 0, "`ensure` of the next run")
    (machine.root / "first" / "carla_servers_node-A.json").unlink()
    expect(machine.manage("first", "ensure", "--gpu", "0")[0], 0, "`ensure` without the record of it")
    expect(machine.servers(), kept, "servers")


# Anything can listen on the port. A server that somebody started by hand has to be named.
def test_an_unknown_listener_is_used_only_on_request(machine):
    with socket.socket() as other:
        other.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        other.bind(("127.0.0.1", machine.port))
        other.listen(50)
        status, out = machine.manage("first", "ensure", "--gpu", "0")
        expect(status, 3, "`ensure` on a port in use")
        assert "a program that this campaign did not start" in out, out
        expect(machine.manage("first", "ensure", "--gpu", "0", CARLA_ADOPT_SERVERS="1")[0], 0, "`ensure` when told to")


# About one in 800 connections that were closed as soon as they were open made CARLA 0.9.10.1
# crash. The scheduler made one before every job, and the server manager one at each look.
def test_a_look_at_the_port_does_not_touch_the_server(monkeypatch):
    import hpc_metrics

    with socket.socket() as carla:
        carla.bind(("127.0.0.1", 0))
        port = carla.getsockname()[1]
        expect(hpc_metrics.is_port_open("127.0.0.1", port), False, "port on which nothing listens yet")
        carla.listen(5)
        expect([hpc_metrics.is_port_open("127.0.0.1", p) for p in (port, str(port))], [True, True], "open port")
        carla.setblocking(False)
        with pytest.raises(BlockingIOError):
            carla.accept()
        with socket.create_connection(("127.0.0.1", port)) as client:
            expect(hpc_metrics.is_port_open("127.0.0.1", client.getsockname()[1]), False, "port of a client")
    expect([hpc_metrics.is_port_open("127.0.0.1", p) for p in (port, None, "")], [False] * 3, "closed port, none")


# A kernel that does not say, or a server on another machine.
def test_where_only_a_connection_can_tell_it_is_not_closed_at_once(monkeypatch):
    import hpc_metrics

    def closed_after(server):
        begin = time.monotonic()
        with server.accept()[0] as connection:
            connection.recv(1)
        return time.monotonic() - begin

    monkeypatch.setattr(hpc_metrics, "_listening_ports", lambda: None)
    with socket.socket() as carla, ThreadPoolExecutor() as pool:
        carla.bind(("127.0.0.1", 0))
        carla.listen(5)
        port = carla.getsockname()[1]
        duration = pool.submit(closed_after, carla)
        expect(hpc_metrics.is_port_open("127.0.0.1", port), True, "open port")
        assert duration.result(10) >= 0.05
    expect(hpc_metrics.is_port_open("127.0.0.1", port), False, "closed port")


# The help text and a look at the servers' health made the folders `collection_state/` and
# `logs/`, and failed in a checkout that is read-only.
@pytest.mark.parametrize("command", ["--help", "health"])
def test_a_look_at_the_servers_creates_nothing(tmp_path, command):
    env = {name: value for name, value in os.environ.items() if name not in ("PROJECT_ROOT", "STATE_DIR", "LOG_DIR")}
    done = subprocess.run([sys.executable, str(ROOT / "carla_server_manager.py"), command], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=30)
    expect((done.returncode, done.stderr, os.listdir(tmp_path)), (0, "", []), "exit status, errors and new files")


# ------------------------------------------------------------ GPU metrics


# On a shared node the devices are 4 to 7 and the workers 0 to 3. The samples of devices
# 4 to 7 got no job, those of other people's devices got ours, and the health table
# showed 0 % for a GPU at 90 %.
@pytest.mark.parametrize("inherited, workers", [
    ("4,5,6,7", {4: 0, 5: 1, 6: 2, 7: 3}), ("", {0: 0, 1: 1, 2: 2, 3: 3}),
    ("GPU-aaaa6,GPU-aaaa4,GPU-aaaa5,GPU-aaaa7", {6: 0, 4: 1, 5: 2, 7: 3})])
def test_gpu_samples_belong_to_the_worker_that_uses_the_device(tmp_path, monkeypatch, inherited, workers):
    from hpc_metrics import MetricsWriter

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", inherited)
    monkeypatch.setenv("GPUS_PER_NODE", "4")
    writer = MetricsWriter(tmp_path)
    writer.health_dir.mkdir()
    for gpu in range(4):
        (writer.health_dir / f"node-A_gpu{gpu}.json").write_text(
            json.dumps({"node": "node-A", "gpu_id": gpu, "current_job": 100 + gpu}))
    writer.write_gpu_samples([{"index": i, "uuid": f"GPU-aaaa{i}-0000", "util_sm": 10 * i} for i in range(8)])
    rows = [json.loads(line) for line in (writer.metrics_dir / "gpu.jsonl").read_text().splitlines()]
    expect({row["index"]: row["job_id"] for row in rows},
           {i: 100 + workers[i] if i in workers else None for i in range(8)}, "job of each device")
    last = {gpu: json.loads((writer.metrics_dir / "last" / f"gpu{gpu}.json").read_text())["util_sm"] for gpu in range(4)}
    expect(last, {worker: 10 * device for device, worker in workers.items()}, "load shown for each worker")
