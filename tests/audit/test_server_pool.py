"""CARLA server pool and evaluator launch: per-GPU HOME, device selection, the
driver-library bind, forced restarts and stopping servers with clients attached."""

import os
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from audit_support import expect, spawn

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
        patch("manage_continuous.socket.create_connection", return_value=MagicMock()),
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
    import json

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
    started = server.start_pool([0, 1], 2000, 100, 5000)
    expect([started[gpu].get("in_use_by") for gpu in "01"], [[41], None], "evaluators reported per GPU")
    assert "gpu0: evaluator pid(s) [41] of an earlier run" in capsys.readouterr().out


@pytest.fixture
def pool(server, monkeypatch):
    stopped = []
    server._write_state({"servers": {
        "0": {"gpu": 0, "rpc_port": 2000, "tm_port": 7000, "pid": 1},
        "1": {"gpu": 1, "rpc_port": 2100, "tm_port": 7100, "pid": 2},
    }})
    monkeypatch.setattr(server, "_kill_gpu_server", lambda gpu, rpc: stopped.append(gpu))
    return stopped


# A local run is in no scheduler job that reaps it: its servers have to be
# stopped when it ends, but not under an evaluation that is still running.
def test_idle_only_stop_leaves_the_server_that_is_in_use(server, pool):
    client = evaluator(2100)
    try:
        server.stop_pool(idle_only=True)
        expect(pool, [0], "servers stopped while gpu 1 has a client")
        expect(client.poll(), None, "the client's exit status")
    finally:
        reap([client])
    server.stop_pool(idle_only=True)
    expect(pool, [0, 0, 1], "servers stopped once the client is gone")


def test_forced_stop_ends_the_clients_first(server, pool):
    client, bystander = evaluator(2100), evaluator(2300)
    try:
        server.stop_pool(kill_clients=True)
        expect(client.wait(timeout=10), -9, "exit status of the client on a pool port")
        expect(sorted(pool), [0, 1], "servers stopped")
        expect(bystander.poll(), None, "an evaluator on a port outside this pool")
    finally:
        reap([client, bystander])


def test_plain_stop_is_what_it_was(server, pool):
    client = evaluator(2100)
    try:
        server.stop_pool()
        expect(sorted(pool), [0, 1], "servers stopped")
        expect(client.poll(), None, "the client's exit status")
    finally:
        reap([client])
