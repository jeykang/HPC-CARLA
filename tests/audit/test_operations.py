"""Operational contracts at process, port, launcher and file boundaries."""

import contextlib
import importlib.util
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from audit_support import ROOT, expect


@pytest.mark.parametrize(
    "request_nodes",
    ["2", "1-2"],
    ids=["fixed", "range"],
)
def test_node_range(tmp_path, monkeypatch, request_nodes):
    from continuous_cli import ContinuousCLI, SLURMConfig

    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))
    cli = ContinuousCLI(tmp_path)
    # Replace the coordinator payload with a harmless node-count probe.
    cli.coordinator_script.write_text('echo "${SLURM_NODEID:-0}" >> "$PROJECT_ROOT/started"\n')
    cfg = SLURMConfig()
    cfg.nodes, cfg.gpus_per_node = request_nodes, 1
    script = cli.generate_slurm_script(cfg)
    # Execute the generated payload once per *requested* node in the grant.
    # It takes the number of tasks from the environment unless it is told one, and needs no
    # more nodes than tasks. The job was submitted from inside another one, which had one task.
    launcher = tmp_path / "srun"
    launcher.write_text(
        "#!/bin/bash\nset -eu\nnodes=$SLURM_NNODES tasks=$SLURM_NTASKS\n"
        "while [[ $1 == --* ]]; do\n"
        '  case "$1" in --nodes=*) nodes=${1#*=} ;; --ntasks=*) tasks=${1#*=} ;; --ntasks-per-node=1) ;; *) exit 91 ;; esac\n'
        "  shift\ndone\n"
        'for ((n=0; n<nodes && n<tasks; n++)); do SLURM_NODEID=$n "$@"; done\n'
    )
    launcher.chmod(0o755)
    env = dict(
        os.environ,
        SLURM_NNODES="2",
        SLURM_NTASKS="1",
        SLURM_JOB_ID="101",
        SLURM_GPUS_PER_NODE="1",
        PATH=str(tmp_path) + ":" + os.environ["PATH"],
    )
    result = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, check=True)
    assert "SLURM allocated: 2 nodes" in result.stdout
    expect(
        sorted((tmp_path / "started").read_text().splitlines()),
        ["0", "1"],
        "coordinator node identities on a two-node grant",
    )


# Audit #11: per-physical-GPU HOME on shared storage.
def test_private_server_home(tmp_path):
    binds = []
    for node in ("node-a", "node-b"):
        with patch.dict(os.environ, {"SLURMD_NODENAME": node}):
            spec = importlib.util.spec_from_file_location(
                "server_for_test", ROOT / "carla_server_manager.py"
            )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            with patch.object(mod, "_find_gpucomp", return_value=None):
                args = mod._build_run_args(0, 2000, 7000)
            binds.extend(x for x in args if x.endswith(":/carla_home"))
    assert len(binds) == 2
    expect(len(set(binds)), 2, "distinct HOME mounts for equal local ordinals")


# Audit #13: stop is scoped to the selected campaign.
def test_stop_scope(tmp_path):
    from continuous_cli import ContinuousCLI

    cli = ContinuousCLI(tmp_path)
    (cli.state_dir / "current_slurm_job.txt").write_text("101")
    cancels = []

    def boundary(args, **opts):
        if args[0] == "squeue":
            # The same SLURM user launched a separate campaign with the default name.
            return SimpleNamespace(stdout="202\n", returncode=0)
        assert args[0] == "scancel"
        cancels.append(args[1])
        return SimpleNamespace(returncode=0)

    with patch("continuous_cli.subprocess.run", side_effect=boundary):
        assert cli.stop()
    expect(set(cancels), {"101"}, "cancelled allocation IDs")


# Audit #13: local stop ends new work.
@pytest.mark.parametrize("force", [False, True], ids=["graceful", "force"])
def test_local_stop(tmp_path, monkeypatch, force):
    from continuous_cli import ContinuousCLI

    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))
    cli = ContinuousCLI(tmp_path)
    # Real coordinator and worker control loops. CARLA, scheduler, metrics and
    # run/evaluator are inert fixtures. No request can leave this directory.
    for name in ("continuous_collection_persistent.sh", "persistent_carla_worker.sh"):
        shutil.copyfile(ROOT / name, tmp_path / name)
    (tmp_path / "launch_metrics_daemon.sh").write_text("exit 0\n")
    (tmp_path / "carla_server_manager.py").write_text("pass\n")
    (cli.state_dir / "job_queue.json").write_text('{"jobs":[{"status":"pending"}]}')
    (tmp_path / "manage_continuous.py").write_text(
        "import os, sys, time\nfrom pathlib import Path\n"
        "root = Path(os.environ['PROJECT_ROOT'])\n"
        "if sys.argv[1] == 'run':\n"
        "    with (root / 'claims').open('a') as handle: handle.write('claim\\n')\n"
        "    while not (root / 'release').exists(): time.sleep(.01)\n"
        "    time.sleep(.05)\n"
    )
    env = dict(os.environ, WATCHDOG_ENABLED="0", GPUS_PER_NODE="1", SLURM_NODEID="0")
    claims = tmp_path / "claims"
    with open(os.devnull, "w") as null:
        coordinator = subprocess.Popen(
            ["bash", str(cli.coordinator_script)],
            env=env,
            cwd=tmp_path,
            stdout=null,
            stderr=null,
            start_new_session=True,
        )
    try:
        (cli.state_dir / "coordinator.pid").write_text(str(coordinator.pid))
        deadline = time.monotonic() + 4
        while not claims.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert claims.exists(), "fixture never reached worker loop"
        # Only the fixture PID can be signalled; all scheduler calls are intercepted.
        with patch("continuous_cli.subprocess.run", side_effect=FileNotFoundError):
            assert cli.stop(force=force)
        coordinator.wait(timeout=2)
        assert claims.read_text().splitlines() == ["claim"], "first request was held at the gate"
        (tmp_path / "release").touch()
        deadline = time.monotonic() + 2
        while len(claims.read_text().splitlines()) == 1 and time.monotonic() < deadline:
            time.sleep(0.01)
        expect(
            claims.read_text().splitlines(),
            ["claim"],
            "new requests after the stopped coordinator's in-flight request finished",
        )
    finally:
        try:
            os.killpg(coordinator.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        coordinator.wait()


# Audit #14: published comparison roster and condition count.
def test_portable_default_queue(tmp_path, monkeypatch):
    """Run unmodified launch script; collect its args at the CLI boundary, without sbatch."""
    import subprocess

    from manage_continuous import ContinuousManager

    capture = tmp_path / "args.json"
    python = tmp_path / "python3"
    python.write_text(
        "#!"
        + sys.executable
        + "\nimport json,sys\nfrom pathlib import Path\n"
        + "Path("
        + repr(str(capture))
        + ").write_text(json.dumps(sys.argv[1:]))\n"
    )
    python.chmod(0o755)
    env = {**os.environ, "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"]}
    env.pop("ROUTES_KIND", None)
    subprocess.run(
        ["bash", str(ROOT / "examples/run_cluster.sh"), "run"], cwd=ROOT, check=True, env=env
    )
    args = json.loads(capture.read_text())
    agents = args[
        args.index("--agents") + 1 : min(
            args.index(key) for key in ("--routes", "--slurm-nodes") if key in args
        )
    ]
    routes = (
        args[args.index("--routes") + 1 : args.index("--slurm-nodes")] if "--routes" in args else None
    )
    monkeypatch.setenv("PROJECT_ROOT", str(ROOT))
    jobs = ContinuousManager(tmp_path / "state")._get_valid_combinations(agents, None, routes)
    expect(
        (set(agents), len({j["route"] for j in jobs}), len({j["weather"] for j in jobs}), len(jobs)),
        ({"tcp", "interfuser", "cilrs", "neat", "roach"}, 27, 21, 2835),
        "portable comparison population",
    )


# Audit #14: one-hour evaluator wall clock.
def test_default_evaluator_cap(tmp_path, monkeypatch):
    from unittest.mock import MagicMock

    from manage_continuous import ContinuousManager

    monkeypatch.delenv("JOB_TIMEOUT_SEC", raising=False)

    manager = ContinuousManager(tmp_path / "state")
    with contextlib.redirect_stdout(io.StringIO()):
        manager.reset_queue(["tcp"], [0], ["routes_town02_illum.xml"])
    child = MagicMock()
    child.wait.return_value = 1
    with (
        patch("manage_continuous.is_port_open", return_value=True),
        patch("manage_continuous._SERVER_CHECK_SEC", float("inf")),
        patch.object(manager, "_git_provenance", return_value=("fixture", False)),
        patch("subprocess.Popen", return_value=child),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        assert manager.run_next_job() == 5
    actual = child.wait.call_args.kwargs["timeout"]
    expect(round(actual), 3600, "published one-hour wall-clock cap")


# Audit #9: preserve a park decision on the no-listener branch.
def test_no_boot_after_unkillable_server_loses_rpc(tmp_path, server, monkeypatch):
    import itertools

    monkeypatch.setenv("STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("CARLA_BOOT_ATTEMPTS", "1")
    ticks = itertools.count(0, 10)
    monkeypatch.setattr(server.time, "time", lambda: next(ticks))
    monkeypatch.setattr(server.time, "sleep", lambda *_: None)
    monkeypatch.setattr(server, "is_port_open", lambda *_: False)
    monkeypatch.setattr(server, "_pids_on_port", lambda *_: [999999])
    monkeypatch.setattr(server.os, "getpgid", lambda pid: pid)
    server._write_state({"servers": {"0": {"gpu": 0, "rpc_port": 2000, "tm_port": 7000, "pid": 999999}}})
    sigs = []
    monkeypatch.setattr(server.os, "killpg", lambda _pid, sig: sigs.append(sig))
    monkeypatch.setattr(server, "_find_gpucomp", lambda: None)
    monkeypatch.setattr(server, "_wait_healthy", lambda *args: True)
    start_markers = []

    def boot(*_a, **_k):
        start_markers.append(server._park_path(0).exists())
        return SimpleNamespace(pid=333333)

    monkeypatch.setattr(server.subprocess, "Popen", boot)
    rc = server.ensure(0, 2000, 100, 5000)
    assert server.signal.SIGKILL in sigs
    print(
        "Launched while parked:",
        start_markers,
        "return:",
        rc,
        "park now:",
        server._park_path(0).exists(),
    )
    expect(start_markers, [], "launches while old process survives and park is raised")


# Audit #9: a busy previous Traffic Manager port blocks reuse.
def test_old_tm_port_must_be_free(tmp_path, server):
    root = tmp_path
    srv = server
    # After a crash, RPC was released and TM remains bound to the old service.
    # Simulate a live replacement that exposes RPC before it needs TM.
    state = {"new_rpc": False}
    queries = []

    def port_open(host, port):
        queries.append(port)
        return port == 7000 or (port == 2000 and state["new_rpc"])

    def spawn(*args, **kwargs):
        state["new_rpc"] = True
        return SimpleNamespace(pid=222)

    with (
        patch.object(srv, "is_port_open", side_effect=port_open),
        patch.object(srv, "_pids_on_port", return_value=[]),
        patch.object(srv, "_proc_alive", return_value=True),
        patch.object(srv.time, "time", side_effect=iter(range(1000))),
        patch.object(srv.time, "sleep"),
        patch.object(srv, "_gpu_home", return_value=root / "home"),
        patch.object(srv, "_build_run_args", return_value=["fixture"]),
        patch.object(srv, "_container_env_for_gpu", return_value={}),
        patch.object(srv.subprocess, "Popen", side_effect=spawn),
    ):
        rc = srv.ensure(0, 2000, 100, 5000)
    expect(
        rc != 0 or not state["new_rpc"], True, f"readiness while TM remains bound (probed {queries})"
    )


# Audit #9: startup isolates an unkillable incumbent before work is assigned.
def test_wedged_incumbent_is_isolated_on_startup(server, monkeypatch):
    import itertools

    ticks = itertools.count(0, 10)
    monkeypatch.setattr(server, "is_port_open", lambda *args: True)
    monkeypatch.setattr(server, "_pids_on_port", lambda rpc: [111])
    server._write_state({"servers": {"0": {"gpu": 0, "rpc_port": 2000, "tm_port": 7000, "pid": 111}}})
    monkeypatch.setattr(server, "_proc_state", lambda pid: "D")
    monkeypatch.setattr(server.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(server.time, "time", lambda: next(ticks))
    monkeypatch.setattr(server.os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(server.os, "killpg", lambda group, sig: None)
    monkeypatch.setattr(server.os, "kill", lambda pid, sig: None)
    monkeypatch.setattr(
        server.subprocess, "Popen", Mock(side_effect=RuntimeError("unexpected real launch"))
    )
    assert server._wedged_pid_on_port(2000) == 111
    server.start_pool([0], 2000, 100, 5000)
    assert "unkillable CARLA" in server._park_path(0).read_text(), "worker-visible isolation of the D-state owner"


# Audit #10: simultaneous starts must retain both registry entries and stop targets.
def test_concurrent_starts_retain_every_server(server):
    import multiprocessing
    from threading import BrokenBarrierError

    ctx = multiprocessing.get_context("fork")
    start = ctx.Barrier(2)
    after_read = ctx.Barrier(2)
    original_read = server._read_state

    def delayed_read():
        snapshot = original_read()
        try:
            # A corrected implementation can serialize this read. Bound the
            # delay so it can complete without requiring a second lock holder.
            after_read.wait(timeout=1)
        except BrokenBarrierError:
            pass
        return snapshot

    def launch(gpu):
        with (
            patch.object(server, "_read_state", side_effect=delayed_read),
            patch.object(server, "_kill_gpu_server"),
            patch.object(server, "_find_gpucomp", return_value=None),
            patch.object(server.subprocess, "Popen", return_value=SimpleNamespace(pid=100 + gpu)),
        ):
            start.wait(timeout=6)
            assert server.start_one(gpu, 2000 + 100 * gpu, 7000 + 100 * gpu) == 100 + gpu

    children = [ctx.Process(target=launch, args=(gpu,)) for gpu in [0, 1]]
    for child in children:
        child.start()
    try:
        for child in children:
            child.join(10)
            assert child.exitcode == 0, "fixture process failed to launch its server"
    finally:
        for child in children:
            if child.is_alive():
                child.kill()
            child.join()
    registered = set(server._read_state()["servers"])
    with patch.object(server, "_kill_gpu_server") as stop, patch.object(server, "_servers_on_port", return_value=([1], {})):
        server.stop_pool()
    expect(
        (registered, {call.args[0] for call in stop.call_args_list}),
        ({"0", "1"}, {0, 1}),
        "registered GPUs and targeted pool shutdowns",
    )
