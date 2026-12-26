#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CARLA Server Manager (persistent pool)

Commands:
  start   -- launch a per-GPU server pool
  stop    -- stop anything we launched (best-effort)
  health  -- quick status of known servers (by port reachability)
  ensure  -- idempotently ensure a server exists for ONE gpu (used by workers);
             with --force, replace the server even if it still listens
"""

import fcntl
from hpc_metrics import (CAMPAIGN_ENV, append_event, campaign_of, evaluations_on_port, evaluators_of_campaign,
                         end_orphaned_workers, find_gpucomp, is_port_open, iso_now, kill_evaluators, local_gpus,
                         servers_of_campaign, setting, setting_of, visible_gpu_device)
import os, sys, json, time, signal, subprocess, argparse
from pathlib import Path
from typing import List, Dict, Tuple, Optional

PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", os.getcwd()))
STATE_DIR    = Path(os.environ.get("STATE_DIR", PROJECT_ROOT / "collection_state"))
LOG_DIR      = Path(os.environ.get("LOG_DIR", PROJECT_ROOT / "logs"))
THIS_CAMPAIGN = str(STATE_DIR.resolve())

DEFAULT_BASE      = setting("BASE_RPC_PORT", 2000)
DEFAULT_SPACING   = setting("PORT_SPACING", 100)
DEFAULT_TM_OFFSET = setting("TM_OFFSET", 5000)

# Use container’s default CARLA_ROOT (/home/carla per your .def) via %environment/%runscript.
SIF_PATH   = str(os.environ.get("CARLA_SIF", PROJECT_ROOT / "carla_official.sif"))
NODE_NAME  = os.environ.get("SLURMD_NODENAME") or os.uname().nodename

STATE_FILE = STATE_DIR / f"carla_servers_{NODE_NAME}.json"

def _read_state() -> Dict:
    try:
        with open(STATE_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return {"node": NODE_NAME, "servers": {}}

def _write_state(state: Dict) -> None:
    # Per-process temp name: every worker on the node runs `ensure` against this
    # one file, and a shared temp name lets one writer rename another's file away
    # (os.replace then raises, which start_one reports as a failed launch).
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = STATE_FILE.with_suffix(f".{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, STATE_FILE)

def wait_for_port(host: str, port: int, deadline: float) -> bool:
    while time.time() < deadline:
        if is_port_open(host, port):
            return True
        time.sleep(0.2)
    return False

def _proc_alive(pid: int) -> bool:
    """Whether the process still runs. A server that has died stays a zombie of the
    process that launched it, and signal 0 reaches a zombie too."""
    return _proc_state(pid) not in ("", "Z")

def _pids_on_port(rpc: int) -> List[int]:
    """PIDs of container/CARLA processes launched for this RPC port, matched on
    the exact -carla-rpc-port=<rpc> argv token (verified via /proc) so a sibling
    GPU's server on another port is never touched."""
    token = f"-carla-rpc-port={rpc}".encode()
    try:
        out = subprocess.check_output(["pgrep", "-f", f"carla-rpc-port={rpc}"],
                                      text=True, stderr=subprocess.DEVNULL)
        cand = [int(x) for x in out.split()]
    except Exception:
        cand = []
    pids, me = [], os.getpid()
    for pid in cand:
        if pid == me:
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                if token in f.read().split(b"\0"):
                    pids.append(pid)
        except Exception:
            pass
    return pids

def _servers_on_port(gpu_id: int, rpc: int, adopted: bool = True) -> Tuple[List[int], Dict[int, Optional[str]]]:
    """The processes with this RPC port: the pids of this campaign's own server, and the
    others with the campaign that they belong to (None: nobody knows).

    A server is one process group. It is ours if one of its processes says so, or if it
    does not say and is the group that we started last for this GPU. The port alone
    proves nothing: the server on record may have ended long ago. With
    CARLA_ADOPT_SERVERS=1 a server that was started by hand counts as ours, too, but
    not where `adopted` is False.
    """
    groups: Dict[int, List[int]] = {}
    for pid in _pids_on_port(rpc):
        try:
            groups.setdefault(os.getpgid(pid), []).append(pid)
        except OSError:
            pass                    # it has just ended
    record = (_read_state().get("servers") or {}).get(str(gpu_id)) or {}
    adopt = adopted and os.environ.get("CARLA_ADOPT_SERVERS") == "1"
    ours, others = [], {}
    for group, pids in groups.items():
        campaign = next(filter(None, map(campaign_of, pids)), None)
        if (campaign == THIS_CAMPAIGN if campaign
                else adopt or (record.get("pid"), record.get("rpc_port")) == (group, rpc)):
            ours += pids
        else:
            others.update(dict.fromkeys(pids, campaign))
    return ours, others

def _stranger_on_port(gpu_id: int, rpc: int) -> Optional[str]:
    """Why this campaign must leave the RPC port alone, None if it may use it: nothing is
    there, or our own server.

    Two evaluations on one server drive in the same simulation and tick it both, which
    spoils the results of both. Two campaigns on one machine take the same ports unless
    they are told otherwise.
    """
    patience = time.time() + 5
    while True:
        ours, others = _servers_on_port(gpu_id, rpc)
        if others:
            campaign = min(filter(None, others.values()), default=None)
            if campaign:
                return f"rpc port {rpc} belongs to the campaign in {campaign}"
        elif ours or not is_port_open("127.0.0.1", rpc) or os.environ.get("CARLA_ADOPT_SERVERS") == "1":
            return None
        elif time.time() < patience:
            # A server that is just ending has lost its command line, but still has its socket.
            time.sleep(0.3)
            continue
        return f"rpc port {rpc} is used by a program that this campaign did not start"

def _leave_to_stranger(gpu_id: int, why: str) -> int:
    _park_gpu(gpu_id, f"{why}; set BASE_RPC_PORT to a free range")
    print(f"[server_manager] gpu{gpu_id}: {why}, so this GPU is not used. Set BASE_RPC_PORT to a free range "
          f"before `start` (every GPU takes one port per {DEFAULT_SPACING}, and the same plus "
          f"{DEFAULT_TM_OFFSET}).", file=sys.stderr, flush=True)
    return 3

def _proc_state(pid: int) -> str:
    """Process state char from /proc/<pid>/stat: 'D' = uninterruptible sleep (stuck
    in a GPU-driver / IO syscall — SIGKILL cannot touch it), 'Z' = zombie, else
    running/sleeping. '' if the process is gone. Skips comm (may contain spaces)."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            data = f.read()
        return data[data.rfind(")") + 1:].split()[0]
    except Exception:
        return ""

def _wedged_pid_on_port(rpc: int) -> Optional[int]:
    """A server pid PERSISTENTLY in uninterruptible (D) / zombie (Z) state — a
    genuinely wedged GPU, not a healthy server momentarily inside a driver call.
    Fast path: if nothing looks stuck at first glance, return immediately; only a
    suspect gets the ~1.5s persistence confirmation (healthy servers leave D within
    milliseconds, a wedged one never does)."""
    suspects = [pid for pid in _pids_on_port(rpc) if _proc_state(pid) in ("D", "Z")]
    if not suspects:
        return None
    for _ in range(4):
        time.sleep(0.4)
        suspects = [pid for pid in suspects if _proc_state(pid) in ("D", "Z")]
        if not suspects:
            return None
    return suspects[0]

def _kill_gpu_server(gpu_id: Optional[int], rpc: int, grace: float = 6.0, adopted: bool = True) -> bool:
    """Kill our server on this GPU's RPC port and wait for the port to free. True if
    nobody has the port then. A segfaulted CARLA can leave a child holding GPU memory or
    the socket; relaunching over it makes the new server's GL init crash (the
    unrecoverable crash-loop). Matches only this port, so sibling GPUs are untouched,
    and only our own processes there (`adopted`: see _servers_on_port). Without a GPU
    (an earlier run had the port, see stop_pool) none is parked."""
    def our_pids():
        return _servers_on_port(gpu_id, rpc, adopted)[0]

    for sig in (signal.SIGTERM, signal.SIGKILL):
        pids = our_pids()
        if not pids:
            break
        for pid in pids:
            try:
                os.killpg(os.getpgid(pid), sig)   # server has its own group
            except Exception:
                try: os.kill(pid, sig)
                except Exception: pass
        deadline = time.time() + grace
        while time.time() < deadline and our_pids():
            time.sleep(0.3)
    t = time.time() + 5
    while time.time() < t and is_port_open("127.0.0.1", rpc):
        time.sleep(0.3)
    # Park-on-unkillable: a process still alive after SIGKILL is wedged in
    # uninterruptible (D) state on the GPU driver — it will never die, and left
    # running it drags the whole node to a "Kill task failed" drain at teardown.
    # Park the GPU so the worker stops assigning jobs; a later clean boot clears it.
    survivors, others = _servers_on_port(gpu_id, rpc, adopted)
    if survivors and gpu_id is not None:
        _park_gpu(gpu_id, f"unkillable CARLA on rpc {rpc}: pids {survivors} survived SIGKILL")
        print(f"[server_manager] gpu{gpu_id}: PARKED — pids {survivors} on rpc {rpc} survived "
              f"SIGKILL (wedged GPU driver); not assigning further jobs", file=sys.stderr, flush=True)

    return not survivors and not others and not is_port_open("127.0.0.1", rpc)

def _wait_healthy(rpc: int, pid: Optional[int], timeout: int) -> bool:
    """Healthy = the RPC port opens AND the process is still alive a few seconds
    later. Catches the 'segfault right after binding the port' case that plain
    wait_for_port() would wrongly report as up."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pid is not None and not _proc_alive(pid):
            return False
        if is_port_open("127.0.0.1", rpc):
            break
        time.sleep(0.5)
    else:
        return False
    stable_until = time.time() + 3
    while time.time() < stable_until:
        if pid is not None and not _proc_alive(pid):
            return False
        time.sleep(0.5)
    return is_port_open("127.0.0.1", rpc)

# --- GPU parking: after repeated boot failures, stop assigning jobs to a GPU ---
PARK_DIR = STATE_DIR / "parked"
def _park_path(gpu_id: int) -> Path:
    return PARK_DIR / f"{NODE_NAME}_gpu{gpu_id}.parked"
def _park_gpu(gpu_id: int, reason: str) -> None:
    PARK_DIR.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    # Since when, over all the recoveries that failed: the coordinator ends a run
    # whose GPUs have all been parked for long enough.
    try:
        since = float(json.loads(_park_path(gpu_id).read_text())["since"])
    except (OSError, ValueError, KeyError, TypeError):
        since = time.time()
    _park_path(gpu_id).write_text(json.dumps({"reason": reason, "at": ts, "since": since}))
def _clear_park(gpu_id: int) -> None:
    try: _park_path(gpu_id).unlink()
    except Exception: pass

def discover_gpus() -> List[int]:
    return list(range(local_gpus()[0]))

def _derive_ports(gpu_id: int, base: int, spacing: int, tm_off: int) -> Tuple[int,int]:
    rpc = base + gpu_id*spacing
    tm  = rpc + tm_off
    return rpc, tm

def _gpu_home(gpu_id: int) -> Path:
    """Isolated, writable HOME for one GPU's CARLA/UE4 instance.

    Singularity bind-mounts the host $HOME into every container by default, so
    all per-GPU servers would otherwise share ~/.config/Epic, ~/.cache (the GL
    shader cache) and lock files -- concurrent writes there cause correlated
    boot lockups on a multi-GPU node. Give each GPU its own directory instead."""
    return STATE_DIR / "ue4_home" / NODE_NAME / f"gpu{gpu_id}"

HOME_DEST = "/carla_home"
_HOME_FLAG: Dict[str, bool] = {}   # outcome of the --home check, once per process
_HOME_LAUNCH: Dict[int, str] = {}  # how each GPU's latest launch mounted its home: "flag" or "bind"
_HOME_FALLBACK = set()             # GPUs put back on the plain bind after a failed --home boot


def _home_mode() -> str:
    return os.environ.get("CARLA_HOME_MODE", "auto").strip().lower()


def _home_flag_usable(gpu_id: int) -> bool:
    """True when `--home <dir>:/carla_home` really gives the container that HOME.

    Binding the per-GPU directory at /carla_home is not enough: the runtime
    refuses SINGULARITYENV_HOME ("Overriding HOME environment variable with
    SINGULARITYENV_HOME is not permitted" in every server log), so HOME stayed
    the shared host home and all servers kept sharing ~/.config/Epic. `--home`
    is the supported way to set it. Whether a site permits a custom home is
    runtime configuration, so check with a throwaway container before relying
    on it: HOME must read /carla_home inside, and a file written there must
    appear in the per-GPU directory outside. When the check fails the launch
    keeps the old bind, which is no worse than before.

    CARLA_HOME_MODE=flag or =bind skips the check and forces one or the other.
    """
    mode = _home_mode()
    if mode in ("flag", "bind"):
        return mode == "flag"
    if gpu_id in _HOME_FALLBACK:      # a boot with --home failed (see ensure)
        return False
    if "ok" not in _HOME_FLAG:
        home = _gpu_home(gpu_id)
        marker = f".home_check_{os.getpid()}"
        ok, why = False, ""
        try:
            home.mkdir(parents=True, exist_ok=True)
            probe = subprocess.run(
                ["singularity", "exec", "--home", f"{home}:{HOME_DEST}", SIF_PATH, "sh", "-c",
                 f'test "$HOME" = {HOME_DEST} && : > "$HOME/{marker}"'],
                stdin=subprocess.DEVNULL, capture_output=True, text=True,
                timeout=setting("CARLA_HOME_CHECK_TIMEOUT_SEC", 120))
            ok = probe.returncode == 0 and (home / marker).exists()
            if not ok:
                last = (probe.stderr or "").strip().splitlines()[-1:]
                why = last[0] if last else f"exit code {probe.returncode}"
        except Exception as exc:   # runtime missing, timeout, unwritable directory, ...
            why = f"{type(exc).__name__}: {exc}"
        finally:
            try:
                (home / marker).unlink()
            except OSError:
                pass
        _HOME_FLAG["ok"] = ok
        if ok:
            print(f"[server_manager] per-GPU HOME: --home {HOME_DEST} verified", flush=True)
        else:
            print(f"[server_manager] per-GPU HOME: --home check failed ({why}); servers keep the "
                  f"shared host HOME (bind only). Set CARLA_HOME_MODE=flag to force --home.",
                  file=sys.stderr, flush=True)
    return _HOME_FLAG["ok"]


def _fall_back_to_shared_home(gpu_id: int) -> bool:
    """After a failed boot: put this GPU back on the launch that ran before.

    The throwaway-container check shows that the runtime honours --home, not
    that CARLA boots with it: nothing here has started a server that way on a
    cluster. A boot that fails with --home is therefore repeated with the plain
    bind (HOME shared, as it always was), so the option can cost one boot
    attempt but cannot be what parks a GPU. Applies to this process only; the
    next launch tries --home again. Not done when CARLA_HOME_MODE=flag forces
    the option. Returns True when the GPU was switched.
    """
    if _HOME_LAUNCH.get(gpu_id) != "flag" or _home_mode() == "flag":
        return False
    _HOME_FALLBACK.add(gpu_id)
    print(f"[server_manager] gpu{gpu_id}: the boot with --home failed; repeating it with the "
          f"shared-HOME launch (bind only). Set CARLA_HOME_MODE=bind to skip --home altogether.",
          file=sys.stderr, flush=True)
    return True


def _container_env_for_gpu(gpu_id: int) -> Dict[str, str]:
    """
    Pass GPU selection and headless SDL into the container.
    NOTE: We do NOT set CARLA_ROOT here — container's %environment handles it.
    """
    env = os.environ.copy()
    # The worker's ordinal is not always the device index (see visible_gpu_device).
    device = visible_gpu_device(gpu_id)
    env.update({
        CAMPAIGN_ENV: THIS_CAMPAIGN,
        "SINGULARITYENV_CUDA_VISIBLE_DEVICES": device,
        "SINGULARITYENV_NVIDIA_VISIBLE_DEVICES": device,
        "SINGULARITYENV_SDL_VIDEODRIVER": "offscreen",
        "SINGULARITYENV_SDL_AUDIODRIVER": "dummy",
        "SINGULARITYENV_DISABLE_PYTHON": "1",   # CARLA binary only
        # GLVND EGL vendor registration: the ubuntu:20.04 SIF base doesn't
        # include the NVIDIA EGL vendor file (that came from the CUDA Docker
        # base in the old carlasim image). Without it libEGL.so.1 (GLVND)
        # finds no EGL implementation → UE4 OpenGL RHI crashes at context
        # creation. Point directly at the file in /workspace (always bound).
        "SINGULARITYENV___EGL_VENDOR_LIBRARY_FILENAMES": "/workspace/nvidia_egl_vendor.json",
        # Vulkan ICD: same problem — nvidia_icd.json was baked into the old
        # carlasim image but absent from the new ubuntu base.
        "SINGULARITYENV_VK_ICD_FILENAMES": "/workspace/nvidia_icd.json",
        # Mirror for Apptainer
        "APPTAINERENV___EGL_VENDOR_LIBRARY_FILENAMES": "/workspace/nvidia_egl_vendor.json",
        "APPTAINERENV_VK_ICD_FILENAMES": "/workspace/nvidia_icd.json",
        # Isolated per-GPU tmp/shader-cache (mounted at /carla_home in
        # _build_run_args) so 8 UE4 instances don't collide on shared
        # ~/.cache and lock files -> correlated boot lockups.
        "SINGULARITYENV_TMPDIR": f"{HOME_DEST}/tmp",
        "SINGULARITYENV_XDG_CACHE_HOME": f"{HOME_DEST}/.cache",
        "APPTAINERENV_TMPDIR": f"{HOME_DEST}/tmp",
        "APPTAINERENV_XDG_CACHE_HOME": f"{HOME_DEST}/.cache",
    })
    if not _home_flag_usable(gpu_id):
        # Legacy launch, unchanged: the runtime ignores these two (HOME cannot be
        # overridden through the environment), they are kept only so that this
        # path stays exactly what ran before.
        env["SINGULARITYENV_HOME"] = HOME_DEST
        env["APPTAINERENV_HOME"] = HOME_DEST
    # Prevent core dumps inside container
    env["SINGULARITYENV_ULIMIT_CORE"] = "0"
    return env

def _find_gpucomp() -> Optional[str]:
    """libnvidia-gpucomp.so.<driver> on this node, or None (see hpc_metrics.find_gpucomp)."""
    return find_gpucomp()


def _build_run_args(gpu_id: int, rpc: int, tm: int) -> List[str]:
    """
    Use 'singularity run' so the container's %runscript invokes ${CARLA_ROOT}/CarlaUE4.sh.
    All UE4/CARLA flags are passed as args to the runscript.
    """
    args = [
        "singularity", "run", "--nv",
        "-B", f"{str(PROJECT_ROOT)}:/workspace",  # project tree at /workspace for sidecars
    ]
    # Isolated per-GPU HOME (UE4 config, shader cache, locks). --home both mounts
    # the directory and makes it HOME; the plain bind only mounts it.
    if _home_flag_usable(gpu_id):
        args += ["--home", f"{_gpu_home(gpu_id)}:{HOME_DEST}"]
        _HOME_LAUNCH[gpu_id] = "flag"
    else:
        args += ["-B", f"{_gpu_home(gpu_id)}:{HOME_DEST}"]
        _HOME_LAUNCH[gpu_id] = "bind"
    # The NVIDIA driver requires libnvidia-gpucomp.so but the cluster's --nv
    # (legacy nvliblist.conf) doesn't auto-bind it. Without this, UE4's GL/Vulkan
    # RHI dlopens libGLX_nvidia which then can't resolve gpucomp, and CARLA
    # dies before binding the RPC port. The filename embeds the driver version
    # and the directory varies by node type (L40S 575 vs H100 580), so we detect
    # it at runtime via _find_gpucomp() instead of hardcoding - this keeps the
    # pipeline portable across heterogeneous GPU partitions.
    gpucomp = _find_gpucomp()
    if gpucomp:
        args += ["-B", f"{gpucomp}:{gpucomp}"]
    # Town06, Town07 and Town10HD are not in the base SIF image. A Maps directory
    # with all towns at PROJECT_ROOT/carla_maps/ is bind-mounted over the SIF's. That
    # is not enough for them: a file in Maps only names the meshes of its roads and
    # lights, which lie in Content/Carla/Static. Without them CARLA loads a town that
    # has no roads, or crashes while loading it (README, Additional towns).
    EXTRA_MAPS = PROJECT_ROOT / "carla_maps"
    if EXTRA_MAPS.is_dir():
        args += ["-B", f"{EXTRA_MAPS}:/home/carla/CarlaUE4/Content/Carla/Maps"]
    # Renderer and quality are env-configurable so we can A/B them without code
    # edits while chasing the uniform Signal-11 segfaults. Defaults preserve the
    # historical launch (-opengl, Epic). Set CARLA_RENDER_FLAG="-vulkan" or ""
    # (empty => UE4's Vulkan default) and CARLA_QUALITY=Low to experiment. Low
    # changes what the cameras see, so do not compare its scores with others: on a
    # route where CILRS sets off at once with Epic, it stood still with Low.
    render_flag = os.environ.get("CARLA_RENDER_FLAG", "-opengl")
    quality     = os.environ.get("CARLA_QUALITY", "Epic")
    carla_args = [
        SIF_PATH,
        render_flag,
        "-RenderOffScreen",
        f"-quality-level={quality}",
    ]
    # Force UE4 to stream its FULL log (LogRHI/LogInit + the crash callstack) to
    # stdout, which we capture in carla_<node>_gpu<id>.log. Without this, UE4
    # logs only to the container's ephemeral Saved/Logs/CarlaUE4.log, which is
    # lost when the process segfaults -- so our capture showed only the crash
    # handler with zero fault context, making the crashes undiagnosable. Gated by
    # an env flag so it can be silenced once the segfaults are understood.
    if os.environ.get("CARLA_UE4_STDOUT", "1") == "1":
        carla_args += ["-stdout", "-FullStdOutLogOutput"]
    carla_args += [
        f"-carla-rpc-port={rpc}",
        f"-trafficManagerPort={tm}",
        "-carla-server",
    ]
    # Drop an empty render_flag token (CARLA_RENDER_FLAG="" => Vulkan default).
    args += [a for a in carla_args if a]
    return args

def start_one(gpu_id: int, rpc: int, tm: int) -> Optional[int]:
    log_path = LOG_DIR / f"carla_{NODE_NAME}_gpu{gpu_id}.log"
    # Clean slate: kill any lingering/segfaulted server still bound to this RPC
    # port before relaunching, so the new process doesn't inherit a fouled GPU
    # context or a held socket (the unrecoverable crash-loop we diagnosed).
    if _kill_gpu_server(gpu_id, rpc) is False or is_port_open("127.0.0.1", tm):
        _park_gpu(gpu_id, f"previous server still owns rpc {rpc} or tm {tm}")
        return None
    # Isolated, writable per-GPU HOME (shader cache / config / tmp) must exist.
    home = _gpu_home(gpu_id)
    for sub in ("tmp", ".cache", ".config"):
        (home / sub).mkdir(parents=True, exist_ok=True)
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with open(log_path, "ab", buffering=0) as logf:
            proc = subprocess.Popen(
                _build_run_args(gpu_id, rpc, tm),
                stdout=logf, stderr=logf,
                env=_container_env_for_gpu(gpu_id),
                start_new_session=True,   # own process group -> clean, isolated kills
            )
        # Persist state
        with STATE_FILE.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = _read_state()
            servers = state.setdefault("servers", {})
            servers[str(gpu_id)] = {
                "gpu": gpu_id, "rpc_port": rpc, "tm_port": tm,
                "pid": proc.pid, "node": NODE_NAME, "log": str(log_path),
            }
            _write_state(state)
        return proc.pid
    except Exception as e:
        print(f"[server_manager] failed to start gpu{gpu_id}: {e}", file=sys.stderr)
        return None

def start_pool(gpus: List[int], base: int, spacing: int, tm_off: int) -> Dict[str, Dict]:
    started = {}
    for gid in gpus:
        rpc, tm = _derive_ports(gid, base, spacing, tm_off)
        if (is_port_open("127.0.0.1", rpc) and _stranger_on_port(gid, rpc) is None
                and _wedged_pid_on_port(rpc) is None):
            _clear_park(gid)
            started[str(gid)] = {"rpc_port": rpc, "tm_port": tm, "pid": None, "already_running": True}
            clients = _evaluator_pids_on_port(rpc)
            if clients:
                # Left by an earlier run (a plain `stop` lets running evaluations
                # finish). The server stays theirs; the scheduler starts no job on
                # it until they have ended (manage_continuous.py: _server_in_use).
                started[str(gid)]["in_use_by"] = clients
                print(f"[server_manager] gpu{gid}: evaluator pid(s) {clients} of an earlier run still "
                      f"drive on rpc {rpc}; new jobs on this GPU wait for them", flush=True)
        else:
            rc = ensure(gid, base, spacing, tm_off)
            rec = _read_state().get("servers", {}).get(str(gid), {})
            started[str(gid)] = {"rpc_port": rpc, "tm_port": tm, "pid": rec.get("pid"), "listening": rc == 0}
    return started

def _evaluator_pids_on_port(rpc: int) -> List[int]:
    """PIDs of leaderboard evaluators that were started against this RPC port, also of one
    whose container is still starting."""
    return list(evaluations_on_port(rpc))


def stop_pool(idle_only: bool = False, kill_clients: bool = False) -> Tuple[List[str], List[str]]:
    """Stop this node's servers.

    idle_only:    leave a server whose evaluator is still running (an in-flight
                  job may finish; the caller is told which servers stayed up).
    kill_clients: end this campaign's evaluations first, then stop every server.

    Our record can be an old one, and somebody else have the port by now. Only what this
    campaign has started is ended: not a server that it was allowed to use, either.

    A GPU has one server on record. An evaluation can still drive on the one that an
    earlier run started for it, if that run had other ports: such a server is known by
    the campaign that it names, and stopped as well.

    Returns the servers that were left up for their evaluator, and those that could not
    be stopped ("gpu 0", or "port 2000" without a record).
    """
    def end(evaluators):
        if evaluators:
            print(f"[server_manager] ending the running evaluations, pid(s) {sorted(evaluators)}", flush=True)
            kill_evaluators(evaluators)

    in_use, failed = [], []
    if kill_clients:
        end(evaluators_of_campaign(STATE_DIR))
    servers = [(rec.get("gpu"), rec.get("rpc_port")) for rec in (_read_state().get("servers") or {}).values()]
    # (The simulated nodes of a test share a machine. A coordinator that ends looks after its own.)
    servers += [(None, rpc) for rpc in sorted({
        rpc for pid, rpc in servers_of_campaign(STATE_DIR).items()
        if kill_clients or (setting_of(pid, "SLURMD_NODENAME") or os.uname().nodename) == NODE_NAME
    } - {rpc for _, rpc in servers})]
    for gpu, rpc in servers:
        # Signalling only the recorded pid (the `singularity run` session leader)
        # leaves the CarlaUE4 child running, and that pid may be stale. Reuse the
        # port-matched group kill the relaunch path uses instead.
        name = f"port {rpc}" if gpu is None else f"gpu {gpu}"
        try:
            gpu, rpc = None if gpu is None else int(gpu), int(rpc)
            clients = _evaluator_pids_on_port(rpc) if (idle_only or kill_clients) else []
            if kill_clients:
                # One that does not say whose it is belongs to the server it drives on.
                unsaid = [pid for pid in clients if campaign_of(pid) is None]
                if unsaid and _stranger_on_port(gpu, rpc) is None:
                    end(unsaid)
            if not _servers_on_port(gpu, rpc, adopted=False)[0]:
                continue            # it has ended already
            if clients and idle_only:
                print(f"[server_manager] {name}: evaluator pid(s) {clients} still running on rpc {rpc}; "
                      f"server left up", flush=True)
                in_use.append(name)
                continue
            if (not _kill_gpu_server(gpu, rpc, adopted=False)
                    and _servers_on_port(gpu, rpc, adopted=False)[0]):
                failed.append(name)
        except Exception as exc:
            print(f"[server_manager] {name}: could not stop its server: {exc}", file=sys.stderr, flush=True)
            failed.append(name)
    # State file left in place for health checks
    return in_use, failed

def health() -> int:
    state = _read_state()
    servers = state.get("servers") or {}
    for k, rec in sorted(servers.items(), key=lambda kv: int(kv[0])):
        rpc = rec.get("rpc_port")
        how = _stranger_on_port(int(k), rpc) or ("OK" if is_port_open("127.0.0.1", rpc) else "DOWN")
        print(f"gpu{k}: rpc={rpc} tm={rec.get('tm_port')} pid={rec.get('pid')} {how}")
    return 0

def ensure(gpu_id: int, base: int, spacing: int, tm_off: int, force: bool = False) -> int:
    rpc, tm = _derive_ports(gpu_id, base, spacing, tm_off)
    why = _stranger_on_port(gpu_id, rpc)
    if why:                         # also if a restart is asked for: that is about our own server
        return _leave_to_stranger(gpu_id, why)
    # Trust an existing listener -- UNLESS the process behind it is wedged
    # (uninterruptible D-state / zombie). An open socket does not mean the GPU is
    # alive: a wedged server keeps its port open while the next job hangs on it, and
    # reusing it is exactly what accumulates into a "Kill task failed" node drain.
    #
    # force=True is an explicit restart request (operator `restart-gpu`, or a
    # job that ended with a simulator failure): a server can hang while its
    # socket still accepts connections and its process is not in D/Z state, so
    # the listener is not trusted and the boot loop below replaces it.
    if force:
        print(f"[server_manager] gpu{gpu_id}: restart requested; replacing the server on rpc {rpc}",
              flush=True)
    elif is_port_open("127.0.0.1", rpc):
        wedged = _wedged_pid_on_port(rpc)
        if wedged is None:
            _clear_park(gpu_id)
            return 0
        print(f"[server_manager] gpu{gpu_id}: listener on rpc {rpc} is WEDGED "
              f"(pid {wedged} D/Z-state) — recycling", file=sys.stderr, flush=True)
        _kill_gpu_server(gpu_id, rpc)      # parks the GPU if it cannot be killed
        if _park_path(gpu_id).exists():
            return 3                        # wedged + unkillable -> parked; stop here
    # Every restart asked for so far is met by the server started now. A request left
    # over from an earlier run would have it replaced again before its first job.
    try:
        (STATE_DIR / "restart" / f"{NODE_NAME}_gpu{gpu_id}.restart").unlink()
    except OSError:
        pass
    attempts = setting("CARLA_BOOT_ATTEMPTS", 3)
    timeout  = setting("CARLA_BOOT_TIMEOUT_SEC", 120)
    attempt = 0
    while attempt < attempts:
        attempt += 1
        if _kill_gpu_server(gpu_id, rpc) is False or is_port_open("127.0.0.1", tm):
            _park_gpu(gpu_id, f"port pair {rpc}/{tm} unavailable")
            return 3
        _home_flag_usable(gpu_id)       # its check, once per process, is not part of the boot time
        begin = time.monotonic()
        print(f"[server_manager] gpu{gpu_id}: launch attempt {attempt}/{attempts} on rpc {rpc}")
        _HOME_LAUNCH.pop(gpu_id, None)
        pid = start_one(gpu_id, rpc, tm)
        healthy = bool(pid and _wait_healthy(rpc, pid, timeout))
        try:
            append_event(STATE_DIR / "metrics" / "servers" / NODE_NAME / "carla_pool.jsonl", {
                "event": "boot", "ts": iso_now(), "node": NODE_NAME, "gpu_id": gpu_id,
                "rpc_port": rpc, "listening": healthy, "ready_seconds": time.monotonic() - begin,
                # "flag": launched with --home; "bind": the shared-HOME launch.
                "home_mode": _HOME_LAUNCH.get(gpu_id),
                "slurm_job_id": os.environ.get("SLURM_JOB_ID")})
        except OSError as exc:
            print(f"[server_manager] could not record boot telemetry: {exc}", file=sys.stderr)
        if healthy:
            print(f"[server_manager] gpu{gpu_id}: healthy on rpc {rpc}")
            _clear_park(gpu_id)
            return 0
        print(f"[server_manager] gpu{gpu_id}: boot attempt {attempt} failed", file=sys.stderr)
        _kill_gpu_server(gpu_id, rpc)   # tidy the failed attempt before retrying
        if _fall_back_to_shared_home(gpu_id):
            # The launch that ran before keeps all of its attempts: the failed
            # one tried an option that this site may not be able to boot with.
            attempt -= 1
    # Every attempt segfaulted on boot -> park the GPU so workers stop throwing
    # jobs at it (which would just fast-fail and burn the queue). The worker
    # periodically re-runs ensure(); a later success clears the park.
    _park_gpu(gpu_id, f"CARLA failed to boot {attempts}x on rpc {rpc}")
    print(f"[server_manager] gpu{gpu_id}: PARKED after {attempts} failed boots", file=sys.stderr)
    return 3

def parse_args():
    p = argparse.ArgumentParser("carla_server_manager")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("start", help="start persistent server pool")
    sp.add_argument("--gpus", type=str, default="auto", help='Comma list like "0,1,2" or "auto" for 0..(N-1)')
    sp.add_argument("--base-rpc-port", type=int, default=DEFAULT_BASE)
    sp.add_argument("--port-spacing", type=int, default=DEFAULT_SPACING)
    sp.add_argument("--tm-offset", type=int, default=DEFAULT_TM_OFFSET)

    st = sub.add_parser("stop", help="stop persistent server pool")
    st.add_argument("--idle-only", action="store_true",
                    help="leave servers whose evaluator is still running")
    st.add_argument("--kill-clients", action="store_true",
                    help="end the evaluators attached to the servers first")
    sub.add_parser("health", help="check pool health")

    se = sub.add_parser("ensure", help="ensure a server exists for ONE gpu")
    se.add_argument("--gpu", type=int, required=True)
    se.add_argument("--base-rpc-port", type=int, default=DEFAULT_BASE)
    se.add_argument("--port-spacing", type=int, default=DEFAULT_SPACING)
    se.add_argument("--tm-offset", type=int, default=DEFAULT_TM_OFFSET)
    se.add_argument("--force", action="store_true",
                    help="replace the server even if its RPC port still accepts connections")

    return p.parse_args()

def main():
    args = parse_args()
    if args.cmd == "start":
        gpus = discover_gpus() if args.gpus == "auto" else [int(x) for x in args.gpus.split(",")]
        # They would take jobs for the same GPUs as the workers of the run that starts now.
        for group in end_orphaned_workers(STATE_DIR):
            print(f"[server_manager] ended workers whose coordinator is gone (process group {group})", flush=True)
        info = start_pool(gpus, args.base_rpc_port, args.port_spacing, args.tm_offset)
        print(json.dumps({"started": info}, indent=2))
        return 0
    if args.cmd == "stop":
        in_use, failed = stop_pool(idle_only=args.idle_only, kill_clients=args.kill_clients)
        if failed:
            print(f"NOT STOPPED: the server of {', '.join(failed)} is still there", file=sys.stderr)
            return 1
        print("STOPPED" + (f", except the server of {', '.join(in_use)} (in use)" if in_use else ""))
        return 0
    if args.cmd == "health":
        return health()
    if args.cmd == "ensure":
        return ensure(args.gpu, args.base_rpc_port, args.port_spacing, args.tm_offset,
                      force=args.force)
    return 0

if __name__ == "__main__":
    sys.exit(main())