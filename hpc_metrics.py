#!/usr/bin/env python3
# hpc_metrics.py
import fcntl
import gzip
import math
import os, re, sys, json, shutil, time, signal, socket, subprocess
from pathlib import Path
from datetime import datetime, timezone

# Optional deps
try:
    import psutil  # type: ignore
except Exception:
    psutil = None

class NVMLUnavailable(Exception): ...

def iso_now():
    return datetime.now(timezone.utc).isoformat()

def utc_now():
    """The time in UTC without a time zone, as the queue and the history hold it."""
    return datetime.now(timezone.utc).replace(tzinfo=None)

def append_event(path, event):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(json.dumps(event) + "\n")
        stream.flush()


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)

def safe_float(x, default=None):
    try: return float(x)
    except Exception: return default

def safe_int(x, default=None):
    try: return int(float(x))
    except Exception: return default

def node_name():
    return os.environ.get('SLURMD_NODENAME') or os.uname().nodename


_BAD_SETTINGS = set()       # those already reported by this process


def setting(name, default, least=None):
    """A number from the environment, of the type of its default.

    An empty value counts as not set. One that is not a number is reported and the
    default applies: every worker would otherwise end at its first job, over a
    typing error (`start` refuses such a value beforehand, see continuous_cli.py).
    """
    text = (os.environ.get(name) or '').strip()
    if not text:
        return default
    try:
        if isinstance(default, int):
            try:
                value = int(text)
            except ValueError:
                value = int(float(text))                    # '3600.0'
        else:
            value = float(text)
            if not math.isfinite(value):
                raise ValueError(text)
    except (ValueError, OverflowError):
        if (name, text) not in _BAD_SETTINGS:
            _BAD_SETTINGS.add((name, text))
            print(f"[settings] {name}={text} is not a number; using {default}", file=sys.stderr)
        return default
    return value if least is None else max(least, value)


_DEVICE_TOKEN = re.compile(r"^(\d+|GPU-[0-9A-Za-z-]+|MIG-[0-9A-Za-z/-]+)$")
_SHORT_LIST_REPORTED = set()


def visible_gpu_device(ordinal, env=None):
    """Device identifier for a worker's local GPU ordinal.

    Workers number their GPUs 0..N-1. That is the device index only when the
    allocation's devices are numbered from zero (device cgroups, or a whole-node
    job). Where the scheduler hands out physical indices instead, for example
    CUDA_VISIBLE_DEVICES=4,5,6,7 on a shared node, ordinal 0 has to select
    device 4. Returns the ordinal itself when no usable list is inherited.

    A list that names fewer devices than this node runs workers on (LOCAL_GPUS /
    GPUS_PER_NODE) cannot be the list for these workers, for example a
    CUDA_VISIBLE_DEVICES=0 carried over from a login shell. Mapping only the
    ordinals it covers would put two workers on one device, so such a list is
    ignored for every worker: all of them keep their ordinal, as before.
    """
    env = os.environ if env is None else env
    listed = (env.get("CUDA_VISIBLE_DEVICES") or "").strip()
    entries = [e.strip() for e in listed.split(",") if e.strip()]
    ordinal = int(ordinal)
    if not entries or not all(_DEVICE_TOKEN.match(e) for e in entries):
        return str(ordinal)
    workers = safe_int(env.get("LOCAL_GPUS") or env.get("GPUS_PER_NODE"))
    if workers and len(entries) < workers:
        if listed not in _SHORT_LIST_REPORTED:
            _SHORT_LIST_REPORTED.add(listed)
            print(f"[gpu] CUDA_VISIBLE_DEVICES={listed} names {len(entries)} device(s) but this node "
                  f"runs {workers} workers; ignoring it and using each worker's ordinal as its "
                  f"device index", file=sys.stderr, flush=True)
        return str(ordinal)
    if 0 <= ordinal < len(entries):
        return entries[ordinal]
    return str(ordinal)


def _listening_ports():
    """The TCP ports on which something listens on this machine, or None if the kernel does not say."""
    ports = None
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(table) as lines:
                rows = [line.split() for line in lines][1:]
        except OSError:
            continue
        ports = (ports or set()) | {int(row[1].rpartition(":")[2], 16) for row in rows if row[3] == "0A"}   # LISTEN
    return ports


def is_port_open(host, port):
    """Whether something listens on a TCP port.

    On this machine the kernel is asked, because to connect is not harmless: of 3,229 connections to
    CARLA 0.9.10.1 that were closed at once, 4 made the server crash ("Exception thrown: close: Bad
    file descriptor", signal 11). Of 4,321 that were closed after 0.05 s, none did.
    """
    try:
        port = int(port)
    except (TypeError, ValueError):
        return False
    listening = _listening_ports() if host in ("127.0.0.1", "localhost") else None
    if listening is not None:
        return port in listening
    try:
        with socket.create_connection((host, port), timeout=1):
            time.sleep(0.05)
            return True
    except OSError:
        return False


def local_gpus(env=None):
    """(number of GPUs that a run started by hand has on this machine, what says so)"""
    env = os.environ if env is None else env
    for name in ("GPUS_PER_NODE", "LOCAL_GPUS"):
        if safe_int(env.get(name)):
            return safe_int(env[name]), name
    listed = (env.get("CUDA_VISIBLE_DEVICES") or "").strip()
    entries = [e.strip() for e in listed.split(",") if e.strip()]
    if entries and all(_DEVICE_TOKEN.match(e) for e in entries):
        return len(entries), f"CUDA_VISIBLE_DEVICES={listed}"
    if safe_int(env.get("SLURM_GPUS_ON_NODE")):
        return safe_int(env["SLURM_GPUS_ON_NODE"]), "SLURM_GPUS_ON_NODE"
    try:
        answer = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30).stdout
        found = sum(line.startswith("GPU ") for line in answer.splitlines())
    except (OSError, subprocess.SubprocessError):
        found = 0
    return (found, "nvidia-smi") if found else (8, "the default, as nvidia-smi names none")


# In the environment of everything that a coordinator starts, and of every CARLA server and
# evaluator: the state directory of the campaign that started it. Two campaigns on one
# machine take the same ports unless they are told otherwise, so a port does not say whose
# a process is.
CAMPAIGN_ENV = "HPC_CARLA_CAMPAIGN"


def setting_of(pid, name):
    """An environment variable that a process was started with. None if it has none, or
    if we may not look."""
    key = os.fsencode(name) + b"="
    try:
        with open(f"/proc/{pid}/environ", "rb") as f:
            return next((os.fsdecode(v[len(key):]) for v in f.read().split(b"\0") if v.startswith(key)), None)
    except OSError:
        return None


def campaign_of(pid):
    """State directory of the campaign that started this server or evaluator. None if
    it does not say: started by hand, or not readable."""
    return setting_of(pid, CAMPAIGN_ENV)


def _command_lines():
    """(pid, argv) of every other process on this node."""
    try:
        names = os.listdir("/proc")
    except OSError:
        return
    for name in names:
        if not name.isdigit() or int(name) == os.getpid():
            continue
        try:
            with open(f"/proc/{name}/cmdline", "rb") as f:
                yield int(name), [os.fsdecode(arg) for arg in f.read().split(b"\0")]
        except OSError:
            continue


def servers_of_campaign(state_dir):
    """{pid: RPC port} of the CARLA servers on this node, with their containers, that the
    campaign with this state directory has started."""
    campaign = str(Path(state_dir).resolve())
    found = {}
    for pid, argv in _command_lines():
        port = next((arg.partition("=")[2] for arg in argv if re.match(r"-carla-rpc-port=\d+$", arg)), None)
        if port and campaign_of(pid) == campaign:
            found[pid] = int(port)
    return found


def _process_groups():
    """{process group: {pid: the names in its command line, without directories}} on this node."""
    groups = {}
    for pid, argv in _command_lines():
        if any(argv):                       # not one that has ended and only waits to be cleared away
            try:
                groups.setdefault(os.getpgid(pid), {})[pid] = {os.path.basename(arg) for arg in argv}
            except OSError:
                pass
    return groups


def end_orphaned_workers(state_dir, force=False):
    """End the workers and watchdogs that a coordinator of this campaign left behind on this
    node when it was killed. They go on taking jobs. What records a job that still drives goes
    on (`manage_continuous.py run`), unless `force`; its evaluation always does. Returns their
    process groups. One in which anything else runs as well is left alone."""
    campaign = str(Path(state_dir).resolve())
    shells = {"persistent_carla_worker.sh", "carla_watchdog.sh"}
    ended = []
    for group, members in _process_groups().items():
        names = set().union(*members.values())
        if (not names & shells or "continuous_collection_persistent.sh" in names
                or any(campaign_of(pid) != campaign and os.path.exists(f"/proc/{pid}") for pid in members)):
            continue
        ended.append(group)
        try:
            if force:
                os.killpg(group, signal.SIGKILL)
                continue
            os.killpg(group, signal.SIGSTOP)        # none may start another process in between
            for pid, names in _process_groups().get(group, {}).items():
                if names & (shells | {"carla_server_manager.py"}):          # (it would start a server)
                    os.kill(pid, signal.SIGTERM)
            os.killpg(group, signal.SIGCONT)
        except ProcessLookupError:
            pass
    return ended


def running_evaluators():
    """{pid: argv} of the leaderboard evaluators on this node.

    Every process whose arguments name leaderboard_evaluator. The shell wrappers
    around an evaluator are among them, but carry its whole command as ONE token,
    so only the evaluator itself has its options as arguments of their own.
    """
    return {pid: argv for pid, argv in _command_lines() if any("leaderboard_evaluator" in arg for arg in argv)}


def evaluators_on_port(rpc):
    """Those of them that use this RPC port: `--port <rpc>`, or `--port=<rpc>`."""
    want = str(rpc)
    return {pid: argv for pid, argv in running_evaluators().items()
            if "--port=" + want in argv or ("--port", want) in zip(argv, argv[1:])}


def evaluations_on_port(rpc):
    """Those, and the shell wrappers around an evaluator that a campaign has started for this
    port: they are all there is while its container starts."""
    port = re.compile(r"--port[ =][\\'\"]*" + str(rpc) + r"($|[\\'\"\s])")
    known = evaluators_on_port(rpc)
    return {pid: argv for pid, argv in running_evaluators().items()
            if pid in known or port.search(" ".join(argv)) and campaign_of(pid)}


def evaluators_of(job_dir):
    """Those of them that write to this job directory, with the shell wrappers around
    the evaluator: they are all there is while its container starts."""
    checkpoint = re.compile(r"--checkpoint[ =][\\'\"]*" + re.escape(os.path.join(job_dir, "results.json"))
                            + r"($|[\\'\"\s])")
    return {pid: argv for pid, argv in running_evaluators().items() if checkpoint.search(" ".join(argv))}


def evaluators_of_campaign(state_dir):
    """Those of them that the campaign with this state directory has started, with the
    shell wrappers around the evaluator."""
    campaign = str(Path(state_dir).resolve())
    return {pid: argv for pid, argv in running_evaluators().items() if campaign_of(pid) == campaign}


def kill_evaluators(pids):
    """SIGKILL each evaluator's process group (the scheduler starts every
    evaluator in a session of its own), never the caller's own group."""
    for pid in pids:
        try:
            group = os.getpgid(pid)
            if group != os.getpgrp():
                os.killpg(group, signal.SIGKILL)
            else:
                os.kill(pid, signal.SIGKILL)
        except Exception:
            pass


def find_gpucomp():
    """Locate libnvidia-gpucomp.so.<driver> for the NVIDIA driver of THIS node.

    The file name carries the driver version and the directory varies by node
    type (for example 575.57.08 under /usr/lib/x86_64-linux-gnu, 580.82.07 under
    /cm/local/apps/cuda/libs/current/lib64), so it has to be looked up on the
    node that launches the container. Returns the absolute path, or None.
    """
    import glob
    # 1) ldconfig cache - most reliable; respects the node's configured lib paths.
    try:
        out = subprocess.run(
            ["ldconfig", "-p"], capture_output=True, text=True, timeout=10
        ).stdout
        for line in out.splitlines():
            if "libnvidia-gpucomp.so" in line and "=>" in line:
                path = line.split("=>")[-1].strip()
                if os.path.exists(path):
                    return path
    except Exception:
        pass
    # 2) Fallback: glob known locations (L40S, H100/Bright-cluster, RHEL).
    for pattern in (
        "/usr/lib/x86_64-linux-gnu/libnvidia-gpucomp.so.*",
        "/cm/local/apps/cuda/libs/current/lib64/libnvidia-gpucomp.so.*",
        "/usr/lib64/libnvidia-gpucomp.so.*",
    ):
        hits = sorted(glob.glob(pattern))
        if hits:
            return hits[0]
    return None

class GPUSampler:
    """
    Collect GPU metrics via nvidia-smi (no hard NVML dependency).
    Returns a list of dicts keyed by gpu index.
    """
    Q_GPU = [
        "index","uuid","name","temperature.gpu","utilization.gpu","utilization.memory",
        "memory.total","memory.used","clocks.sm","clocks.mem","pstate","power.draw","power.limit","fan.speed"
    ]
    Q_PROC = ["gpu_uuid","pid","process_name","used_memory"]

    def __init__(self):
        # Build uuid->index map
        self.uuid_to_index = {}
        g = run(["nvidia-smi","--query-gpu="+",".join(self.Q_GPU),
                 "--format=csv,noheader,nounits"])
        if g.returncode != 0:
            raise NVMLUnavailable(g.stderr.strip() or "nvidia-smi not available")
        for line in g.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            idx = safe_int(parts[0]); uuid = parts[1]
            self.uuid_to_index[uuid] = idx

    def sample(self):
        out = run(["nvidia-smi","--query-gpu="+",".join(self.Q_GPU),
                   "--format=csv,noheader,nounits"])
        if out.returncode != 0:
            raise NVMLUnavailable(out.stderr.strip())
        gpus = []
        now = iso_now()
        for line in out.stdout.strip().splitlines():
            p = [x.strip() for x in line.split(",")]
            rec = {
                "ts": now,
                "index": safe_int(p[0]), "uuid": p[1], "name": p[2],
                "tempC": safe_float(p[3]), "util_sm": safe_float(p[4]),
                "util_mem": safe_float(p[5]),
                "mem_total_MiB": safe_int(p[6]), "mem_used_MiB": safe_int(p[7]),
                "clock_sm_MHz": safe_int(p[8]), "clock_mem_MHz": safe_int(p[9]),
                "pstate": p[10], "power_W": safe_float(p[11]),
                "power_cap_W": safe_float(p[12]), "fan_pct": safe_float(p[13]),
            }
            gpus.append(rec)
        # processes
        pro = run(["nvidia-smi","--query-compute-apps="+",".join(self.Q_PROC),
                   "--format=csv,noheader,nounits"])
        proc = []
        if pro.returncode == 0 and pro.stdout.strip():
            for line in pro.stdout.strip().splitlines():
                p = [x.strip() for x in line.split(",")]
                proc.append({
                    "gpu_uuid": p[0], "pid": safe_int(p[1]), "name": p[2],
                    "used_mem_MiB": safe_int(p[3]),
                })
        # attach procs to each gpu
        procs_by_uuid = {}
        for pr in proc:
            procs_by_uuid.setdefault(pr["gpu_uuid"], []).append(pr)
        for rec in gpus:
            rec["processes"] = procs_by_uuid.get(rec["uuid"], [])
        return gpus

class SystemSampler:
    def sample(self):
        now = iso_now()
        data = {"ts": now}
        if psutil:
            try:
                data.update({
                    "cpu_pct": psutil.cpu_percent(interval=None),
                    "load_1": os.getloadavg()[0] if hasattr(os, "getloadavg") else None,
                    "ram_total_MiB": int(psutil.virtual_memory().total/1048576),
                    "ram_used_MiB": int(psutil.virtual_memory().used/1048576),
                    "swap_total_MiB": int(psutil.swap_memory().total/1048576),
                    "swap_used_MiB": int(psutil.swap_memory().used/1048576),
                    "net_bytes_sent": int(sum(i.bytes_sent for i in psutil.net_io_counters(pernic=True).values())),
                    "net_bytes_recv": int(sum(i.bytes_recv for i in psutil.net_io_counters(pernic=True).values())),
                    "disk_read_bytes": int(sum(i.read_bytes for i in psutil.disk_io_counters(perdisk=True).values())),
                    "disk_write_bytes": int(sum(i.write_bytes for i in psutil.disk_io_counters(perdisk=True).values())),
                })
                return data
            except Exception:
                pass
        # Minimal fallback via /proc (no psutil)
        mem_total = mem_avail = None
        try:
            with open("/proc/meminfo") as f:
                mi = {k.strip(":"): int(v.split()[0]) for k,v in
                      [ln.split(None,1) for ln in f if ":" in ln]}
            mem_total = mi.get("MemTotal")
            mem_avail = mi.get("MemAvailable")
        except Exception:
            pass

        load_1 = None
        try:
            with open("/proc/loadavg") as f:
                load_1 = float(f.read().split()[0])
        except Exception:
            pass

        cpu_pct = None
        try:
            # Two-snapshot delta of /proc/stat for real utilisation.
            def _read_stat():
                with open("/proc/stat") as f:
                    for line in f:
                        if line.startswith("cpu "):
                            vals = list(map(int, line.split()[1:]))
                            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
                            return idle, sum(vals)
                return None, None
            idle0, total0 = _read_stat()
            time.sleep(0.1)
            idle1, total1 = _read_stat()
            if total1 is not None and total1 > total0:
                cpu_pct = round(100.0 * (1.0 - (idle1 - idle0) / (total1 - total0)), 1)
        except Exception:
            pass

        data.update({
            "cpu_pct": cpu_pct,
            "load_1": load_1,
            "ram_total_MiB": int(mem_total/1024) if mem_total else None,
            "ram_used_MiB": int((mem_total-mem_avail)/1024) if mem_total and mem_avail else None,
        })
        return data

class MetricsWriter:
    def __init__(self, state_dir: Path, job_id: str = ""):
        self.state_dir = Path(state_dir)
        self.metrics_dir = self.state_dir/"metrics"/"node"/node_name()
        (self.metrics_dir/"last").mkdir(parents=True, exist_ok=True)
        self.health_dir = self.state_dir/"health"
        # Per-job file suffix: "gpu.12345.jsonl" or "gpu.jsonl" when no job ID.
        suffix = f".{job_id}" if job_id else ""
        self._gpu_file = self.metrics_dir / f"gpu{suffix}.jsonl"
        self._sys_file = self.metrics_dir / f"system{suffix}.jsonl"

    @staticmethod
    def _worker_by_device(samples):
        """{device index: ordinal of the worker that uses it} (see visible_gpu_device)."""
        workers = safe_int(os.environ.get("LOCAL_GPUS") or os.environ.get("GPUS_PER_NODE")) or len(samples)
        used = {}
        for ordinal in range(workers):
            device = visible_gpu_device(ordinal)
            for s in samples:
                if device == str(s["index"]) or (
                        device.startswith("GPU-") and (s.get("uuid") or "").startswith(device)):
                    used[s["index"]] = ordinal
        return used

    def _active_job_by_gpu(self):
        # read this node's healthbeats and build (gpu->current_job) map
        mapping = {}
        me = node_name()
        if self.health_dir.exists():
            for p in self.health_dir.glob("*.json"):
                try:
                    d = json.load(open(p))
                    # health/ is shared by every node of the allocation and GPU
                    # ids repeat per node, so another node's beat must not label
                    # this node's samples.
                    if d.get("node") not in (None, me):
                        continue
                    gid = d.get("gpu_id")
                    if gid is not None:
                        mapping[int(gid)] = d.get("current_job")
                except Exception:
                    pass
        return mapping

    def write_gpu_samples(self, samples):
        static = self.metrics_dir / "static.json"
        if not static.exists():
            tmp = static.with_suffix(f".{os.getpid()}.tmp")
            hardware = {"node": node_name(), "architecture": os.uname().machine,
                        "cpu_count": os.cpu_count(), "gpus": [
                            {k: gpu.get(k) for k in ("index", "uuid", "name", "mem_total_MiB")}
                            for gpu in samples]}
            tmp.write_text(json.dumps(hardware))
            os.replace(tmp, static)
        job_map = self._active_job_by_gpu()
        workers = self._worker_by_device(samples)
        # append JSONL
        self._start_new_file_if_large(self._gpu_file)
        with open(self._gpu_file,"a") as f:
            for s in samples:
                rec = dict(s)
                rec["node"] = node_name()
                # `index` is the device. Jobs and heartbeats carry the ordinal of the
                # worker, which is another number on a shared node (devices 4-7).
                rec["gpu_id"] = workers.get(rec["index"])
                rec["job_id"] = job_map.get(rec["gpu_id"])
                f.write(json.dumps(rec, ensure_ascii=False)+"\n")
                # last/ cache per worker, for the health table
                if rec["gpu_id"] is not None:
                    last = self.metrics_dir/"last"/f"gpu{rec['gpu_id']}.json"
                    tmp = last.with_suffix(f".{os.getpid()}.tmp")
                    tmp.write_text(json.dumps(rec))
                    os.replace(tmp, last)

    @staticmethod
    def _start_new_file_if_large(path):
        """Moves a file aside, compressed, that has reached METRICS_ROTATE_MB (0: never). A node with
        eight GPUs writes some 0.2 GB a day. tools/metrics_streams.py reads the parts together."""
        limit = setting("METRICS_ROTATE_MB", 100.0, 0)
        if not limit or not path.exists() or path.stat().st_size < limit * 2**20:
            return
        taken = [int(p.name.split(".part")[1].split(".")[0]) for p in path.parent.glob(f"{path.stem}.part*.jsonl*")]
        part = path.with_name(f"{path.stem}.part{max(taken, default=0) + 1:04d}.jsonl")
        os.replace(path, part)
        compressed = Path(f"{part}.gz")
        try:
            with open(part, "rb") as source, gzip.open(compressed, "wb") as target:
                shutil.copyfileobj(source, target)
        except OSError:                 # a full disk: the part stays as it is
            if compressed.exists():
                compressed.unlink()
            raise
        part.unlink()

    def write_system_sample(self, sample):
        rec = dict(sample)
        rec["node"] = node_name()
        self._start_new_file_if_large(self._sys_file)
        with open(self._sys_file,"a") as f:
            f.write(json.dumps(rec, ensure_ascii=False)+"\n")
