#!/usr/bin/env python3
"""
Persistent CARLA health and status monitor (queue-aware) + live GPU metrics.

Adds columns:
  SM%  MEM%  TEMP  PWR

Reads:
  - Healthbeats:   $STATE_DIR/health/*.json (writer: manage_continuous.py)
  - Metrics cache: $STATE_DIR/metrics/node/<NODE>/last/gpu<id>.json (writer: metrics_daemon.py)
"""
import os, re, sys, time, json, argparse, subprocess
from pathlib import Path
from datetime import datetime, timezone

PROJECT_ROOT = Path(os.environ.get('PROJECT_ROOT', os.getcwd()))
STATE_DIR = Path(os.environ.get('STATE_DIR', PROJECT_ROOT / 'collection_state'))
HEALTH_DIR = STATE_DIR / 'health'
RESTART_DIR = STATE_DIR / 'restart'
QUEUE_FILE = STATE_DIR / 'job_queue.json'
NODE_NAME  = os.environ.get('SLURMD_NODENAME') or os.uname().nodename
METRICS_LAST_DIR = STATE_DIR / 'metrics' / 'node' / NODE_NAME / 'last'

def _now_utc(): return datetime.now(timezone.utc)
def _iso(): return _now_utc().isoformat()
def _read_json(p: Path):
    try: return json.load(open(p))
    except Exception: return None
def _age_sec(iso_ts: str) -> float:
    try:
        dt = datetime.fromisoformat((iso_ts or '').replace('Z', '+00:00'))
        return max(0.0, (_now_utc() - dt).total_seconds())
    except Exception:
        return float('inf')

def _get_current_job_id() -> str:
    jf = STATE_DIR / 'current_slurm_job.txt'
    return jf.read_text().strip() if jf.exists() else ""

def _get_nodes_from_job(job_id: str):
    if not job_id: return []
    def scontrol(*args):
        return subprocess.check_output(['scontrol', 'show', *args], text=True, stderr=subprocess.DEVNULL)
    try:
        # ReqNodeList= and ExcNodeList= are what was asked for, not where the job runs.
        nodes = re.search(r'(?m)^\s*NodeList=(\S+)', scontrol('job', job_id))
        if nodes is None or nodes.group(1) == '(null)':
            return []
        return scontrol('hostnames', nodes.group(1)).split()
    except Exception:
        return []

# Workers pause this long at most before they write another heartbeat, if the heartbeat
# does not say how long (`quiet_sec`; see persistent_carla_worker.sh).
_QUIET_SEC = {'degraded': 900, 'parked': 300}
# On top of that: a parked GPU first tries to start CARLA, up to four times 120 s.
_QUIET_MARGIN_SEC = 600

def _scan_beats(stale_after=30):
    beats = []
    running = _index_running_jobs()
    HEALTH_DIR.mkdir(parents=True, exist_ok=True)
    for p in sorted(HEALTH_DIR.glob('*.json')):
        d = _read_json(p)
        if not isinstance(d, dict): continue
        d.setdefault('file', str(p))
        if 'gpu_id' not in d:
            name = p.stem
            try:
                if 'gpu' in name: d['gpu_id'] = int(name.split('gpu')[-1])
            except Exception: pass
        hb = d.get('last_heartbeat') or d.get('timestamp')
        d['age_sec'] = _age_sec(hb) if hb else float('inf')
        status = (d.get('status') or 'unknown').lower()
        # Some are written once and then not refreshed. 'failed' (worker stopped) is
        # its last word. 'busy' holds while the queue has the job as running. A worker
        # that pauses ('degraded' after repeated fast failures, 'parked' without a
        # CARLA server) is silent for the length of the pause; after that it is gone.
        limit = stale_after
        if status in _QUIET_SEC:
            limit = max(limit, (d.get('quiet_sec') or _QUIET_SEC[status]) + _QUIET_MARGIN_SEC)
        elif status == 'busy' and (d.get('node') or '', d.get('gpu_id')) in running:
            limit = float('inf')
        if d['age_sec'] > limit and status not in ('down','stale','failed'):
            d['status'] = 'stale'
        beats.append(d)
    return beats

def _index_running_jobs():
    idx = {}
    q = _read_json(QUEUE_FILE) or {}
    for j in (q.get('jobs') or []):
        if j.get('status') == 'running':
            node = j.get('node') or ''
            gpu  = j.get('gpu')
            if gpu is None: continue
            idx[(node, int(gpu))] = {
                "id": j.get('id'), "agent": j.get('agent'),
                "route": j.get('route'), "weather": j.get('weather'),
                "start_time": j.get('start_time'),
            }
    return idx

def _fmt_age(age):
    if age == float('inf'): return '—'
    return f"{int(age):>4}s"

def _fmt_cell(value, width, fmt=".0f"):
    """Right-align a numeric cell or show '-' when missing.

    - value: numeric or None
    - width: column width for alignment
    - fmt: format spec for numbers (default: no decimals)
    """
    if value is None:
        return f"{'-':>{width}}"
    try:
        return f"{format(value, fmt):>{width}}"
    except Exception:
        return f"{'-':>{width}}"

def _gpu_jobs_map():
    """{(node, gpu_id): jobs_completed} from gpu_status.json.

    The per-GPU completed count is maintained in gpu_status.json (v2 namespaced
    {"nodes": {node: {gpu: {jobs_completed, total_runtime}}}}), NOT in the
    heartbeat files -- so the Jobs column must come from here.
    """
    d = _read_json(STATE_DIR / 'gpu_status.json') or {}
    out = {}
    nodes = d.get('nodes') if isinstance(d, dict) else None
    if isinstance(nodes, dict):
        for node, gpus in nodes.items():
            if isinstance(gpus, dict):
                for g, info in gpus.items():
                    try:
                        out[(node, int(g))] = int((info or {}).get('jobs_completed', 0))
                    except Exception:
                        pass
    return out


def _read_metrics(gpu_id: int, node: str = None):
    # Metrics live per-node at metrics/node/<node>/last/gpu<id>.json. Key off the
    # beat's node, NOT the local NODE_NAME -- otherwise `monitor` run from the
    # login node (or any node != the GPU's) finds nothing and shows blank columns.
    metrics_dir = (STATE_DIR / 'metrics' / 'node' / node / 'last') if node else METRICS_LAST_DIR
    p = metrics_dir / f"gpu{int(gpu_id)}.json"
    if not p.exists(): return {}
    try:
        d = json.load(open(p))
        # Normalize % fields (already 0-100 from nvidia-smi)
        mem_pct = None
        if d.get("mem_total_MiB"):
            mem_pct = (d.get("mem_used_MiB",0)/max(1,d["mem_total_MiB"])) * 100.0
        return {
            "sm": d.get("util_sm"),
            "mem": mem_pct,
            "temp": d.get("tempC"),
            "pwr": d.get("power_W")
        }
    except Exception:
        return {}

def _print_table(beats, nodes_hint=None):
    nodes_hint = set(nodes_hint or [])
    print("="*138)
    print(f"CARLA HEALTH @ {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}   (node: {NODE_NAME})")
    print("="*138)
    print(f"{'Node':<22} {'GPU':>3}  {'Status':<8} {'Jobs':>5}  {'Age':>6}  {'RPC':>5}  {'TM':>5}   {'SM%':>5} {'MEM%':>6} {'TEMP':>5} {'PWRW':>5}  Message")
    print("-"*138)

    run_idx = _index_running_jobs()
    jobs_map = _gpu_jobs_map()
    seen_nodes, busy, idle, stale, troubled = set(), 0, 0, 0, 0

    for b in sorted(beats, key=lambda x: (x.get('node','zzz'), int(x.get('gpu_id', -1)))):
        node = b.get('node','?'); seen_nodes.add(node)
        gpu = b.get('gpu_id','?')
        run = None
        if isinstance(gpu, (int, str)) and str(gpu).isdigit():
            run = run_idx.get((node, int(gpu)))
        if run:
            b['status'] = 'busy'
            b['message'] = f"job {run['id']} {run['agent']}/{run['route']} w{run['weather']}"
        st = (b.get('status') or 'unknown').lower()
        if st == 'busy': busy += 1
        elif st == 'idle': idle += 1
        elif st == 'stale': stale += 1
        elif st in ('degraded', 'failed', 'parked'): troubled += 1

        jobs = jobs_map.get((node, int(gpu))) if str(gpu).isdigit() else None
        if jobs is None:
            jobs = b.get('jobs_completed') or b.get('jobs') or '-'
        age  = _fmt_age(b.get('age_sec', float('inf')))
        rpc  = b.get('rpc_port') or '-'
        tm   = b.get('tm_port') or '-'
        msg  = b.get('message') or ''
        m    = _read_metrics(gpu, node) if isinstance(gpu,(int,str)) and str(gpu).isdigit() else {}
        sm   = _fmt_cell(m.get('sm'), 5, '.0f')
        mem  = _fmt_cell(m.get('mem'), 6, '.0f')
        temp = _fmt_cell(m.get('temp'), 5, '.0f')
        pwr  = _fmt_cell(m.get('pwr'), 5, '.0f')
        print(f"{node:<22} {str(gpu):>3}  {st:<8} {str(jobs):>5}  {age:>6}  {str(rpc):>5}  {str(tm):>5}   {sm} {mem} {temp} {pwr}  {msg}")

    for n in sorted(nodes_hint - seen_nodes):
        print(f"{n:<22} {'—':>3}  {'unknown':<8} {'—':>5}  {'—':>6}  {'—':>5}  {'—':>5}   {'—':>5} {'—':>6} {'—':>5} {'—':>5}  (no heartbeat)")
    print("-"*138)
    trouble = f" degraded/failed/parked={troubled}" if troubled else ""
    print(f"Summary: busy={busy} idle={idle} stale={stale}{trouble} total={len(beats)}")
    print("="*138)

def cmd_status(args):
    job_id = _get_current_job_id()
    nodes  = _get_nodes_from_job(job_id)
    beats  = _scan_beats(stale_after=args.stale_after)
    _print_table(beats, nodes_hint=nodes)

def cmd_monitor(args):
    try:
        while True:
            os.system('clear')
            cmd_status(args)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass

def cmd_restart(args):
    RESTART_DIR.mkdir(parents=True, exist_ok=True)
    gpu_id = int(args.gpu_id)
    node = args.node or os.environ.get('SLURMD_NODENAME')
    if not node:
        suffix = f"_gpu{gpu_id}"
        owners = [p.stem[:-len(suffix)] for p in HEALTH_DIR.glob(f"*{suffix}.json")]
        if len(owners) > 1:
            raise SystemExit("GPU ordinal occurs on multiple nodes. Supply --node.")
        if not owners and (STATE_DIR / "current_slurm_job.txt").exists():
            raise SystemExit("No compute-node heartbeat for this GPU. Supply --node.")
        node = owners[0] if owners else os.uname().nodename
    flag = RESTART_DIR / f"{node}_gpu{gpu_id}.restart"
    # The worker replaces the server on this flag even if its port still
    # answers (ensure --force) and logs the text as the reason.
    flag.write_text(_iso() + " operator restart-gpu\n")
    print(f"Requested restart for {node} GPU {gpu_id}: {flag}")

def cmd_log(args):
    """Tail the worker log for one GPU (worker_<node>_gpu<id>.log, else any log for that GPU)."""
    log_dir = Path(os.environ.get('LOG_DIR', PROJECT_ROOT / 'logs'))
    gpu_id = int(args.gpu_id)
    candidates = []
    for pattern in (f'worker_*_gpu{gpu_id}.log', f'*gpu{gpu_id}*.log'):
        candidates.extend(sorted(log_dir.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True))
    seen = set(); ordered = []
    for p in candidates:
        if p not in seen:
            seen.add(p); ordered.append(p)
    if not ordered:
        print(f"No log found for GPU {gpu_id} under {log_dir}")
        return
    log = ordered[0]
    print(f"=== {log} ===")
    if args.follow:
        subprocess.call(['tail', '-n', str(args.lines), '-f', str(log)])
    else:
        subprocess.call(['tail', '-n', str(args.lines), str(log)])

def cmd_cleanup(args):
    beats = _scan_beats(stale_after=args.stale_after); removed = 0
    for b in beats:
        old_failure = b.get('status') == 'failed' and b.get('age_sec', 0) > args.stale_after
        if (b.get('status') in ('stale','down') or old_failure) and b.get('file'):
            try:
                Path(b['file']).unlink(missing_ok=True); removed += 1
            except Exception: pass
    print(f"Removed {removed} stale heartbeat files.")

def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='cmd')
    p_status = sub.add_parser('status', help='print one-time health table')
    p_status.add_argument('--stale-after', type=int, default=30)
    p_status.set_defaults(func=cmd_status)

    p_monitor = sub.add_parser('monitor', help='continuous monitor (clears screen)')
    p_monitor.add_argument('--interval', type=int, default=30)
    p_monitor.add_argument('--stale-after', type=int, default=30)
    p_monitor.set_defaults(func=cmd_monitor)

    p_restart = sub.add_parser('restart', help='request restart for a GPU')
    p_restart.add_argument('gpu_id', type=int); p_restart.add_argument('--node', type=str, default=None)
    p_restart.set_defaults(func=cmd_restart)

    p_log = sub.add_parser('log', help='show recent worker log lines for a GPU')
    p_log.add_argument('gpu_id', type=int)
    p_log.add_argument('--lines', type=int, default=200)
    p_log.add_argument('-f', '--follow', action='store_true')
    p_log.set_defaults(func=cmd_log)

    p_cleanup = sub.add_parser('cleanup', help='remove stale heartbeat files')
    p_cleanup.add_argument('--stale-after', type=int, default=300)
    p_cleanup.set_defaults(func=cmd_cleanup)

    if len(sys.argv) == 1:
        args = parser.parse_args(['status'])
    else:
        args = parser.parse_args()
    args.func(args)

if __name__ == '__main__':
    main()