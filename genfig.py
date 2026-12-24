#!/usr/bin/env python3
# file: generate_all_figures.py
# Faster, resumable figure generator with cached coverage counting and progress logs.
# Generates Figs 1–9, Table 2, and the 3D topology map.
#
# Quick tips:
#   - To skip the heavy coverage scan: add --skip-coverage
#   - To precompute coverage (parallel + cached): run with --only 8
#   - To resume: re-run; completed figures are skipped unless --force
#   - A figure whose data are missing is not drawn. The log says what is missing, and the exit status is 1.
#
# Requires: matplotlib pandas numpy pillow (Graphviz binary optional for DOT->PNG)
# No extra deps (uses stdlib concurrency).

import argparse, json, os, statistics, sys, tarfile, textwrap, subprocess, time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from concurrent.futures import ThreadPoolExecutor, as_completed

from tools.attempt_history import CLOCK_SLACK_SEC, epoch, metrics_root, queue_record
from tools.classify_outcomes import is_driving_outcome
from tools.given_paths import directory, file

# ---------------------------
# Utilities
# ---------------------------

class NoData(Exception):
    """Why a figure cannot be drawn."""

def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)

def ensure_outdir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def save_marker(outdir: Path, name: str):
    (outdir / f".done_{name}").write_text(time.strftime("%F %T"))

def done_marker(outdir: Path, name: str) -> bool:
    return (outdir / f".done_{name}").exists()

def save_or_dot(dot_str: str, out_png: Path, out_dot: Path):
    out_dot.write_text(dot_str)
    try:
        subprocess.run(["dot", "-Tpng", str(out_dot), "-o", str(out_png)],
                       check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except Exception:
        # Graphviz not available; PNG may be missing but DOT is saved
        pass

def human_tree(root: Path, max_depth=5, max_items_per_dir=20):
    lines, prefix_stack = [], []
    root = root.resolve()
    def walk(d: Path, depth: int):
        if depth > max_depth: return
        try:
            entries = sorted(e for e in d.iterdir() if not e.name.startswith("."))
        except Exception:
            return
        hidden = 0
        if len(entries) > max_items_per_dir:
            hidden = len(entries) - max_items_per_dir
            entries = entries[:max_items_per_dir]
        for i, e in enumerate(entries):
            is_last = (i == len(entries) - 1 and hidden == 0)
            connector = "└── " if is_last else "├── "
            lines.append("".join(prefix_stack) + connector + e.name + ("/" if e.is_dir() else ""))
            if e.is_dir():
                prefix_stack.append("    " if is_last else "│   ")
                walk(e, depth+1)
                prefix_stack.pop()
        if hidden:
            lines.append("".join(prefix_stack) + f"└── ... (+{hidden} more)")
    lines.append(root.name + "/")
    walk(root, 1)
    return "\n".join(lines)

def shards(route_dir: Path):
    """The archives a job's sensor data are packed into (leaderboard/team_code/sensor_stager.py)."""
    return sorted(p for p in (route_dir/"shards").glob("shard_*.tar*") if p.suffix != ".tmp")

def packed_images(shard: Path):
    """(camera folder, open archive, member) of each camera image in a shard."""
    with tarfile.open(shard) as tar:
        for member in tar:
            folder, _, name = member.name.partition("/")
            if folder.startswith("rgb") and name.lower().endswith(".png"):
                yield folder, tar, member

def camera_folders(route_dir: Path):
    # rgb_<sensor id>; before the consolidated agent: rgb, rgb_left, ...
    return sorted(p for p in route_dir.glob("rgb*") if p.is_dir())

def weather_order(weather):
    weather = str(weather)
    return not weather.isdigit(), int(weather) if weather.isdigit() else 0, weather

# ---------------------------
# Fig. 1 – System teaser
# ---------------------------

def fig01_system_teaser(outdir: Path):
    dot = r'''
digraph G {
  rankdir=LR; node [shape=rounded];
  subgraph cluster_user { label="Client / Login Node"; style=dashed; CLI [label="continuous_cli.py"]; }
  subgraph cluster_slurm { label="SLURM"; style=dashed; SCHED [label="Scheduler"]; }
  subgraph cluster_nodes {
    label="GPU Nodes (xN)"; style=dashed;
    subgraph cluster_node1 {
      label="Node A"; style=dotted;
      W1 [label="persistent_carla_worker.sh\n(CARLA + Healthcheck)", shape=box];
      A1 [label="Agent Wrapper\n(Leaderboard V1)"];
      W1 -> A1 [label="attach"];
    }
    subgraph cluster_node2 {
      label="Node B"; style=dotted;
      W2 [label="persistent_carla_worker.sh\n(CARLA + Healthcheck)", shape=box];
      A2 [label="Agent Wrapper\n(Leaderboard V1)"];
      W2 -> A2 [label="attach"];
    }
  }
  MON [label="Monitor\n(collection_state/)"];
  OUT [label="dataset/<agent>/weather/map/route/\n(sensors)", shape=folder];

  CLI -> SCHED [label="submit jobs"];
  SCHED -> W1 [label="launch"];
  SCHED -> W2 [label="launch"];
  A1 -> MON [label="state/metrics"];
  A2 -> MON [label="state/metrics"];
  A1 -> OUT [label="save()"];
  A2 -> OUT [label="save()"];
}
'''
    save_or_dot(dot, outdir/"fig01_system_teaser.png", outdir/"fig01_system_teaser.dot")

# ---------------------------
# Fig. 2 – Sequence
# ---------------------------

def fig02_sequence(outdir: Path):
    dot = r'''
digraph G {
  rankdir=LR; node [shape=plaintext];
  CLI [label="continuous_cli.py"]; SLURM [label="SLURM Scheduler"];
  CONT [label="Singularity Container"]; WORK [label="persistent_carla_worker.sh"];
  AGENT [label="Agent Wrapper"]; MON [label="Monitor"]; DS [label="dataset/..."];
  CLI -> SLURM [label="submit"]; SLURM -> CONT [label="spawn"];
  CONT -> WORK [label="start"]; AGENT -> WORK [label="RPC attach"];
  AGENT -> DS [label="standardized save()"]; WORK -> MON [label="health JSON"]; AGENT -> MON [label="state JSON"];
}
'''
    save_or_dot(dot, outdir/"fig02_sequence.png", outdir/"fig02_sequence.dot")

# ---------------------------
# Fig. 3 – Lifecycle (state machine)
# ---------------------------

def fig03_lifecycle(outdir: Path):
    dot = r'''
digraph G {
  rankdir=LR; node [shape=circle];
  RESET [label="reset\n(combos)"]; START [label="start\n(persistent)"];
  MON [label="monitor\n(health loop)"]; REC [label="recover\n(restart)"];
  RESET -> START -> MON; MON -> REC -> MON; MON -> RESET [style=dashed,label="all done / rerun"];
}
'''
    save_or_dot(dot, outdir/"fig03_lifecycle.png", outdir/"fig03_lifecycle.dot")

# ---------------------------
# Fig. 4 – Container card (text)
# ---------------------------

def fig04_container_card(outdir: Path):
    txt = textwrap.dedent("""
    Container Definition (excerpt)
    ------------------------------
    Base: NVIDIA/CARLA 0.9.10 (Singularity)
    Adds:
      - Python deps per agents (carla, numpy, pandas, matplotlib, pillow, torch, etc.)
      - OpenCV/codecs (libjpeg*) and CUDA compatibility
      - Leaderboard V1 + agent wrapper + health monitor
    """).strip()
    (outdir/"fig04_container_card.txt").write_text(txt)

# ---------------------------
# Fig. 5 – Dataset tree (text + DOT)
# ---------------------------

def fig05_dataset_tree(dataset_root: Path, outdir: Path, max_depth=5):
    (outdir/"fig05_dataset_tree.txt").write_text(human_tree(dataset_root, max_depth=max_depth))
    dot_lines = ['digraph T {', 'node [shape=folder];', 'rankdir=LR;']
    nid = 0
    def nidgen():
        nonlocal nid; nid += 1; return f"n{nid}"
    def add_dir(d: Path, parent=None, depth=0):
        if depth>max_depth: return
        me = nidgen(); dot_lines.append(f'{me} [label="{d.name}"];')
        if parent: dot_lines.append(f"{parent} -> {me};")
        try:
            subs = [e for e in d.iterdir() if e.is_dir() and not e.name.startswith(".")]
        except Exception:
            subs = []
        for e in sorted(subs)[:20]:
            add_dir(e, me, depth+1)
    add_dir(dataset_root)
    dot_lines.append("}")
    save_or_dot("\n".join(dot_lines), outdir/"fig05_dataset_tree.png", outdir/"fig05_dataset_tree.dot")

# ---------------------------
# Fig. 6 – Throughput scaling
# ---------------------------

def load_attempts(state_root: Path):
    """Every finished attempt on record, one per evaluation that was started."""
    path = state_root/"completed_jobs.json"
    if not path.exists():
        raise NoData(f"there is no {path}")
    data = json.loads(path.read_text())
    return data["jobs"] if isinstance(data, dict) else data

def load_job_durations(state_root: Path):
    attempts = load_attempts(state_root)
    measured = [float(a["duration"]) for a in attempts if a.get("duration")]
    # In the July 2026 campaigns the completed jobs have no duration. The time from start to end can
    # hold a wait between two attempts, so it counts up to the longest duration that was measured.
    spans = [epoch(a["end_time"]) - epoch(a["start_time"]) for a in attempts
             if not a.get("duration") and epoch(a.get("end_time")) and epoch(a.get("start_time"))]
    return measured + [min(s, max(measured)) if measured else s for s in spans if s > 0]

def simulate_makespan(durations, workers):
    slots = [0.0]*workers
    for t in sorted(durations, reverse=True):
        i = min(range(workers), key=lambda k: slots[k])
        slots[i] += t
    return max(slots) if slots else 0.0

def fig06_throughput_scaling(state_root: Path, outdir: Path, worker_grid=(1,2,4,8,16)):
    durs = load_job_durations(state_root)
    if not durs:
        raise NoData("no attempt on record has a duration")
    xs, ys_pred = [], []
    for w in worker_grid:
        xs.append(w); ys_pred.append(simulate_makespan(durs, w)/3600.0)
    ideal = []
    if ys_pred:
        base = ys_pred[0]
        ideal = [base/max(1,w) for w in xs]
    plt.figure(figsize=(6,4))
    plt.plot(xs, ys_pred, marker="o", label="Predicted makespan")
    plt.plot(xs, ideal, linestyle="--", marker="x", label="Ideal linear")
    plt.xlabel("Workers (GPUs)"); plt.ylabel("Wall time (hours)")
    plt.title("Throughput scaling from job durations"); plt.legend(); plt.tight_layout()
    plt.savefig(outdir/"fig06_throughput_scaling.png", dpi=200); plt.close()

# ---------------------------
# Fig. 7 – Persistence savings
# ---------------------------

def server_start_seconds(state_root: Path, attempts):
    """How long each server took that came up for this campaign. carla_server_manager.py records
    every start, and the record outlives a `reset`."""
    record, end = queue_record(state_root/"job_queue.json"), float("inf")
    begin = record.created or (record.first_start or 0) - CLOCK_SLACK_SEC
    if record.last_end:
        end = record.last_end + CLOCK_SLACK_SEC
    # Attempts outside SLURM, and those before 2026-11-30, are on record without an allocation.
    allocations = {str(a.get("allocation_id") or "") for a in attempts}
    seconds = []
    for pool in (metrics_root(state_root)/"metrics"/"servers").glob("*/carla_pool.jsonl"):
        for line in pool.read_text(errors="ignore").splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if "" not in allocations and str(event.get("slurm_job_id")) not in allocations:
                continue
            if not begin <= (epoch(event.get("ts")) or 0) <= end:
                continue
            if event.get("event") == "boot" and event.get("listening") and event.get("ready_seconds"):
                seconds.append(float(event["ready_seconds"]))
    return seconds

def fig07_persistence_savings(state_root: Path, outdir: Path):
    attempts = load_attempts(state_root)
    n_jobs, starts = len(attempts), server_start_seconds(state_root, attempts)
    if not n_jobs or not starts:
        raise NoData("no attempt on record" if not n_jobs else "no server start on record (metrics/servers/)")
    # Compared with a server started for each evaluation. The starts that did happen are not saved.
    per_job = statistics.median(starts)
    jobs = np.arange(1, n_jobs+1)
    plt.figure(figsize=(6,4))
    plt.plot(jobs, np.maximum(0, jobs - len(starts))*per_job/60.0)
    plt.xlabel("Evaluations started"); plt.ylabel("Cumulative minutes saved")
    plt.title(f"Time saved via persistent CARLA servers\n({len(starts)} starts, median {per_job:.0f} s)")
    plt.grid(True, axis="y", linestyle=":")
    plt.tight_layout(); plt.savefig(outdir/"fig07_persistence_savings.png", dpi=200); plt.close()

# ---------------------------
# Fig. 8 – Coverage heatmap (FAST: parallel + cached)
# ---------------------------

def count_frames(route_dir: Path) -> int:
    """Images per camera of a job, loose and packed. (All cameras of an agent save the same frames.)
    tools/unpack_shards.py keeps the archives, so a loose image can be the copy of a packed one."""
    packed = [member.name for shard in shards(route_dir) for _, _, member in packed_images(shard)]
    count, names = Counter(name.partition("/")[0] for name in packed), set(packed)
    for folder in camera_folders(route_dir):
        with os.scandir(folder) as entries:     # no stat calls
            count[folder.name] += sum(e.name.lower().endswith(".png") and f"{folder.name}/{e.name}" not in names
                                      for e in entries)
    return max(count.values(), default=0)

def collect_route_dirs(dataset_root: Path, agents):
    work = []  # list of (agent, weather, map, route, route_dir, mtime)
    for agent in agents:
        aroot = dataset_root/agent
        if not aroot.exists(): continue
        for wdir in sorted(aroot.glob("weather_*")):
            if not wdir.is_dir(): continue
            w = wdir.name.replace("weather_","")
            for mdir in sorted(wdir.glob("map_*")):
                if not mdir.is_dir(): continue
                m = mdir.name
                for rdir in sorted(mdir.glob("routes_*")):
                    if not rdir.is_dir(): continue
                    data = camera_folders(rdir) + [p for p in [rdir/"shards"] if p.is_dir()]
                    if data:
                        work.append((agent,w,m,rdir.name,rdir,max(p.stat().st_mtime for p in data)))
    return work

def load_coverage_cache(cache_csv: Path):
    if not cache_csv or not cache_csv.exists():
        return {}
    df = pd.read_csv(cache_csv)
    # expected columns: agent,weather,map,route,mtime,frames
    key = lambda r: (r["agent"], str(r["weather"]), str(r["map"]), str(r["route"]))
    return { key(r): (float(r["mtime"]), int(r["frames"])) for _, r in df.iterrows() }

def save_coverage_cache(cache_csv: Path, rows):
    df = pd.DataFrame(rows, columns=["agent","weather","map","route","mtime","frames"])
    df.to_csv(cache_csv, index=False)

def fig08_coverage_heatmap(dataset_root: Path, outdir: Path, agents, io_threads=8,
                           coverage_cache: Path=None, rebuild_cache=False):
    work = collect_route_dirs(dataset_root, agents)
    if not work:
        raise NoData(f"no camera images under {dataset_root}")

    cache = {} if rebuild_cache else load_coverage_cache(coverage_cache) if coverage_cache else {}
    todo, kept = [], []
    for agent,w,m,route,route_dir,mt in work:
        k = (agent,w,m,route)
        if k in cache and abs(cache[k][0] - mt) < 1e-6:
            kept.append((agent,w,m,route,mt,cache[k][1]))
        else:
            todo.append((agent,w,m,route,route_dir,mt))

    log(f"Fig08: coverage scan — {len(work)} routes (reuse {len(kept)} cached, scan {len(todo)}).")
    results = list(kept)

    if todo:
        with ThreadPoolExecutor(max_workers=max(1, io_threads)) as ex:
            futs = {}
            for agent,w,m,route,route_dir,mt in todo:
                futs[ex.submit(count_frames, route_dir)] = (agent,w,m,route,mt)
            done = 0; last_print = time.time()
            for f in as_completed(futs):
                agent,w,m,route,mt = futs[f]
                try:
                    cnt = f.result()
                except (OSError, tarfile.TarError) as e:
                    log(f"Fig08: {agent}/weather_{w}/{m}/{route} left out, not readable: {e}")
                    continue
                results.append((agent,w,m,route,mt,cnt))
                done += 1
                now = time.time()
                if now - last_print > 2.0:
                    log(f"Fig08: scanned {done}/{len(todo)} routes...")
                    last_print = now

    # Save/refresh cache
    if coverage_cache:
        save_coverage_cache(coverage_cache, results)

    # Build pivot and plot
    df = pd.DataFrame(results, columns=["agent","weather","map","route","mtime","frames"])
    df["route_id"] = df["map"].astype(str) + "/" + df["route"].astype(str)
    pivot = df.pivot_table(index="route_id", columns="weather", values="frames", aggfunc="sum", fill_value=0)
    pivot = pivot[sorted(pivot.columns, key=weather_order)]

    plt.figure(figsize=(max(6, 0.3*len(pivot.columns)+4), max(6, 0.22*len(pivot.index)+3)))
    plt.imshow(pivot.values, aspect="auto")
    plt.xticks(range(len(pivot.columns)), pivot.columns, rotation=90)
    plt.yticks(range(len(pivot.index)), pivot.index)
    plt.colorbar(label="Frames captured")
    plt.title("Scenario coverage (route × weather) by frames")
    plt.tight_layout()
    plt.savefig(outdir/"fig08_scenario_coverage_heatmap.png", dpi=200)
    plt.close()

# ---------------------------
# Fig. 9 – Sensor mosaic
# ---------------------------

def first_images(route_dir: Path):
    """The first image of each camera of a job that can be read. A killed job can leave cut ones."""
    images = {}
    def keep(folder, source):
        try:
            images[folder] = Image.open(source).convert("RGB")
        except OSError as e:
            log(f"Fig09: skipped an image in {route_dir}: {e}")
        return folder in images
    for folder in camera_folders(route_dir):
        any(keep(folder.name, path) for path in sorted(folder.glob("*.png"))[:3])
    for shard in shards(route_dir)[:1]:         # holds frames of every camera
        try:
            for folder, tar, member in packed_images(shard):
                if folder not in images:
                    keep(folder, tar.extractfile(member))
        except (OSError, tarfile.TarError) as e:
            log(f"Fig09: {shard} is not readable to its end: {e}")
    return [images[folder] for folder in sorted(images)]

def fig09_sensor_mosaic(dataset_root: Path, outdir: Path, agent_choice=None):
    route_dirs = sorted(dataset_root.glob(f"{agent_choice or '[!.]*'}/weather_*/map_*/routes_*"))
    imgs = next(filter(None, map(first_images, route_dirs)), None)
    if not imgs:
        raise NoData(f"no camera images under {dataset_root/(agent_choice or '')}")
    h = max(im.size[1] for im in imgs); scaled=[]
    for im in imgs:
        w = int(im.size[0]*(h/im.size[1])); scaled.append(im.resize((w,h), Image.BILINEAR))
    total_w = sum(im.size[0] for im in scaled); canvas = Image.new("RGB", (total_w, h), (255,255,255))
    x=0
    for im in scaled:
        canvas.paste(im, (x,0)); x += im.size[0]
    canvas.save(outdir/"fig09_sensor_mosaic.png")

# ---------------------------
# Table 2 – Hardware config (LaTeX)
# ---------------------------

def table02_hardware_config(outdir: Path):
    rows = [
        {"Cluster":"pod10","GPU/Node":"8×A100 40GB","Nodes":"1","Driver":"535","CUDA":"12.2"},
        {"Cluster":"pod11","GPU/Node":"8×A100 40GB","Nodes":"1","Driver":"535","CUDA":"12.2"},
    ]
    df = pd.DataFrame(rows, columns=["Cluster","GPU/Node","Nodes","Driver","CUDA"])
    (outdir/"table02_hardware_config.tex").write_text(df.to_latex(index=False, escape=True, column_format="lcccc"))

# ---------------------------
# 3D topology – route×weather → score
# ---------------------------

def load_scores(scores_csv, state_root: Path):
    rows = []
    if scores_csv:
        df = pd.read_csv(scores_csv)
        if "status" in df:      # the 0 of a simulator crash is no driving score
            df = df[df["status"].map(is_driving_outcome)]
        # The harvest (tools/harvest_results.py) has them under these names
        df = df.rename(columns={old: new for old, new in (("town","map"),("route_file","route"),("score_composed","score"))
                                if old in df and new not in df})
        lower = {c.lower():c for c in df.columns}
        need = ["agent","weather","map","route","score"]
        for n in need:
            if n not in lower: raise ValueError(f"--scores missing column: {n}")
        df = df.rename(columns={lower[c]:c for c in need})
        rows = df.to_dict(orient="records")
    else:
        jobs = {}       # one attempt of each: the one that completed it, otherwise the last
        for j in load_attempts(state_root):
            job = j.get("id"), j["agent"], j["weather"], j["route"]
            if any(map(is_driving_outcome, j.get("route_statuses") or ["Completed"])) and j.get("score_composed") is not None \
                    and (j.get("status") == "completed" or jobs.get(job, {}).get("status") != "completed"):
                jobs[job] = j
        for j in jobs.values():
            rows.append({"agent": j["agent"], "weather": str(j["weather"]), "map": j.get("town") or "",
                         "route": j["route"], "score": float(j["score_composed"])})
    return pd.DataFrame(rows)

def topology_3d(scores_df: pd.DataFrame, outdir: Path, agent=None):
    if scores_df.empty:
        raise NoData("no scores: harvest the campaign and pass its per_route_results.csv with --scores")
    sdf = scores_df[scores_df["agent"]==agent] if agent else scores_df
    if sdf.empty: sdf = scores_df
    sdf = sdf.copy(); sdf["route_id"] = sdf["map"].astype(str) + "/" + sdf["route"].astype(str)
    piv = sdf.pivot_table(index="route_id", columns="weather", values="score", aggfunc="mean")
    piv = piv[sorted(piv.columns, key=weather_order)]
    routes = list(piv.index); weathers = list(piv.columns); Z = piv.values
    from mpl_toolkits.mplot3d import Axes3D  # noqa
    fig = plt.figure(figsize=(8,6)); ax = fig.add_subplot(111, projection='3d')
    _x = np.arange(len(weathers)); _y = np.arange(len(routes))
    _xx, _yy = np.meshgrid(_x, _y); x, y = _xx.ravel(), _yy.ravel(); tops = np.nan_to_num(Z.ravel())     # conditions without a score: no bar
    bottoms = np.zeros_like(tops); dx = np.ones_like(tops)*0.6; dy = np.ones_like(tops)*0.6
    ax.bar3d(x, y, bottoms, dx, dy, tops)
    ax.set_xlabel("Weather"); ax.set_ylabel("Route (map/route)"); ax.set_zlabel("Driving score")
    ax.set_xticks(_x); ax.set_xticklabels(weathers, rotation=90); ax.set_yticks(_y); ax.set_yticklabels(routes)
    plt.tight_layout(); plt.savefig(outdir/"topology_3d_route_weather_score.png", dpi=200); plt.close(fig)

# ---------------------------
# Main driver with selectors
# ---------------------------

FIGS = {
    "1":"teaser","teaser":"teaser",
    "2":"sequence","sequence":"sequence",
    "3":"lifecycle","lifecycle":"lifecycle",
    "4":"container","container":"container",
    "5":"dataset","dataset":"dataset",
    "6":"throughput","throughput":"throughput",
    "7":"persistence","persistence":"persistence",
    "8":"coverage","coverage":"coverage",
    "9":"mosaic","mosaic":"mosaic",
    "table2":"table2","hardware":"table2",
    "topology":"topology",
}

def main():
    ap = argparse.ArgumentParser(description="Generate HPC-CARLA paper figures (fast + cached)")
    ap.add_argument("--state-root", type=lambda path: Path(directory(path)), required=True, help="Path to collection_state/")
    ap.add_argument("--dataset-root", type=lambda path: Path(directory(path)), required=True, help="Path to dataset/")
    ap.add_argument("--outdir", type=Path, default=Path("paper_figures"))
    ap.add_argument("--agents", nargs="*", default=[], help="Agent subfolders (default: all under dataset/)")
    ap.add_argument("--scores", type=file, default=None,
                    help="CSV with the scores for the topology map: per_route_results.csv of tools/harvest_results.py, "
                         "or columns agent,weather,map,route,score (default: the job scores in completed_jobs.json, "
                         "in which a route counts as 0 if the simulator crashed)")
    ap.add_argument("--agent-for-mosaic", default=None)
    ap.add_argument("--max-tree-depth", type=int, default=5)
    ap.add_argument("--workers", nargs="*", type=int, default=[1,2,4,8,16])
    ap.add_argument("--io-threads", type=int, default=8, help="Parallelism for coverage scan")
    ap.add_argument("--coverage-cache", type=Path, default=Path("coverage_cache.csv"))
    ap.add_argument("--rebuild-coverage-cache", action="store_true")
    ap.add_argument("--skip-coverage", action="store_true", help="Skip Fig.8")
    ap.add_argument("--only", nargs="*", default=[], choices=list(FIGS), metavar="FIGURE",
                    help="Generate only these (IDs or names). Ex: --only 6 7 topology")
    ap.add_argument("--force", action="store_true", help="Ignore .done markers and regenerate")
    args = ap.parse_args()

    outdir = args.outdir; ensure_outdir(outdir)

    # discover agents
    agents = args.agents or [d.name for d in args.dataset_root.iterdir() if d.is_dir() and not d.name.startswith(".")]

    # Selection
    selected = set(FIGS[x] for x in args.only) or set(FIGS.values())
    not_drawn = []

    def run_once(key, fn):
        if not args.force and done_marker(outdir, key):
            log(f"Skip {key} (already done).")
            return
        log(f"Start {key} …")
        try:
            fn()
        except NoData as reason:
            log(f"Not drawn: {key}, {reason}.")
            not_drawn.append(key)
            return
        save_marker(outdir, key)
        log(f"Done {key}.")

    # Fig 1
    if "teaser" in selected:
        run_once("fig01_teaser", lambda: fig01_system_teaser(outdir))
    # Fig 2
    if "sequence" in selected:
        run_once("fig02_sequence", lambda: fig02_sequence(outdir))
    # Fig 3
    if "lifecycle" in selected:
        run_once("fig03_lifecycle", lambda: fig03_lifecycle(outdir))
    # Fig 4
    if "container" in selected:
        run_once("fig04_container", lambda: fig04_container_card(outdir))
    # Fig 5
    if "dataset" in selected:
        run_once("fig05_dataset_tree", lambda: fig05_dataset_tree(args.dataset_root, outdir, max_depth=args.max_tree_depth))
    # Fig 6
    if "throughput" in selected:
        run_once("fig06_throughput", lambda: fig06_throughput_scaling(args.state_root, outdir, worker_grid=tuple(args.workers)))
    # Fig 7
    if "persistence" in selected:
        run_once("fig07_persistence", lambda: fig07_persistence_savings(args.state_root, outdir))
    # Fig 8 (heavy)
    if "coverage" in selected and not args.skip_coverage:
        run_once("fig08_coverage", lambda: fig08_coverage_heatmap(
            args.dataset_root, outdir, agents,
            io_threads=args.io_threads,
            coverage_cache=args.coverage_cache,
            rebuild_cache=args.rebuild_coverage_cache))
    elif "coverage" in selected and args.skip_coverage:
        log("Skip fig08_coverage (per --skip-coverage).")
    # Fig 9
    if "mosaic" in selected:
        run_once("fig09_mosaic", lambda: fig09_sensor_mosaic(args.dataset_root, outdir, agent_choice=args.agent_for_mosaic))
    # Table 2
    if "table2" in selected:
        run_once("table02_hardware", lambda: table02_hardware_config(outdir))
    # Topology
    if "topology" in selected:
        def _run_topology():
            scores_df = load_scores(args.scores, args.state_root)
            topology_3d(scores_df, outdir)
        run_once("topology_3d", _run_topology)

    if not_drawn:
        log(f"Without data: {', '.join(not_drawn)}. The others -> {outdir}")
        sys.exit(1)
    log(f"All selected figures done -> {outdir}")

if __name__ == "__main__":
    main()
