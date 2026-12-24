#!/usr/bin/env python3
"""
Topology map (3D surface) of driving score vs. weather and route.

- Scans: <DATASET_ROOT>/<agent>/weather_*/map_*/routes_*_*/results.json
- Extracts: agent, weather id, town, route variant (long/short/tiny), mean composed driving score
- Outputs:
    1) CSV of all found scores
    2) One or more 3D surface PNGs (per agent x town)
Usage:
    python topo_map.py \
        --dataset-root /path/to/dataset \
        --outdir /path/to/out \
        --agent interfuser --town town01
"""

import argparse
import json
import os
import re
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (needed for 3D)
import matplotlib.pyplot as plt

from tools.classify_outcomes import is_driving_outcome

ROUTE_RE = re.compile(r"routes_(town(\d+))_(long|short|tiny)", re.IGNORECASE)

def job_score(results_path: Path) -> Optional[float]:
    """The mean composed driving score of the routes that a job drove. The 0 of a simulator crash is no driving score."""
    try:
        records = json.loads(results_path.read_text(encoding="utf-8"))["_checkpoint"]["records"]
        scores = [r["scores"]["score_composed"] for r in records if is_driving_outcome(r["status"])]
        return float(np.mean(scores)) if scores else None
    except (OSError, ValueError, KeyError, TypeError):
        return None

def parse_weather_id(s: str) -> Optional[int]:
    m = re.search(r"weather_(\d+)", s, re.IGNORECASE)
    return int(m.group(1)) if m else None

def parse_map_id(s: str) -> Optional[int]:
    m = re.search(r"map_(\d+)", s, re.IGNORECASE)
    return int(m.group(1)) if m else None

def parse_route_bits(route_dirname: str) -> Tuple[Optional[str], Optional[int], Optional[str]]:
    """
    Returns (town_name like 'town01', town_id int, variant in {long,short,tiny})
    """
    m = ROUTE_RE.search(route_dirname)
    if not m:
        return None, None, None
    town_id_str, variant = m.group(2), m.group(3)
    town_name = f"town{int(town_id_str):02d}"
    return town_name, int(town_id_str), variant

def walk_results(dataset_root: Path) -> pd.DataFrame:
    """
    Find all results.json files and extract rows: agent, weather_id, map_id, town, variant, route_dir, score
    Expected path pattern:
        <root>/<agent>/weather_<id>/map_<id>/<routes_*_*>/results.json
    """
    rows = []
    for dirpath, dirnames, filenames in os.walk(dataset_root):
        if ".previous_attempts" in dirnames:
            dirnames.remove(".previous_attempts")
        if "results.json" not in filenames:
            continue
        route_dir = Path(dirpath)
        try:
            rel = route_dir.relative_to(dataset_root)
        except Exception:
            continue
        parts = rel.parts
        # Expect at least: agent, weather_*, map_*, routes_*
        if len(parts) < 4:
            continue
        agent, weather_str, map_str, route_str = parts[0], parts[1], parts[2], parts[3]
        weather_id = parse_weather_id(weather_str)
        map_id = parse_map_id(map_str)
        town_name, town_id, variant = parse_route_bits(route_str)

        results_path = route_dir / "results.json"
        score = job_score(results_path)

        rows.append(
            dict(
                agent=agent,
                weather_id=weather_id,
                map_id=map_id,
                town=town_name,
                town_id=town_id,
                variant=variant,
                route=route_str,
                score=score,
                results_path=str(results_path),
            )
        )
    df = pd.DataFrame(rows)
    # Drop rows with no parsed essentials
    if not df.empty:
        df = df.dropna(subset=["weather_id", "town_id", "score"])
    return df

def plot_surface(df: pd.DataFrame, out_png: Path, title: str):
    """
    Build a surface where X=route index (ordered by route name), Y=weather id, Z=score.
    """
    routes = sorted(df["route"].unique())
    weathers = sorted(df["weather_id"].unique())

    r_index = {r: i for i, r in enumerate(routes)}
    w_index = {w: i for i, w in enumerate(weathers)}

    Z = np.full((len(weathers), len(routes)), np.nan, dtype=float)
    for _, row in df.iterrows():
        ri = r_index[row["route"]]
        wi = w_index[row["weather_id"]]
        Z[wi, ri] = row["score"]

    X, Y = np.meshgrid(np.arange(len(routes)), np.arange(len(weathers)))

    fig = plt.figure(figsize=(14, 8))
    ax = fig.add_subplot(111, projection="3d")
    # Surface; missing values will appear as gaps
    ax.plot_surface(X, Y, Z, linewidth=0.5, antialiased=True)
    ax.set_xticks(np.arange(len(routes)))
    ax.set_xticklabels(routes, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(weathers)))
    ax.set_yticklabels([str(w) for w in weathers])
    ax.set_xlabel("Route")
    ax.set_ylabel("Weather ID")
    ax.set_zlabel("Driving Score")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--agent", type=str, default=None,
                    help="Filter to a single agent (e.g., 'interfuser', 'lav', 'tcp').")
    ap.add_argument("--town", type=str, default=None,
                    help="Filter to a single town (e.g., 'town01').")
    ap.add_argument("--min-runs", type=int, default=1,
                    help="Keep (agent,town) groups with at least this many rows.")
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)

    df = walk_results(args.dataset_root)
    if df.empty:
        raise SystemExit(f"No results.json files with usable scores were found under {args.dataset_root}.")

    # Optional filters
    if args.agent:
        df = df[df["agent"].str.lower() == args.agent.lower()]
    if args.town:
        df = df[df["town"].str.lower() == args.town.lower()]
    if df.empty:
        raise SystemExit(f"No scores of {args.agent or 'any agent'} in {args.town or 'any town'}; nothing was written.")

    # Save the raw table of scores
    csv_path = args.outdir / "topology_scores.csv"
    df.to_csv(csv_path, index=False)

    # Build a surface per (agent, town) group
    grp = df.groupby(["agent", "town"])
    drawn = []
    for (agent, town), sub in grp:
        if len(sub) < args.min_runs:
            continue
        title = f"Topology: score vs weather/route — {agent} · {town}"
        out_png = args.outdir / f"topology_{agent}_{town}.png"
        plot_surface(sub, out_png, title=title)
        drawn.append(out_png)

    if not drawn:
        # As a fallback, aggregate across towns per agent (use route names as-is)
        for agent, sub in df.groupby("agent"):
            if len(sub) < args.min_runs:
                continue
            title = f"Topology: score vs weather/route — {agent} (all towns)"
            out_png = args.outdir / f"topology_{agent}_alltowns.png"
            plot_surface(sub, out_png, title=title)
            drawn.append(out_png)

    print(f"[OK] Wrote: {csv_path}")
    for p in drawn:
        print(f"[OK] Wrote: {p}")

if __name__ == "__main__":
    main()
