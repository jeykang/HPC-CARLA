#!/usr/bin/env python3
"""Validate that the scheduler's difficulty score predicts real agent performance.

The continuous-collection scheduler ranks pending jobs HARDEST-first by an
agent-independent *difficulty score* (route geometry + scenario density +
weather), so a later `prune` step can drop the easier same-route variants as
redundant — on the assumption that an agent which clears a hard condition also
clears the easy one. That assumption only holds if difficulty actually
*anti-correlates* with agent performance. This tool measures that correlation
(Spearman + Pearson, per-agent and pooled, with permutation p-values and a
per-component breakdown) so the result can go in the paper.

Expected result: a NEGATIVE correlation (harder condition -> lower driving
score). A near-zero or positive correlation would undermine the prune step.

Runs anywhere: stdlib only. matplotlib is OPTIONAL and guarded, so the tool
degrades gracefully on a bare login node.

Usage:
  python3 tools/difficulty_validation.py [--project-root .] [--state-root collection_state]
                                         [--routes-dir DIR] [--scenarios-dir DIR]
                                         [--outdir paper_artifacts] [--no-write]

"""
import argparse
import csv
import json
import math
import os
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from given_paths import directory  # noqa: E402
from route_difficulty import DifficultyModel  # noqa: E402
from classify_outcomes import is_driving_outcome  # noqa: E402

# ---- optional plotting (guarded) --------------------------------------------
try:
    import matplotlib
    matplotlib.use("Agg")  # headless
    import matplotlib.pyplot as _plt
    HAVE_MPL = True
except Exception:
    HAVE_MPL = False



# Data loading — union completed_jobs.json + completed jobs in job_queue.json,
# deduped by job id (both files carry the same completed records today).
# =============================================================================
def _load_jobs(path):
    try:
        with open(path) as f:
            data = json.load(f)
    except Exception:
        return []
    jobs = data.get("jobs", data) if isinstance(data, dict) else data
    return jobs if isinstance(jobs, list) else []


def _has_score(job):
    return isinstance(job.get("score_composed"), (int, float)) and not _isnan(job["score_composed"])


def _isnan(x):
    try:
        return math.isnan(x)
    except Exception:
        return False


def load_completed(state_root):
    """Union both sources, keep status=='completed', dedupe by id.

    On duplicate id, prefer the record that actually carries a numeric
    score_composed (so a bare queue stub never shadows a scored completion).
    """
    completed_file = os.path.join(state_root, "completed_jobs.json")
    queue_file = os.path.join(state_root, "job_queue.json")

    by_id = {}
    for src in (completed_file, queue_file):
        for job in _load_jobs(src):
            if job.get("status") != "completed":
                continue
            jid = job.get("id")
            key = jid if jid is not None else id(job)
            if key not in by_id:
                by_id[key] = job
            elif not _has_score(by_id[key]) and _has_score(job):
                by_id[key] = job
    return list(by_id.values())


def _to_float(x):
    """Parse a CSV cell to float, or None (empty / non-numeric)."""
    try:
        if x is None or x == "":
            return None
        return float(x)
    except (TypeError, ValueError):
        return None


def load_per_route(csv_path, count_crashes=False, stats=None):
    """Load a harvested per-route CSV (tools/harvest_results.py output) as
    job-like dicts, so build_records() computes difficulty-vs-performance at
    PER-ROUTE granularity — one data point per route eval — instead of one
    point per completed FILE. This yields far more points: on the current data
    the harvester recovers ~200 route-evals (most from queue-'failed' jobs)
    versus only a handful of completed file-level jobs.

    The harvested CSV has one row per route eval; we map its columns onto the
    same shape build_records() consumes. Crucially 'route_file' -> 'route',
    because the DifficultyModel keys route/scenario difficulty off the route XML
    filename — so every route eval within a file shares that file's difficulty,
    paired here with its own per-route score_composed. Rows without a numeric
    score_composed are dropped downstream by _has_score(). Returns [] on any
    read problem (mirrors load_completed's graceful failure).

    Route records that are not driving outcomes — simulator crashes, agent
    code/config errors — are skipped: their score of 0 reflects the
    infrastructure, not how the agent drove under that difficulty. Pass
    count_crashes=True to keep them (the pre-fix behaviour). A CSV with no
    `status` column is not filtered. `stats`, if given, receives
    stats["excluded_non_driving"].
    """
    jobs = []
    excluded = 0
    try:
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            filter_status = (not count_crashes) and "status" in (reader.fieldnames or [])
            for row in reader:
                if filter_status and not is_driving_outcome(row.get("status")):
                    excluded += 1
                    continue
                weather = row.get("weather")
                try:
                    weather = int(weather)
                except (TypeError, ValueError):
                    pass
                jobs.append({
                    # composite id keeps each route eval distinct in the appendix
                    "id": f"{row.get('agent', '')}|{row.get('route_file', '')}"
                          f"|w{row.get('weather', '')}|{row.get('route_id', '')}",
                    "agent": row.get("agent", "unknown"),
                    "route": row.get("route_file", ""),
                    "route_id": row.get("route_id", ""),
                    "town": row.get("town", ""),
                    "weather": weather,
                    "score_composed": _to_float(row.get("score_composed")),
                    "score_route": _to_float(row.get("score_route")),
                })
    except Exception:
        return []
    if stats is not None:
        stats["excluded_non_driving"] = excluded
    return jobs


# =============================================================================
# Correlation statistics — pure-Python Spearman/Pearson.
# Both return None (never raise) on degenerate input.
# =============================================================================
def _mean(xs):
    return sum(xs) / len(xs)


def _rankdata(vals):
    """Average (fractional) ranks, 1-based, ties share the mean of their ranks."""
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    ranks = [0.0] * len(vals)
    i, n = 0, len(vals)
    while i < n:
        j = i
        while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0  # mean of 1-based ranks i+1..j+1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def _pearson_r(xs, ys):
    """Pearson r, or None if n<2 or either variable has zero variance."""
    n = len(xs)
    if n < 2:
        return None
    mx, my = _mean(xs), _mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0.0 or syy <= 0.0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    r = sxy / math.sqrt(sxx * syy)
    return max(-1.0, min(1.0, r))


def _within(values, groups):
    """Each value less the mean of its group; exactly 0 in a group whose values are all the same."""
    first, total, count = {}, {}, {}
    for value, group in zip(values, groups):
        total[group] = total.get(group, 0.0) + value - first.setdefault(group, value)
        count[group] = count.get(group, 0) + 1
    return [value - first[group] - total[group] / count[group] for value, group in zip(values, groups)]


# ---- p-values: deal the difficulties out anew -----------------------------
# All routes of a route file share its route and scenario difficulty, all routes in one weather its
# weather difficulty, and each file (each town above all) and weather also has a failure rate of its own.
# The usual p-value takes every route for an independent observation, so it calls the chance pattern of a
# few dozen files significant: with rates that differ between towns but not with difficulty, p was below
# 0.05 in 40 to 80 of 100 simulated campaigns of the July 2026 size. Here the difficulties are dealt out
# among the files and among the weathers; p is the share of the deals that correlate at least as strongly.
#
# A campaign does not drive the same routes in every weather, because jobs are cut off or still pending.
# The weather part is therefore compared within each agent and route. Over all of them, its p was below 0.05
# in 15 to 25 of 100 simulated campaigns without an effect of the weather, and in every one of 200 in which
# the results of July 2026 had been dealt out anew among the weathers of each route.
DEALS = 999
SAME_ROUTE = ("agent", "route", "route_id")


def _cell_ranks(xs, counts):
    """The rank each cell's observations share, for a value per cell and the cells' sizes."""
    ranks, below, position = [0.0] * len(xs), 0, 0
    order = sorted(range(len(xs)), key=xs.__getitem__)
    while position < len(order):
        tied = position
        while tied < len(order) and xs[order[tied]] == xs[order[position]]:
            tied += 1
        size = sum(counts[cell] for cell in order[position:tied])
        for cell in order[position:tied]:
            ranks[cell] = below + (size + 1) / 2.0
        below, position = below + size, tied
    return ranks


def _p_values(recs, parts, groups, ranks, scores):
    """(p of Spearman, p of Pearson) for the sum of the difficulty components `parts` against the
    score. ranks and scores are those of the records, less the means of their groups."""
    # A file has one part of the difficulty, a weather the other: {file: difficulty}, {weather: difficulty}.
    of_file, of_weather = [p for p in parts if p != "d_weather"], [p for p in parts if p == "d_weather"]
    axes = [(axis, ps) for axis, ps in (("route", of_file), ("weather", of_weather)) if ps]
    difficulty = [{r[axis]: sum(r[part] for part in ps) for r in recs} for axis, ps in axes]
    cells, contents = {}, {}         # the records of one difficulty; how many records of a group are in which cell
    for r, group, rank, score in zip(recs, groups, ranks, scores):
        key = tuple(r[axis] for axis, _ps in axes)
        cell = cells.setdefault(key, [len(cells), 0, 0.0, 0.0])
        for i, value in enumerate((1, rank, score), 1):
            cell[i] += value
        content = contents.setdefault(group, Counter())
        content[cell[0]] += 1
    _numbers, counts, rank_sums, score_sums = zip(*cells.values())
    # Many groups have the same content: a job drives all routes of its file in one weather.
    alike = [(times / sum(n for _cell, n in content), content)
             for content, times in Counter(tuple(sorted(c.items())) for c in contents.values()).items()]

    def strength(xs, sums):
        """Proportional to the correlation within the groups."""
        squares = sum(n * x * x for x, n in zip(xs, counts))
        spread = squares - sum(weight * sum(n * xs[cell] for cell, n in content) ** 2 for weight, content in alike)
        return abs(sum(x * s for x, s in zip(xs, sums))) / math.sqrt(spread) if spread > 1e-9 * squares else 0.0

    def strengths(dealt):
        xs = [round(sum(of[value] for of, value in zip(dealt, cell)), 9) for cell in cells]
        return strength(_cell_ranks(xs, counts), rank_sums), strength(xs, score_sums)

    actual, at_least = strengths(difficulty), [1, 1]
    dealer = random.Random(0)
    for _ in range(DEALS):
        dealt = [dict(zip(of, dealer.sample(list(of.values()), len(of)))) for of in difficulty]
        for i, found in enumerate(strengths(dealt)):
            at_least[i] += found >= actual[i] * (1 - 1e-9)
    return tuple(count / (DEALS + 1) for count in at_least)


def correlate(recs, parts, same=()):
    """n and (r, p) of Spearman and Pearson, for the sum of the difficulty components `parts` against
    the score, with a note on how much that difficulty varies. Records are compared only with those that
    have the same values in the fields `same`. r and p are None where nothing varies."""
    xs = [round(sum(r[part] for part in parts), 9) for r in recs]     # equal ones can differ in the last digit
    ys = [r["score_composed"] for r in recs]
    groups = [tuple(r.get(field) for field in same) for r in recs]
    ranks, scores = _within(_rankdata(ys), groups), _within(ys, groups)
    coefficients = _pearson_r(_within(_rankdata(xs), groups), ranks), _pearson_r(_within(xs, groups), scores)
    ps = _p_values(recs, parts, groups, ranks, scores) if None not in coefficients else (None, None)
    constant, low, detail = variation_note(xs)
    return {"n": len(recs), "spearman": (coefficients[0], ps[0]), "pearson": (coefficients[1], ps[1]),
            "x_constant": constant, "x_low_var": low, "x_detail": detail}


# =============================================================================
# Variation / small-n guards
# =============================================================================
def _pstdev(xs):
    if len(xs) < 1:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def variation_note(xs):
    """Classify the variation in a difficulty vector.

    Returns (is_constant, is_low, detail_str). 'is_constant' means the
    correlation is mathematically undefined (zero variance).
    """
    if not xs:
        return True, True, "no data"
    distinct = sorted(set(round(x, 9) for x in xs))
    sd = _pstdev(xs)
    m = _mean(xs)
    cov = (sd / abs(m)) if m else float("inf")
    if len(distinct) <= 1:
        return True, True, "constant (zero variance)"
    is_low = len(distinct) < 3 or cov < 0.05
    detail = f"{len(distinct)} distinct values, stdev={sd:.4f}, CoV={cov:.3f}"
    return False, is_low, detail


# =============================================================================
# Analysis
# =============================================================================
def build_records(jobs, model):
    """Attach difficulty + components to each scored completed job."""
    recs = []
    for j in jobs:
        if not _has_score(j):
            continue
        comp = model.components(j)
        recs.append({
            "id": j.get("id"),
            "agent": j.get("agent", "unknown"),
            "route": j.get("route", ""),
            "route_id": j.get("route_id"),
            "town": j.get("town", ""),
            "weather": j.get("weather"),
            "score_composed": float(j["score_composed"]),
            "score_route": j.get("score_route"),
            "difficulty": comp["route"] + comp["scenario"] + comp["weather"],
            "d_route": comp["route"],
            "d_scenario": comp["scenario"],
            "d_weather": comp["weather"],
        })
    return recs


def analyze(recs):
    """Difficulty against score, pooled and per agent, and each component of the difficulty, pooled;
    the weather also per agent."""
    total = ("d_route", "d_scenario", "d_weather")
    result = {"n_scored": len(recs), "per_agent": {}, "weather_per_agent": {}, "pooled": correlate(recs, total)}
    for agent in sorted(set(r["agent"] for r in recs)):
        mine = [r for r in recs if r["agent"] == agent]
        result["per_agent"][agent] = correlate(mine, total)
        result["weather_per_agent"][agent] = correlate(mine, ("d_weather",), SAME_ROUTE)
    result["components"] = {part[2:]: correlate(recs, (part,), SAME_ROUTE if part == "d_weather" else ())
                            for part in total}
    result["components"]["total"] = result["pooled"]
    return result


# =============================================================================
# Rendering
# =============================================================================
def _fmt_r(v):
    return " n/a " if v is None else f"{v:+.3f}"


def _fmt_p(v):
    return " n/a " if v is None else f"{v:.3f}"


def _corr_row(label, n, sp, pe, note):
    # sp / pe are (r, p)
    return (f"| {label} | {n} | {_fmt_r(sp[0])} | {_fmt_p(sp[1])} | "
            f"{_fmt_r(pe[0])} | {_fmt_p(pe[1])} | {note} |")


def render_markdown(recs, result, plot_path,
                    granularity="completed file-level job", n_excluded=0):
    L = []
    A = L.append
    A("# Difficulty vs. Performance Validation")
    A("")
    A("Does the scheduler's **difficulty score** predict actual agent "
      "performance? The prune step assumes it does (an agent clearing a hard "
      "condition clears the easy one), so difficulty should **anti-correlate** "
      "with `score_composed` (the 0-100 leaderboard driving score). "
      "**Expected sign: NEGATIVE** (harder -> lower score).")
    A("")
    A(f"- Analysis unit: **{granularity}**")
    A(f"- Scored records analysed: **{result['n_scored']}**")
    if n_excluded:
        A(f"- Excluded as not driving outcomes (simulator crash / agent error): "
          f"**{n_excluded}** (`--count-crashes-as-failures` keeps them)")
    A("- p-values: two-sided, from shuffling the difficulties among the route files and among the "
      f"weathers ({DEALS} times, so the smallest possible is {1 / (DEALS + 1):.3f}). The routes of one "
      "file are not independent observations. Nor are the agents, which drove the same files: the "
      "same sign for all of them is not a separate confirmation from each.")
    A("")

    # ---- pooled + per-agent difficulty vs score ----
    A("## Difficulty vs. score_composed")
    A("")
    A("| scope | n | Spearman r | Spearman p | Pearson r | Pearson p | difficulty variation |")
    A("|---|--:|--:|--:|--:|--:|---|")
    p = result["pooled"]
    A(_corr_row("**pooled (all agents)**", p["n"], p["spearman"], p["pearson"], p["x_detail"]))
    for a in sorted(result["per_agent"]):
        s = result["per_agent"][a]
        A(_corr_row(a, s["n"], s["spearman"], s["pearson"], s["x_detail"]))
    A("")

    # ---- component breakdown ----
    A("## Which component drives the signal? (pooled, vs score_composed)")
    A("")
    A("| component | n | Spearman r | Spearman p | Pearson r | Pearson p | variation |")
    A("|---|--:|--:|--:|--:|--:|---|")
    for label in ("route", "scenario", "weather", "total"):
        c = result["components"][label]
        A(_corr_row(label, c["n"], c["spearman"], c["pearson"], c["x_detail"]))
    A("")
    A("The weather row compares only the results of one agent on one route with each other, since not every "
      "route is driven in every weather. For each agent:")
    A("")
    A("| weather, same route | n | Spearman r | Spearman p | Pearson r | Pearson p | variation |")
    A("|---|--:|--:|--:|--:|--:|---|")
    for a, s in sorted(result["weather_per_agent"].items()):
        A(_corr_row(a, s["n"], s["spearman"], s["pearson"], s["x_detail"]))
    A("")

    # ---- interpretation ----
    pooled_sp, pooled_p = p["spearman"]
    A("## Interpretation")
    A("")
    if pooled_sp is None:
        A("- Pooled Spearman is **undefined** — the difficulty values have no "
          "usable variation across the scored jobs, so no monotonic "
          "relationship can be measured.")
    else:
        if pooled_p >= 0.05:
            direction = "not distinguishable from chance — does NOT support the prune assumption"
        elif pooled_sp < 0:
            direction = "NEGATIVE (harder -> worse) — consistent with the prune assumption"
        else:
            direction = "POSITIVE (harder -> better) — contradicts the prune assumption"
        A(f"- Pooled Spearman r = **{pooled_sp:+.3f}** (p = {_fmt_p(pooled_p)}): {direction}.")
    A("")

    # ---- caveats / small-n handling ----
    caveats = []
    if result["n_scored"] < 10:
        caveats.append(
            f"Pooled n = {result['n_scored']} (< 10): far too few completions "
            f"for a significant estimate.")
    if p["x_low_var"]:
        caveats.append(
            f"Pooled difficulty has near-zero variation ({p['x_detail']}): the "
            f"correlation is dominated by a handful of distinct route/weather "
            f"conditions and is not yet meaningful.")
    wc = result["components"]["weather"]
    if wc["x_constant"]:
        caveats.append(
            "Weather-difficulty is **constant** across all scored jobs (early "
            "data is all weather=20 -> fixed 5.5), so weather-vs-score is "
            "undefined; only route/scenario components vary. This resolves as "
            "collection samples more weather presets.")
    small_agents = [a for a, s in result["per_agent"].items() if s["n"] < 10]
    if small_agents:
        caveats.append(
            "Per-agent n < 10 for: " + ", ".join(
                f"{a} (n={result['per_agent'][a]['n']})" for a in sorted(small_agents)
            ) + " — per-agent r/p are not interpretable yet.")

    if caveats:
        A("## Caveats — insufficient variation / data for significance")
        A("")
        A("> **Re-run this tool as collection grows.** The numbers above are "
          "recorded for provenance but should not be cited until these clear:")
        A("")
        for c in caveats:
            A(f"- {c}")
        A("")

    # ---- per-record appendix (small n -> show every point) ----
    if len(recs) <= 40:
        A("## Scored jobs used (appendix)")
        A("")
        A("| id | agent | route | weather | difficulty | route | scenario | weather | score_composed |")
        A("|--:|---|---|--:|--:|--:|--:|--:|--:|")
        for r in sorted(recs, key=lambda r: (r["agent"], r["route"])):
            A(f"| {r['id']} | {r['agent']} | {r['route']} | {r['weather']} | "
              f"{r['difficulty']:.4f} | {r['d_route']:.4f} | {r['d_scenario']:.4f} | "
              f"{r['d_weather']:.4f} | {r['score_composed']:.4f} |")
        A("")

    if plot_path:
        A(f"Scatter plot written to `{plot_path}`.")
    elif not HAVE_MPL:
        A("_matplotlib not available — scatter plot skipped._")
    A("")
    return "\n".join(L)


def make_scatter(recs, result, out_png):
    """Scatter: difficulty (x) vs score_composed (y), colour per agent, pooled
    trend line. Returns the path written, or None on any failure / no matplotlib."""
    if not HAVE_MPL or not recs:
        return None
    try:
        fig, ax = _plt.subplots(figsize=(7, 5))
        agents = sorted(set(r["agent"] for r in recs))
        cmap = _plt.get_cmap("tab10")
        markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
        for i, a in enumerate(agents):
            sub = [r for r in recs if r["agent"] == a]
            ax.scatter([r["difficulty"] for r in sub],
                       [r["score_composed"] for r in sub],
                       color=cmap(i % 10), marker=markers[i % len(markers)],
                       s=70, edgecolor="black", linewidth=0.4, label=a, zorder=3)
        # pooled least-squares trend line (only if x has variance)
        xs = [r["difficulty"] for r in recs]
        ys = [r["score_composed"] for r in recs]
        if _pstdev(xs) > 0 and len(xs) >= 2:
            mx, my = _mean(xs), _mean(ys)
            sxx = sum((x - mx) ** 2 for x in xs)
            b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
            a0 = my - b * mx
            xr = [min(xs), max(xs)]
            ax.plot(xr, [a0 + b * x for x in xr], "--", color="gray",
                    linewidth=1.5, zorder=2, label="pooled trend")
        sp = result["pooled"]["spearman"][0]
        sub = "" if sp is None else f"  (pooled Spearman r={sp:+.3f})"
        ax.set_xlabel("scheduler difficulty score")
        ax.set_ylabel("score_composed (leaderboard driving score)")
        ax.set_title("Difficulty vs. agent performance" + sub)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="best")
        fig.tight_layout()
        os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
        fig.savefig(out_png, dpi=130)
        _plt.close(fig)
        return out_png
    except Exception as e:
        sys.stderr.write(f"[warn] scatter plot failed: {e}\n")
        return None


# =============================================================================
def main(argv):
    ap = argparse.ArgumentParser(
        description="Validate difficulty-score vs agent-performance correlation.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-root", type=directory, default=os.environ.get("PROJECT_ROOT"),
                    help="checkout of the campaign (default: $PROJECT_ROOT, or the one that this tool is in)")
    ap.add_argument("--state-root", default=None,
                    help="collection_state dir (default: $STATE_DIR, <project-root>/collection_state if a "
                         "project root is given, or ./collection_state)")
    ap.add_argument("--routes-dir", type=directory, default=None,
                    help="default: <project-root>/leaderboard/data/training_routes")
    ap.add_argument("--scenarios-dir", type=directory, default=None,
                    help="default: <project-root>/leaderboard/data/scenarios")
    ap.add_argument("--outdir", default="paper_artifacts",
                    help="where to write the .md report / .png (default paper_artifacts)")
    ap.add_argument("--per-route", default=None, metavar="CSV",
                    help="harvested per-route CSV (tools/harvest_results.py output). "
                         "When given, compute difficulty-vs-performance at PER-ROUTE "
                         "granularity (one point per route eval, far more data) from "
                         "this file instead of the default per-file completed jobs.")
    ap.add_argument("--count-crashes-as-failures", action="store_true",
                    help="with --per-route: keep simulator-crash / agent-error records "
                         "(score 0) in the correlation, as before they were excluded")
    ap.add_argument("--no-write", action="store_true",
                    help="print the report only; do not write files")
    args = ap.parse_args(argv)

    state_root = args.state_root or os.environ.get("STATE_DIR") or os.path.join(args.project_root or "", "collection_state")
    data = Path(args.project_root or Path(__file__).resolve().parents[1]) / "leaderboard/data"
    routes_dir = args.routes_dir or str(data / "training_routes")
    scenarios_dir = args.scenarios_dir or str(data / "scenarios")

    model = DifficultyModel(routes_dir, scenarios_dir)
    # Default: one point per completed FILE-level job. With --per-route: one
    # point per harvested route eval (far more data, incl. queue-'failed' jobs).
    stats = {}
    if args.per_route:
        jobs = load_per_route(args.per_route, count_crashes=args.count_crashes_as_failures,
                              stats=stats)
        granularity = "per-route eval (harvested)"
    else:
        jobs = load_completed(state_root)
        granularity = "completed file-level job"
    try:
        recs = build_records(jobs, model)
    except OSError as error:
        print(f"error: {error}. Name the campaign's directories with --routes-dir and --scenarios-dir.", file=sys.stderr)
        return 1
    if not recs:
        print(f"error: no {granularity} with a score in {args.per_route or state_root}", file=sys.stderr)
        return 1
    result = analyze(recs)

    plot_path = None
    if not args.no_write:
        plot_path = make_scatter(recs, result, os.path.join(args.outdir, "difficulty_vs_score.png"))

    md = render_markdown(recs, result, plot_path, granularity,
                         n_excluded=stats.get("excluded_non_driving", 0))
    print(md)

    if not args.no_write:
        os.makedirs(args.outdir, exist_ok=True)
        md_path = os.path.join(args.outdir, "difficulty_validation.md")
        with open(md_path, "w") as f:
            f.write(md + "\n")
        sys.stderr.write(f"\nWrote {md_path}"
                         + (f" and {plot_path}" if plot_path else "") + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
