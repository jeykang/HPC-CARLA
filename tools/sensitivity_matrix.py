#!/usr/bin/env python3
"""Per-axis x per-agent difficulty-SENSITIVITY matrix.

Instead of one scalar difficulty correlated against performance (which fuses
axes that hit different architectures differently — see the A100 finding that a
single difficulty washes out to Spearman +0.036), this fits, PER AGENT, a
noisy-OR / competing-hazards model of route failure:

    P(fail | route, agent) = 1 - exp( - lambda_0(agent) - sum_j  lambda_j(agent) * x_j )

where x_j are the normalised difficulty axes (route geometry, scenario density,
and the physically-decomposed weather axes illum_dark / precip / road_water /
cloud / fog from tools/weather_axes.py). Each lambda_j(agent) >= 0 is that axis's
hazard weight for that agent. The fit (Newton MLE + inverse-Hessian CIs) was
validated on synthetic data with known ground truth (tools/noisy_or_sanity.py):
it recovers per-model axis sensitivity and cleanly separates, e.g.,
illumination-sensitive camera models from illumination-insensitive LiDAR models
— the property a scalar cannot show.

THE BASE lambda_0 holds the failures that no axis explains. Before 2026-12-23
the model had none. Clear daylight, where every weather axis is close to 0, then
left hardly any room for failures, and the fit spread the agent's general failure
rate over the axes: darkness came out as significant for every agent, also in
simulated campaigns in which weather had no effect at all.

THE INTERVALS allow for routes, and for weathers, that fail more or less often than
the axes explain. An agent drives each route in up to 21 weathers, mostly with the same
result. Before 2026-12-24 every drive counted as independent. Junction and scenario
counts drawn at random then came out as significant in 20 to 45% of simulated campaigns
(instead of 2.5%); now it is 0 to 6%.

WHAT COUNTS AS A FAILURE. Only driving outcomes enter the fit: a route the agent
completed (success) or failed by driving (timed out, blocked, deviated, ...).
Route records that are simulator crashes or agent code/config errors say nothing
about how difficulty affects driving and are left out (same split as
tools/classify_outcomes.py). Versions before 2026-11-22 counted every non-Completed
record as a failure, and --count-crashes-as-failures does so again. It does not
reproduce their weights, which came from a fit without the base.

IDENTIFIABILITY IS REPORTED FIRST. An axis with ~zero variance in the sample
(e.g. illum_dark when every eval is at night) is UNIDENTIFIABLE and excluded from
the fit. Axes that co-move almost perfectly (|r|>0.95, e.g. precip and fog when
only heavy-rain-night presets ran) are CONFOUNDED: a fitted weight is really the
group's joint effect, not that axis's. In a night-only sample most weather axes
fall into one of these buckets, which is why the scheduler covers noon, sunset and
night first (see manage_continuous.py).

Pure stdlib (no numpy/scipy). Reuses DifficultyModel (geometry/scenario) from
tools/difficulty_validation.py and the axis table from tools/weather_axes.py.
"""
from collections import Counter
from pathlib import Path
import argparse
import csv
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import weather_axes  # noqa: E402
from classify_outcomes import is_driving_outcome  # noqa: E402
from given_paths import directory, file  # noqa: E402
from route_difficulty import DifficultyModel  # noqa: E402
from route_geometry import geometry_ids  # noqa: E402

# Fit axes: route geometry + scenario density (from the route XML), then the
# physical weather axes (already normalised [0,1] by the harvester).
GEOM_AXES = ["geom", "scen"]
WX_AXES = ["illum_dark", "precip", "road_water", "cloud", "fog"]
FIT_AXES = GEOM_AXES + WX_AXES

CONFOUND_R = 0.95     # |corr| above which two axes are treated as unseparable
VAR_EPS = 1e-9        # variance below which an axis is "constant" (unidentifiable)


# ----------------------------------------------------------------- data load
def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def route_number(route_id):
    prefix = "RouteScenario_"
    return route_id[len(prefix):] if route_id.startswith(prefix) else route_id


def reconstruction_table(csv_path, features_path):
    path = Path(features_path) if features_path else Path(csv_path).with_name("route_map_density.csv")
    if not path.exists() and features_path is None:
        return {}
    with path.open(newline="") as f:
        return {(row["route_file"], route_number(row["route_id"])): row
                for row in csv.DictReader(f)}


def episode_axes(row, table, model):
    key = row.get("route_file"), route_number(row.get("route_id") or "")
    data = {**row, **table.get(key, {})}
    geom = _num(data.get("n_distinct_junctions"))
    if geom is None:
        return None, None
    scen = _num(data.get("scenario_exposure"))
    source = "interpolated"
    if scen is None:
        # Legacy map tables contain junctions but no trigger-site counts.
        # Recover the episode-specific XML estimate and identify it in reports.
        scen = model.waypoint_trigger_sites(*key)
        source = "waypoint_proxy"
    if scen is None or not all(math.isfinite(x) and x >= 0 for x in (geom, scen)):
        return None, None
    return (geom, scen), source


def load_rows(csv_path, model, count_crashes=False, stats=None, features_path=None):
    """Read the harvested per-route CSV -> list of {agent, feat{axis:val}, fail, route, weather}.

    Geometry and scenario exposure are joined by episode. The weather axes are
    read from the harvester's columns, falling back to recomputing from the
    weather index if an older CSV lacks them.

    Rows that are not driving outcomes (simulator crash, agent error, unknown
    status) are skipped unless count_crashes is set, in which case every
    non-Completed row is a failure (the pre-fix behaviour). If a `stats` dict is
    given, stats["excluded_non_driving"] receives the number skipped, and
    stats["unknown_routes"] that of the rows whose route is in no route file.
    """
    rows = []
    excluded = unknown = 0
    table = reconstruction_table(csv_path, features_path)
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            if not count_crashes and not is_driving_outcome(r.get("status")):
                excluded += 1
                continue
            measured, source = episode_axes(r, table, model)
            feat = dict(zip(GEOM_AXES, measured or (0.0, 0.0)))
            have_wx = all(r.get(k) not in (None, "") for k in WX_AXES)
            if have_wx:
                for k in WX_AXES:
                    feat[k] = _num(r.get(k))
            else:  # older CSV: recompute from the weather index
                try:
                    ax = weather_axes.axes(int(r.get("weather")))
                    for k in WX_AXES:
                        feat[k] = ax[k]
                except Exception:
                    for k in WX_AXES:
                        feat[k] = None
            if any(feat[k] is None for k in FIT_AXES):
                continue
            status = (r.get("status") or "").strip().lower()
            fail = 0.0 if status.startswith("completed") else 1.0
            # Route files have the same route under several numbers.
            name = r.get("route_file") or "", r.get("route_id")
            route = r.get("route_geometry_id") or geometry_ids(Path(model.routes_dir) / name[0]).get(name[1])
            unknown += route is None
            rows.append({"agent": r.get("agent", "?"), "feat": feat, "fail": fail, "reconstruction": source,
                         "route": route, "weather": r.get("weather")})
    rows = reconstruction_sample(rows, stats, features_path is not None or bool(table))
    if stats is not None:
        stats["excluded_non_driving"] = excluded
        stats["unknown_routes"] = unknown
    return rows


def reconstruction_sample(rows, stats, require_features):
    source = next((mode for mode in ("interpolated", "waypoint_proxy")
                   if any(row["reconstruction"] == mode for row in rows)), None)
    selected = [r for r in rows if r["reconstruction"] == source] if source or not require_features else []
    if stats is not None:
        stats["reconstruction"] = source or "weather_only"
        stats["excluded_reconstruction"] = len(rows) - len(selected)
    return selected


def describe_reconstruction(stats):
    labels = {"interpolated": "interpolated junctions and matched scenario trigger sites",
              "waypoint_proxy": "interpolated junctions and legacy XML waypoint trigger-site estimates",
              "weather_only": "weather only (episode reconstruction unavailable)"}
    return (f"Vector model inputs: {labels[stats['reconstruction']]}. "
            f"Rows excluded for missing or incompatible reconstruction: {stats['excluded_reconstruction']}.")


def normalize_geom(rows):
    """Min-max the raw geom/scen axes to [0,1] (weather axes already normalised),
    so lambda are comparable across axes and agents."""
    for a in GEOM_AXES:
        vals = [row["feat"][a] for row in rows]
        lo, hi = min(vals), max(vals)
        span = (hi - lo) or 1.0
        for row in rows:
            row["feat"][a] = (row["feat"][a] - lo) / span


# ------------------------------------------------------------- linear algebra
def _solve_inv(H, g):
    n = len(H)
    A = [H[i][:] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(A[r][col]))
        A[col], A[piv] = A[piv], A[col]
        d = A[col][col] or 1e-12
        A[col] = [v / d for v in A[col]]
        for r in range(n):
            if r != col and A[r][col]:
                fr = A[r][col]
                A[r] = [A[r][k] - fr * A[col][k] for k in range(2 * n)]
    inv = [[A[i][n + j] for j in range(n)] for i in range(n)]
    x = [sum(inv[i][j] * g[j] for j in range(n)) for i in range(n)]
    return x, inv


# --------------------------------------------------------- noisy-OR Newton MLE
def fit_noisy_or(X, y, iters=100, ridge=1e-8, alike=()):
    """Bound-constrained Newton fit of P(fail) = 1 - exp(-(base + sum_j lam_j * x_j)).

    Returns (lam, their standard errors, (base, its standard error)). All weights
    are >= 0; one that is zero can re-enter the fit. `alike` holds lists of labels, one
    label per row: rows with the same label, such as the drives of one route, are not
    independent. The standard error is the largest that any of these lists, or taking
    all rows for independent, gives.
    """
    size = 1 + len(X[0])
    grouped = Counter(((1.0, *x), outcome) for x, outcome in zip(X, y))
    lam = [0.3] * size

    def objective(weights):
        loss = 0.0
        for (x, failed), n in grouped.items():
            hazard = sum(a * b for a, b in zip(x, weights))
            if not failed:
                loss += n * hazard
            elif hazard > 0:
                loss -= n * math.log(-math.expm1(-hazard))
            else:
                return math.inf
        return loss

    def derivatives(weights):
        gradient = [0.0] * size
        hessian = [[0.0] * size for _ in weights]
        for (x, failed), n in grouped.items():
            hazard = sum(a * b for a, b in zip(x, weights))
            survival = math.exp(-hazard)
            prob = -math.expm1(-hazard)
            slope = -n * survival / prob if failed else n
            curvature = n * survival / prob**2 if failed else 0.0
            for i, xi in enumerate(x):
                gradient[i] += slope * xi
                if curvature and xi:
                    for j, xj in enumerate(x):
                        hessian[i][j] += curvature * xi * xj
        for i in range(size):
            hessian[i][i] += ridge
        return gradient, hessian

    for _ in range(iters):
        g, h = derivatives(lam)
        free = [i for i in range(size) if lam[i] > 0 or g[i] < 0]
        if max((abs(g[i]) for i in free), default=0) < 1e-7:
            break
        step, _ = _solve_inv([[h[i][j] for j in free] for i in free], [g[i] for i in free])
        old_loss = objective(lam)
        accepted = False
        # If a Newton direction hits a bound, projected gradient still gives
        # descent on the feasible face. Accept only an actual improvement.
        for direction in (step, [g[i] / max(h[i][i], 1.0) for i in free]):
            scale = 1.0
            for _ in range(45):
                candidate = lam[:]
                for i, delta in zip(free, direction):
                    candidate[i] = max(0.0, lam[i] - scale * delta)
                if objective(candidate) < old_loss:
                    lam = candidate
                    accepted = True
                    break
                scale *= 0.5
            if accepted:
                break
        if not accepted:
            break
    _, h = derivatives(lam)
    _, inv = _solve_inv(h, [0.0] * size)

    def clustered(labels):
        """Cluster-robust ("sandwich") standard errors."""
        first, gradients, varies = {}, {}, [False] * size
        for label, row, failed in zip(labels, X, y):
            x = (1.0, *row)
            hazard = sum(a * b for a, b in zip(x, lam))
            slope = math.exp(-hazard) / math.expm1(-hazard) if failed else 1.0
            start = first.setdefault(label, x)
            gradient = gradients.setdefault(label, [0.0] * size)
            for i, xi in enumerate(x):
                gradient[i] += slope * xi
                varies[i] = varies[i] or xi != start[i]
        # A weight whose axis is the same for all rows of a label uses up one of the labels.
        spare = len(gradients) - varies.count(False)
        if spare <= 0:
            return [math.inf] * size
        return [math.sqrt(len(gradients) / spare * sum(sum(a * b for a, b in zip(line, gradient)) ** 2
                                                       for gradient in gradients.values())) for line in inv]

    se = [math.sqrt(max(inv[i][i], 0)) for i in range(size)]
    se = [max(errors) for errors in zip(se, *map(clustered, alike))]
    return lam[1:], se[1:], (lam[0], se[0])


# ------------------------------------------------------------- diagnostics
def _stdev(xs):
    n = len(xs)
    if n < 2:
        return 0.0
    m = sum(xs) / n
    return math.sqrt(sum((x - m) ** 2 for x in xs) / n)


def _corr(xs, ys):
    n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs); syy = sum((y - my) ** 2 for y in ys)
    return sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else 0.0


def analyze_agent(rows, min_n):
    """Fit one agent. Returns a dict describing per-axis identifiability + lambda."""
    n = len(rows)
    fr = sum(r["fail"] for r in rows) / n if n else 0.0
    out = {"n": n, "fail_rate": fr, "axes": {a: {} for a in FIT_AXES}}
    if n < min_n:
        out["skip"] = f"n={n} < min_n={min_n}"
        return out
    if fr <= 0.0 or fr >= 1.0:
        out["skip"] = f"no outcome variation (fail_rate={fr:.2f})"
        return out

    cols = {a: [r["feat"][a] for r in rows] for a in FIT_AXES}
    std = {a: _stdev(cols[a]) for a in FIT_AXES}
    active = [a for a in FIT_AXES if std[a] > VAR_EPS]
    for a in FIT_AXES:
        if std[a] <= VAR_EPS:
            out["axes"][a] = {"status": "unident", "reason": "constant in sample"}

    # confounding among active axes (max |corr| to another active axis)
    confound = {}
    for a in active:
        mx = 0.0; partner = None
        for b in active:
            if b == a:
                continue
            r = abs(_corr(cols[a], cols[b]))
            if r > mx:
                mx, partner = r, b
        confound[a] = (mx, partner)

    # fit on active axes only (keeps the Hessian well-conditioned)
    X = [[r["feat"][a] for a in active] for r in rows]
    y = [r["fail"] for r in rows]
    lam, se, (base, base_se) = fit_noisy_or(X, y, alike=[[r[same] for r in rows] for same in ("route", "weather")])
    out["base"] = {"lambda": base, "ci": (base - 1.96 * base_se, base + 1.96 * base_se)}
    for idx, a in enumerate(active):
        mxr, partner = confound[a]
        entry = {"lambda": lam[idx], "max_r": mxr, "partner": partner}
        if mxr <= CONFOUND_R:
            entry["se"] = se[idx]
            entry["ci"] = (lam[idx] - 1.96 * se[idx], lam[idx] + 1.96 * se[idx])
        entry["status"] = "confounded" if mxr > CONFOUND_R else "ok"
        # Significant only if the whole 95% CI is positive (λ>=0, so ci_lo>0 means
        # the axis provably raises this agent's failure hazard). Confounded weights
        # are a joint effect, so they don't count as an individual-axis result.
        entry["significant"] = (entry["status"] == "ok" and entry["ci"][0] > 0.0)
        out["axes"][a] = entry
    return out


# ------------------------------------------------------------------- render
def _cell(entry):
    st = entry.get("status")
    if st == "unident":
        return "  —  "
    if st in ("ok", "confounded"):
        s = f"{entry['lambda']:.2f}"
        return s + ("*" if st == "confounded" else " ")
    return "  ?  "


def render(results, out_path=None, sample_note=None):
    lines = []
    P = lines.append
    P("# Per-axis × per-agent difficulty-sensitivity matrix\n")
    P("Fitted hazard weights **λ_axis(agent)** from a per-agent noisy-OR failure "
      "model (higher λ = that axis drives *this* agent's failures harder). "
      "`—` = unidentifiable (axis constant in the sample); `*` = confounded "
      "(|r|>0.95 with another axis — the weight is the group's joint effect). "
      "`base` is the hazard of failures that no axis explains.\n")

    agents = sorted(results)
    header = "| agent | n | fail% | base | " + " | ".join(FIT_AXES) + " |"
    P(header)
    P("|" + "---|" * (len(FIT_AXES) + 4))
    for ag in agents:
        r = results[ag]
        if r.get("skip"):
            P(f"| {ag} | {r['n']} | {r['fail_rate']*100:.0f} | "
              + " | ".join([f"_{r['skip']}_"] + [""] * len(FIT_AXES)) + " |")
            continue
        cells = [_cell(r["axes"][a]) for a in FIT_AXES]
        P(f"| {ag} | {r['n']} | {r['fail_rate']*100:.0f} | {r['base']['lambda']:.2f} | " + " | ".join(cells) + " |")

    # identifiability + significance summary
    P("\n## Identifiability & significance in this sample\n")
    fitted = [(ag, a) for ag in agents if not results[ag].get("skip")
              for a in FIT_AXES if results[ag]["axes"][a].get("status") in ("ok", "confounded")]
    n_sig_total = sum(1 for ag, a in fitted if results[ag]["axes"][a].get("significant"))
    P(f"**{n_sig_total} of {len(fitted)} (agent × axis) fits are statistically significant** "
      f"(95% CI excludes 0). `identified` below means *estimable*, not precise — a wide CIs that "
      f"straddles 0 is directional only, and tightens with more per-agent coverage.\n")
    any_sig = n_sig_total > 0
    for a in FIT_AXES:
        entries = [results[ag]["axes"][a] for ag in agents if not results[ag].get("skip")]
        n_ok = sum(1 for e in entries if e.get("status") == "ok")
        n_conf = sum(1 for e in entries if e.get("status") == "confounded")
        n_uni = sum(1 for e in entries if e.get("status") == "unident")
        n_sig = sum(1 for e in entries if e.get("significant"))
        tag = ("**identified**" if n_ok else
               ("confounded" if n_conf else "unidentified"))
        P(f"- `{a}`: {tag} — ok={n_ok} (**significant={n_sig}**), confounded={n_conf}, unident={n_uni}")
    if not any_sig:
        P("\n> **No axis is significant for any agent.** Either none of them affects the failures, "
          "or the runs are too few or too alike to show it. The wider the intervals below, the "
          "less this sample can tell.")

    # per-agent CIs (detail)
    P("\n## λ with 95% CIs on identifiable axes\n")
    P("The intervals allow for routes and weathers that fail more or less often than the axes explain. They are "
      "infinite if there are too few of them to tell.\n")
    for ag in agents:
        r = results[ag]
        if r.get("skip"):
            P(f"- **{ag}**: skipped ({r['skip']})")
            continue
        lo, hi = r["base"]["ci"]
        parts = [f"base={r['base']['lambda']:.2f} [{lo:.2f},{hi:.2f}]"]
        for a in FIT_AXES:
            e = r["axes"][a]
            if e.get("status") == "ok":
                lo, hi = e["ci"]
                parts.append(f"{a}={e['lambda']:.2f} [{lo:.2f},{hi:.2f}]")
            elif e.get("status") == "confounded":
                parts.append(f"{a} confounded with {e['partner']} (r={e['max_r']:.2f})")
        P(f"- **{ag}** (n={r['n']}, fail={r['fail_rate']*100:.0f}%): " + "; ".join(parts))

    if sample_note:
        P("\n" + sample_note)
    text = "\n".join(lines) + "\n"
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w") as f:
            f.write(text)
    return text


# --------------------------------------------------------------------- main
def main(argv):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    data = Path(os.environ.get("PROJECT_ROOT") or Path(__file__).resolve().parents[1]) / "leaderboard/data"
    ap.add_argument("--route-features", type=file, help="Per-episode route_map_density.csv (default: sibling of harvest)")
    ap.add_argument("--csv", default="paper_artifacts/per_route_results.csv",
                    help="harvested per-route CSV (tools/harvest_results.py output)")
    ap.add_argument("--routes-dir", type=directory, default=str(data / "training_routes"))
    ap.add_argument("--scenarios-dir", type=directory, default=str(data / "scenarios"))
    ap.add_argument("--out", default="paper_artifacts/sensitivity_matrix.md",
                    help="markdown output (default: paper_artifacts/sensitivity_matrix.md)")
    ap.add_argument("--min-n", type=int, default=20,
                    help="skip agents with fewer than this many route-evals")
    ap.add_argument("--count-crashes-as-failures", action="store_true",
                    help="count every non-Completed record as a failure, including simulator "
                         "crashes and agent errors (as before 2026-11-22)")
    ap.add_argument("--no-write", action="store_true", help="print only; do not write")
    args = ap.parse_args(argv)

    if not os.path.isfile(args.csv):
        print(f"error: {args.csv} not found — run tools/harvest_results.py first", file=sys.stderr)
        return 2

    model = DifficultyModel(args.routes_dir, args.scenarios_dir)
    stats = {}
    try:
        rows = load_rows(args.csv, model, count_crashes=args.count_crashes_as_failures, stats=stats, features_path=args.route_features)
    except OSError as error:
        print(f"error: {error}. Name the campaign's directories with --routes-dir and --scenarios-dir.", file=sys.stderr)
        return 1
    if stats.get("excluded_non_driving"):
        print(f"Excluded {stats['excluded_non_driving']} route-evals that are not driving outcomes "
              f"(simulator crash / agent error); --count-crashes-as-failures counts them as failures.",
              file=sys.stderr)
    if not rows:
        print("No usable rows in the CSV.", file=sys.stderr)
        return 1
    if stats["unknown_routes"]:     # the intervals allow for the same route driven several times
        print(f"error: {args.routes_dir} does not have the routes of {stats['unknown_routes']} results. "
              f"Name the campaign's directory with --routes-dir.", file=sys.stderr)
        return 1
    normalize_geom(rows)

    by_agent = {}
    for r in rows:
        by_agent.setdefault(r["agent"], []).append(r)
    results = {ag: analyze_agent(rs, args.min_n) for ag, rs in by_agent.items()}

    text = render(results, None if args.no_write else args.out, describe_reconstruction(stats))
    print(text)
    if not args.no_write:
        print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
