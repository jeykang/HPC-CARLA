#!/usr/bin/env python3
"""Fair head-to-head: does the MULTI-AXIS difficulty representation predict real
agent failures better than the OLD SCALAR difficulty — out of sample?

The scalar washing out (pooled Spearman +0.036) shows the old system is weak; it
does NOT show the new one is good. This tests the new one directly, on the real
harvested data, with k-fold cross-validation so the multi-axis model's extra
parameters can't win by overfitting.

For each agent (and pooled), predict per-route FAILURE with a noisy-OR model. Only
driving outcomes are used (completed = success, driving failure = failure);
simulator crashes and agent errors are left out, as in tools/sensitivity_matrix.py
(--count-crashes-as-failures restores the old "status != Completed" label). The
two representations compared:
  * SCALAR   : the old difficulty  = route_geom + scenario + weather_diff  (1 feature)
  * MULTI    : [geom, scen, illum_dark, precip, road_water, cloud, fog]     (7 features)
and compare held-out log-loss (lower=better) and AUC (higher=better). A NULL model
(predict the base failure rate) is the floor. AUC ranks the routes of one held-out
fold against each other: each fold's model has a level of its own, which follows
the failure rate of the other folds, so mixing folds puts even the null below 0.5.

Pure stdlib; reuses tools/sensitivity_matrix.py (fit) + weather_axes + difficulty_validation.
"""
import argparse, csv, math, os, sys
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import weather_axes
from route_geometry import geometry_ids
from classify_outcomes import is_driving_outcome
from given_paths import directory, file
from route_difficulty import DifficultyModel, _WEATHER_DIFF
from sensitivity_matrix import fit_noisy_or, WX_AXES, reconstruction_table, reconstruction_sample, episode_axes, describe_reconstruction

MULTI_AXES = ["geom", "scen"] + WX_AXES
FOLDS = 5


def _num(x):
    try: return float(x)
    except (TypeError, ValueError): return None


def load(csv_path, model, count_crashes=False, stats=None, features_path=None):
    rows = []
    excluded = 0
    missing_geometry = 0
    # Memoize the route/scenario difficulty (parses route XML) by route file and the
    # weather axes by index — both are O(distinct) not O(rows). Without this the parse
    # ran once per route-eval (13k×) and the tool timed out at full n; with ~27 route
    # files and 21 weathers it now runs in seconds. (verify #27: vectorize to full 13k)
    table = reconstruction_table(csv_path, features_path)
    _rd_cache = {}
    _ax_cache = {}
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            if not count_crashes and not is_driving_outcome(r.get("status")):
                excluded += 1
                continue
            route = r.get("route_file", "")
            try: w = int(r.get("weather"))
            except (TypeError, ValueError): continue
            if route not in _rd_cache:
                _rd_cache[route] = (model.route_difficulty(route), model.scenario_difficulty(route))
            geom, scen = _rd_cache[route]
            wd = _WEATHER_DIFF[w] if 0 <= w < len(_WEATHER_DIFF) else 2.5
            if w not in _ax_cache:
                _ax_cache[w] = weather_axes.axes(w)
            ax = _ax_cache[w]
            measured, source = episode_axes(r, table, model)
            junctions, exposure = measured or (0.0, 0.0)
            feat = {"geom": junctions, "scen": exposure,
                    "scalar": geom + scen + wd,               # the OLD difficulty
                    "illum_dark": ax["illum_dark"], "precip": ax["precip"],
                    "road_water": ax["road_water"], "cloud": ax["cloud"], "fog": ax["fog"]}
            status = (r.get("status") or "").strip().lower()
            fail = 0.0 if status.startswith("completed") else 1.0
            geometry = r.get("route_geometry_id") or geometry_ids(
                Path(model.routes_dir) / route).get(r.get("route_id"))
            if not geometry:
                missing_geometry += 1
                continue
            fold = int(geometry, 16) % FOLDS
            rows.append({"agent": r.get("agent", "?"), "feat": feat, "fail": fail,
                         "fold": fold, "geometry": geometry, "reconstruction": source})
    rows = reconstruction_sample(rows, stats, features_path is not None or bool(table))
    if stats is not None:
        stats["excluded_non_driving"] = excluded
        stats["missing_geometry"] = missing_geometry
    return rows


def _auc(folds):
    """Share of the (failed, completed) pairs within a fold that the predictions
    put in the right order (ties count half); None if there is no such pair."""
    ordered, pairs = (sum(counts) for counts in zip(*(_mann_whitney(fold) for fold in folds)))
    return ordered / pairs if pairs else None


def _mann_whitney(pairs):
    """(U, number of (failed, completed) pairs) from (pred, label) pairs."""
    order = sorted(range(len(pairs)), key=lambda i: pairs[i][0])
    ranks = [0.0] * len(pairs); i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[order[j + 1]][0] == pairs[order[i]][0]: j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1): ranks[order[k]] = avg
        i = j + 1
    rpos = sum(ranks[i] for i in range(len(pairs)) if pairs[i][1] == 1.0)
    n1 = sum(1 for _, y in pairs if y == 1.0)
    return rpos - n1 * (n1 + 1) / 2.0, n1 * (len(pairs) - n1)


def _logloss(folds):
    tot, pairs = 0.0, [pair for fold in folds for pair in fold]
    for p, y in pairs:
        p = min(max(p, 1e-9), 1 - 1e-9)
        tot -= y * math.log(p) + (1 - y) * math.log(1 - p)
    return tot / len(pairs) if pairs else float("nan")


def cv_predict(rows, keys):
    """5-fold CV; return each fold's held-out (pred, label) pairs for the given feature keys."""
    folds = []
    for f in range(FOLDS):
        train = [r for r in rows if r["fold"] != f]
        test = [r for r in rows if r["fold"] == f]
        if not train or not test:
            continue
        if not keys or len({r["fail"] for r in train}) < 2:
            base = sum(r["fail"] for r in train) / len(train)
            folds.append([(base, r["fail"]) for r in test]); continue
        scales = {}
        for key in set(keys).intersection(("geom", "scen", "scalar")):
            values = [r["feat"][key] for r in train]
            low = min(values)
            scales[key] = (low, max(values) - low or 1.0)

        def features(row):
            values = []
            for key in keys:
                value = row["feat"][key]
                if key in scales:
                    low, span = scales[key]
                    value = max(0.0, (value - low) / span)
                values.append(value)
            return values

        X = [features(r) for r in train]
        y = [r["fail"] for r in train]
        lam, _, (base, _) = fit_noisy_or(X, y)
        folds.append([])
        for r in test:
            eta = base + sum(weight * value for weight, value in zip(lam, features(r)))
            folds[-1].append((1.0 - math.exp(-min(max(eta, 0.0), 50.0)), r["fail"]))
    return folds


def evaluate(rows, label):
    n = len(rows); fr = sum(r["fail"] for r in rows) / n if n else 0.0
    null = cv_predict(rows, [])
    sc = cv_predict(rows, ["scalar"])
    mu = cv_predict(rows, MULTI_AXES)
    ll_null, ll_sc, ll_mu = _logloss(null), _logloss(sc), _logloss(mu)
    auc_sc, auc_mu = _auc(sc), _auc(mu)
    def fa(a): return "  n/a" if a is None else f"{a:.3f}"
    print(f"  {label:12s} n={n:4d} fail={fr*100:4.0f}%  |  "
          f"logloss null={ll_null:.3f} scalar={ll_sc:.3f} multi={ll_mu:.3f}  |  "
          f"AUC scalar={fa(auc_sc)} multi={fa(auc_mu)}")
    return {"label": label, "n": n, "ll_null": ll_null, "ll_sc": ll_sc, "ll_mu": ll_mu,
            "auc_sc": auc_sc, "auc_mu": auc_mu}


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    data = Path(os.environ.get("PROJECT_ROOT") or Path(__file__).resolve().parents[1]) / "leaderboard/data"
    ap.add_argument("--route-features", type=file, help="Per-episode route_map_density.csv (default: sibling of harvest)")
    ap.add_argument("--csv", default="paper_artifacts/per_route_results.csv")
    ap.add_argument("--routes-dir", type=directory, default=str(data / "training_routes"))
    ap.add_argument("--scenarios-dir", type=directory, default=str(data / "scenarios"))
    ap.add_argument("--min-n", type=int, default=40)
    ap.add_argument("--count-crashes-as-failures", action="store_true",
                    help="count every non-Completed record as a failure, including simulator "
                         "crashes and agent errors (the behaviour before those were excluded)")
    args = ap.parse_args(argv)
    if not os.path.exists(args.csv):
        print(f"error: {args.csv} not found — run tools/harvest_results.py first", file=sys.stderr)
        return 2

    model = DifficultyModel(args.routes_dir, args.scenarios_dir)
    stats = {}
    try:
        rows = load(args.csv, model, count_crashes=args.count_crashes_as_failures, stats=stats, features_path=args.route_features)
    except OSError as error:
        print(f"error: {error}. Name the campaign's directories with --routes-dir and --scenarios-dir.", file=sys.stderr)
        return 1
    print(describe_reconstruction(stats))
    if stats["missing_geometry"]:
        print(f"Excluded {stats['missing_geometry']} rows without matching route geometry.", file=sys.stderr)
    if not rows:
        print("No usable rows in the CSV.", file=sys.stderr)
        return 1
    if stats.get("excluded_non_driving"):
        print(f"Excluded {stats['excluded_non_driving']} route-evals that are not driving outcomes "
              f"(simulator crash / agent error).")
    print(f"Loaded {len(rows)} route-evals.  Predicting FAILURE with 5 folds grouped by {len({r['geometry'] for r in rows})} distinct geometries.")
    print("Lower log-loss = better; AUC 0.5 = no better than base rate.\n")

    if len({row["fold"] for row in rows}) < 2:
        print("Need geometries in at least two folds for held-out predictions.", file=sys.stderr)
        return 1
    print("POOLED:")
    res = [evaluate(rows, "all-agents")]
    print("\nPER-AGENT:")
    by = {}
    for r in rows: by.setdefault(r["agent"], []).append(r)
    for a in sorted(by):
        if len({row["fold"] for row in by[a]}) < 2:
            print(f"  {a:12s} too few occupied folds — skipped")
        elif len(by[a]) >= args.min_n: res.append(evaluate(by[a], a))
        else: print(f"  {a:12s} n={len(by[a])} < {args.min_n} — skipped")

    # verdict
    wins = sum(1 for r in res if r["auc_mu"] is not None and r["auc_sc"] is not None
               and r["auc_mu"] > r["auc_sc"] + 0.01)
    lls = sum(1 for r in res if r["ll_mu"] < r["ll_sc"] - 1e-3)
    print("\nVERDICT")
    # A model can beat the other one and still predict worse than the mean failure rate does.
    informative = {key: [r["label"] for r in res if r[key] < r["ll_null"] - 1e-3] for key in ("ll_sc", "ll_mu")}
    print(f"  better than the base failure rate on held-out log-loss: scalar {len(informative['ll_sc'])}/{len(res)}, "
          f"multi-axis {len(informative['ll_mu'])}/{len(res)} groups")
    print(f"  multi-axis beats scalar on held-out AUC (>+0.01): {wins}/{len(res)} groups")
    print(f"  multi-axis beats scalar on held-out log-loss    : {lls}/{len(res)} groups")
    both = sum(1 for r in res if r['auc_mu'] and r['auc_sc'] and r['auc_mu'] > r['auc_sc']+0.01
               and r['ll_mu'] < r['ll_sc']-1e-3 and r["label"] in informative["ll_mu"])
    print(f"  multi-axis beats scalar on BOTH, and the base rate: {both}/{len(res)} groups")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
