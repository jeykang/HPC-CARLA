"""Statistical and launch-manifest contracts from the WORKS paper."""

import contextlib
import csv
import io
import json
import math
import random
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from audit_support import ROOT, expect


# Audit #7: fit and comparison must use measured episode geometry.
@pytest.mark.parametrize("axis", ["geom", "scen"])
def test_reconstructed_geometry(tmp_path, axis):
    from tools import difficulty_model_comparison as comparison
    from tools import sensitivity_matrix as sensitivity
    from tools.route_difficulty import DifficultyModel
    from tools.route_geometry import geometry_ids

    routes = ROOT / "leaderboard/data/training_routes"
    name = "routes_town03_tiny.xml"
    ids = geometry_ids(routes / name)
    first = next(iter(ids))
    second = next(key for key in ids if ids[key] != ids[first])
    source = tmp_path / "sample.csv"
    with source.open("w", newline="") as out:
        writer = csv.DictWriter(
            out,
            fieldnames=[
                "agent",
                "route_file",
                "route_id",
                "weather",
                "status",
                "route_geometry_id",
                "path_len_m",
                "n_distinct_junctions",
                "junctions_per_km",
            ],
        )
        writer.writeheader()
        for key, length, crossings in [(first, 100, 0), (second, 350, 3)]:
            writer.writerow(
                {
                    "agent": "tcp",
                    "route_file": name,
                    "route_id": key,
                    "weather": 0,
                    "status": "Completed",
                    "route_geometry_id": ids[key],
                    "path_len_m": length,
                    "n_distinct_junctions": crossings,
                    "junctions_per_km": crossings / (length / 1000),
                }
            )
    model = DifficultyModel(routes, ROOT / "leaderboard/data/scenarios")
    features = [loader(source, model) for loader in (sensitivity.load_rows, comparison.load)]
    for rows in features:
        assert len(rows) == 2
    pairs = [[r["feat"][axis] for r in rows] for rows in features]
    expect([a != b for a, b in pairs], [True, True], f"distinct episode {axis} in each loader")


# Audit #20: the scalar alone does not authorize pruning.
def test_prune(tmp_path):
    from manage_continuous import ContinuousManager

    manager = ContinuousManager(tmp_path)
    base = {"id": 1, "agent": "tcp", "route": "routes_town07_tiny.xml", "town": "07"}
    manager.queue_file.write_text(json.dumps({"jobs": [dict(base, weather=0, status="pending")]}))
    manager.completed_file.write_text(
        json.dumps(
            {
                "jobs": [
                    dict(
                        base,
                        id=2,
                        weather=20,
                        status="completed",
                        score_composed=0,
                        route_statuses=["Failed - Agent timed out"],
                    )
                ]
            }
        )
    )
    manager.prune_redundant()
    state = json.loads(manager.queue_file.read_text())["jobs"][0]["status"]
    expect(state, "pending", "independent lower-weather job remains eligible")


# Audit #8: maximum likelihood dominates any feasible comparator.
def test_likelihood_no_worse_than_feasible_point(tmp_path):
    from tools import sensitivity_matrix as sensitivity
    from tools.route_difficulty import DifficultyModel

    csv_path = tmp_path / "per_route_results.csv"
    with csv_path.open("w", newline="") as dst:
        writer = csv.writer(dst)
        writer.writerow(("agent", "weather", "route_file", "route_id", "status"))
        for preset in range(4):
            for route_id in range(10):
                status = "Failed - Agent timed out" if preset == 1 else "Completed"
                writer.writerow(
                    ("tcp", preset, "routes_town07_tiny.xml", f"RouteScenario_{route_id}", status)
                )
    model = DifficultyModel(
        ROOT / "leaderboard/data/training_routes", ROOT / "leaderboard/data/scenarios", strict=True
    )
    rows = sensitivity.load_rows(csv_path, model)
    assert len(rows) == 40
    sensitivity.normalize_geom(rows)
    result = sensitivity.analyze_agent(rows, min_n=20)
    axes = result["axes"]
    assert {k for k, v in axes.items() if "lambda" in v} == {"illum_dark", "cloud"}
    fitted = [axes[k]["lambda"] for k in ("illum_dark", "cloud")]

    def neg_log_likelihood(weights, base=0.0):
        total = 0
        for row in rows:
            hazard = base + sum(w * row["feat"][key] for w, key in zip(weights, ("illum_dark", "cloud")))
            total += -math.log(-math.expm1(-hazard)) if row["fail"] else hazard
        return total

    other = [1.3, 0.0]
    observed, competitor = neg_log_likelihood(fitted, result["base"]["lambda"]), neg_log_likelihood(other)
    expect(
        observed <= competitor + 1e-6,
        True,
        f"negative log-likelihood at fit {observed} versus feasible comparator {competitor}",
    )


# Three sunset presets had another cloudiness than in CARLA 0.9.10.1. The weathers here are those that the
# evaluator gives the simulator, so this needs CARLA's Python module, and its `agents`: run it in the container.
def test_the_weather_table_is_that_of_the_evaluator():
    from tools import weather_axes

    if pytest.importorskip("carla").__name__ != "carla":
        pytest.skip("needs CARLA's Python module")
    from leaderboard.utils import route_parser

    given = {index: (name, *(round(getattr(weather, key), 3) for key in (
        "cloudiness", "precipitation", "precipitation_deposits", "sun_altitude_angle", "fog_density")))
        for index, (name, weather) in enumerate(route_parser._WEATHERS.items())}
    assert weather_axes.WEATHER_RAW == given


# A harvest has columns for the axes. They hold what the table said when the harvest was made.
def test_the_axes_are_those_of_the_table_not_of_the_harvest(tmp_path):
    from tools import sensitivity_matrix as sensitivity
    from tools import weather_axes
    from tools.route_difficulty import DifficultyModel

    harvest, weathers = tmp_path / "harvest.csv", (9, 11, 13, 20)
    with open(harvest, "w", newline="") as f:
        table = csv.DictWriter(f, ["agent", "route_file", "route_id", "weather", "status", *sensitivity.WX_AXES])
        table.writeheader()
        for weather in weathers:
            table.writerow(dict(dict.fromkeys(sensitivity.WX_AXES, 0.25), agent="tcp", route_file="routes_town03_tiny.xml",
                                route_id="RouteScenario_0", weather=weather, status="Completed"))
    rows = sensitivity.load_rows(str(harvest), DifficultyModel(ROOT / "leaderboard/data/training_routes",
                                                              ROOT / "leaderboard/data/scenarios"))
    expect([{axis: row["feat"][axis] for axis in sensitivity.WX_AXES} for row in rows],
           [weather_axes.axes(weather) for weather in weathers], "weather axes of the four drives")


def campaign(failure_probability, drives=2000):
    """The same number of drives in each of the 21 weathers, failing exactly as often as given."""
    from tools import sensitivity_matrix as sensitivity
    from tools import weather_axes

    rows = []
    for weather in range(21):
        feat = dict(dict.fromkeys(sensitivity.FIT_AXES, 0.0), **weather_axes.axes(weather))
        failures = round(drives * failure_probability(feat))
        rows += [{"feat": feat, "fail": float(drive < failures), "route": drive, "weather": weather} for drive in range(drives)]
    return rows


# The model had no constant term: in clear daylight, where every weather axis is
# close to 0, hardly any drive could fail. An agent's general failure rate was
# therefore blamed on the axes, and darkness came out as significant for every agent.
@pytest.mark.parametrize("rate", [0.1, 0.5, 0.8])
def test_failures_unrelated_to_weather_are_not_blamed_on_it(rate):
    from tools import sensitivity_matrix as sensitivity

    result = sensitivity.analyze_agent(campaign(lambda feat: rate, drives=200), min_n=20)
    fitted = {axis: entry for axis, entry in result["axes"].items() if "lambda" in entry}
    expect(sorted(fitted), sorted(sensitivity.WX_AXES), "axes that were fitted")
    expect([axis for axis, entry in fitted.items() if entry["significant"]], [], "axes called significant")
    expect(max(entry["lambda"] for entry in fitted.values()), pytest.approx(0.0, abs=1e-3), "largest weight")
    expect(result["base"]["lambda"], pytest.approx(-math.log(1 - rate), abs=1e-3), "hazard that no axis explains")


def test_effect_of_darkness_is_told_from_the_general_failure_rate():
    from tools import sensitivity_matrix as sensitivity

    rows = campaign(lambda feat: 1 - math.exp(-0.3 - 0.8 * feat["illum_dark"]))
    result = sensitivity.analyze_agent(rows, min_n=20)
    expect(result["base"]["lambda"], pytest.approx(0.3, abs=0.02), "hazard that no axis explains")
    weights = {axis: result["axes"][axis]["lambda"] for axis in sensitivity.WX_AXES}
    expect(weights, pytest.approx({"illum_dark": 0.8, "precip": 0, "road_water": 0, "cloud": 0, "fog": 0}, abs=0.02),
           "weights of the weather axes")
    expect([axis for axis in sensitivity.WX_AXES if result["axes"][axis]["significant"]], ["illum_dark"],
           "axes called significant")
    report = sensitivity.render({"tcp": result})
    assert "| agent | n | fail% | base | geom |" in report and "base=0.30 [" in report, report


# The comparison of difficulty models used the same fit, and predicted that hardly
# any drive fails where a model's inputs are close to 0.
# Every drive counted as independent, but an agent mostly has the same result on a route in all weathers,
# and a weather can be hard for a reason that is none of the axes. Significant by chance were 20 to 45%
# of the weights of the routes' axes; it should be 2.5%.
def test_intervals_allow_for_hard_routes_and_weathers():
    from tools import sensitivity_matrix as sensitivity
    from tools import weather_axes

    def significant(seed, effect=0.0):
        numbers = random.Random(seed)
        hard = {("route", n): numbers.gauss(0, 1.5) for n in range(60)}
        hard.update({("weather", n): numbers.gauss(0, 0.7) for n in range(21)})
        rows = []
        for route in range(60):
            junctions = numbers.random()
            for weather in range(21):
                odds = math.exp(hard["route", route] + hard["weather", weather] + effect * (junctions - 0.5))
                rows.append({"feat": dict(weather_axes.axes(weather), geom=junctions, scen=0.0), "route": route, "weather": weather,
                             "fail": float(numbers.random() < odds / (1 + odds))})
        axes = sensitivity.analyze_agent(rows, min_n=20)["axes"]
        return [axis for axis, entry in axes.items() if entry.get("significant")]

    by_chance = [axis for seed in range(40) for axis in significant(seed)]
    assert by_chance.count("geom") <= 4, "significant without an effect in 40 campaigns: " + str(by_chance)
    assert len(by_chance) - by_chance.count("geom") <= 10, "of 5 weather axes in 40 campaigns: " + str(by_chance)
    assert "geom" in significant(0, effect=6.0), "a strong effect of the routes' axis"


# Two routes cannot tell the effect of their length from everything else in which they differ.
def test_no_interval_without_enough_routes():
    from tools import sensitivity_matrix as sensitivity

    rows = [dict(row, route=row["route"] % 2, feat=dict(row["feat"], geom=float(row["route"] % 2)))
            for row in campaign(lambda feat: 0.5, drives=20)]
    entry = sensitivity.analyze_agent(rows, min_n=20)["axes"]["geom"]
    expect((entry["ci"], entry["significant"]), ((-math.inf, math.inf), False), "interval of the routes' axis")


def test_model_comparison_predicts_the_general_failure_rate():
    from tools import difficulty_model_comparison as comparison

    rows = [dict(row, fold=number % comparison.FOLDS) for number, row in enumerate(campaign(lambda feat: 0.5, drives=100))]
    folds = comparison.cv_predict(rows, comparison.MULTI_AXES)
    predicted = [probability for fold in folds for probability, _failed in fold]
    expect((min(predicted), max(predicted)), pytest.approx((0.5, 0.5), abs=0.05), "range of the predicted failure rates")


# Each fold's model starts from the failure rate of the other folds, which is high
# where the fold's own is low. Ranked against each other, routes of different
# folds made predictions that know nothing look worse than chance.
def test_ranking_compares_routes_of_the_same_fold():
    from tools import difficulty_model_comparison as comparison

    failing = {0: 8, 1: 5, 2: 2}
    rows = [{"fold": fold, "fail": float(route < failures), "feat": {"scalar": float(route)}}
            for fold, failures in failing.items() for route in range(10)]
    folds = comparison.cv_predict(rows, [])
    expect(comparison._auc(folds), 0.5, "AUC of predicting the mean failure rate")
    mirrored = [[(-route, failed) for route, (_, failed) in enumerate(fold)] for fold in folds]
    expect(comparison._auc(mirrored), 1.0, "AUC of a perfect ranking within each fold")
    expect(comparison._auc([[(0.3, 1.0), (0.4, 1.0)], []]), None, "AUC without a completed route")


def routes_of_files(seed, score):
    """30 routes for each of 24 files of made-up difficulty; score(file number, random numbers) of each."""
    numbers = random.Random(seed)
    difficulty = [numbers.uniform(0, 10) for _ in range(24)]
    level = [numbers.gauss(0, 15) for _ in range(24)]
    return [{"agent": "tcp", "route": f"file_{n}", "weather": weather, "score_composed": score(n, difficulty, level, numbers),
             "d_route": difficulty[n], "d_scenario": 0.0, "d_weather": weather / 4} for n in range(24) for weather in range(3)
            for _ in range(10)]


# The usual p-value takes the routes of one file for independent observations. Files whose routes go well
# or badly for other reasons then make the difficulty "significant" in most samples without any effect.
def test_correlations_with_difficulty_count_files_not_routes(monkeypatch):
    from tools import difficulty_validation as validation

    monkeypatch.setattr(validation, "DEALS", 99)
    false_alarms = {"spearman": 0, "pearson": 0}
    for seed in range(40):
        recs = routes_of_files(seed, lambda n, difficulty, level, numbers: 60 + level[n] + numbers.gauss(0, 10))
        for kind in false_alarms:
            false_alarms[kind] += validation.analyze(recs)["pooled"][kind][1] < 0.05
    assert max(false_alarms.values()) <= 6, f"significant without an effect in {false_alarms} of 40 samples"

    recs = routes_of_files(0, lambda n, difficulty, level, numbers: 80 - 6 * difficulty[n] + level[n] + numbers.gauss(0, 10))
    result = validation.analyze(recs)
    assert result["pooled"]["spearman"][0] < -0.4 and result["pooled"]["spearman"][1] < 0.05
    assert "consistent with the prune assumption" in validation.render_markdown(recs, result, None)
    expect(result["components"]["scenario"]["spearman"], (None, None), "a component that does not vary")


# Jobs are cut off or never started, so a campaign does not drive the same routes in every weather. The
# routes that were driven then gave the weather a small p-value, also if it made no difference.
def test_weather_is_compared_on_the_same_routes(monkeypatch):
    from tools import difficulty_validation as validation

    monkeypatch.setattr(validation, "DEALS", 99)

    def weather_part(seed, loss):
        """Harder routes were driven in the harder weathers only; loss: points per step of the weather."""
        numbers = random.Random(seed)
        recs = [{"agent": "tcp", "route": "file", "route_id": route, "weather": weather, "d_route": 1.0, "d_scenario": 0.0,
                 "d_weather": weather / 4, "score_composed": 90 - route - loss * weather + numbers.gauss(0, 10)}
                for weather in range(20) for route in range(40) if route < 20 + weather]
        result = validation.analyze(recs)
        expect(result["weather_per_agent"]["tcp"], result["components"]["weather"], "the only agent")
        assert "| weather, same route |" in validation.render_markdown(recs, result, None)
        return result["components"]["weather"]["spearman"]

    without_effect = [weather_part(seed, loss=0)[1] for seed in range(40)]
    assert sum(p < 0.05 for p in without_effect) <= 6, f"significant without an effect: {sorted(without_effect)[:10]}"
    correlation, p = weather_part(0, loss=1)
    assert correlation < -0.3 and p < 0.05, (correlation, p)


# The difficulties of two route files of the same length can differ in the 16th digit.
def test_equal_difficulties_share_a_rank():
    from tools import difficulty_validation as validation

    def correlation(*difficulties):
        recs = [{"route": n, "weather": 0, "score_composed": 10.0 * n, "d_route": d} for n, d in enumerate(difficulties)]
        return validation.correlate(recs, ("d_route",))["spearman"]

    expect(correlation(0.1 + 0.2, 0.3, 1.0), correlation(0.3, 0.3, 1.0), "correlation and p-value")


# "Multi-axis beats scalar on held-out log-loss: 6/6" was printed also where both were worse than
# predicting the mean failure rate every time.
def test_model_comparison_names_models_that_predict_nothing(monkeypatch, capsys):
    from tools import difficulty_model_comparison as comparison

    row = {"agent": "tcp", "geometry": "a", "weather": 0, "fail": 1.0}
    monkeypatch.setattr(comparison, "load", lambda *args, stats, **options: stats.update(missing_geometry=0) or [
        dict(row, fold=0), dict(row, fold=1)])
    monkeypatch.setattr(comparison, "describe_reconstruction", lambda stats: "")
    results = iter([dict(label="all-agents", ll_null=0.70, ll_sc=1.06, ll_mu=0.74, auc_sc=0.49, auc_mu=0.52),
                    dict(label="tcp", ll_null=0.70, ll_sc=0.72, ll_mu=0.66, auc_sc=0.55, auc_mu=0.60)])
    monkeypatch.setattr(comparison, "evaluate", lambda rows, label: next(results))
    assert comparison.main(["--csv", __file__, "--min-n", "1"]) == 0
    verdict = capsys.readouterr().out.split("VERDICT")[1]
    assert "better than the base failure rate on held-out log-loss: scalar 0/2, multi-axis 1/2 groups" in verdict
    assert "beats scalar on held-out log-loss    : 2/2" in verdict and "BOTH, and the base rate: 1/2" in verdict


# The whole analysis ran, and then the report could not be written.
def test_sensitivity_report_creates_its_directory(tmp_path):
    from tools import sensitivity_matrix

    harvest = tmp_path / "per_route_results.csv"
    with harvest.open("w", newline="") as target:
        rows = csv.writer(target)
        rows.writerow(["agent", "route_file", "route_id", "weather", "status"])
        for n in range(60):
            rows.writerow(["tcp", "routes_town01_tiny.xml", f"RouteScenario_{n % 5}", n % 21,
                           "Completed" if n % 3 else "Failed - Agent timed out"])
    report = tmp_path / "paper_artifacts/sensitivity_matrix.md"
    with contextlib.redirect_stdout(io.StringIO()):
        assert sensitivity_matrix.main(["--csv", str(harvest), "--out", str(report)]) == 0
    assert "tcp" in report.read_text()


# Audit #5: successful first launches belong to the boot count.
def test_boot_count_includes_initial_and_recovery(tmp_path, server):
    from tools.figure_data_export import build_L4

    pool = tmp_path / "carla_pool_node-A.log"
    worker = tmp_path / "worker_node-A_gpu0.log"
    with (
        patch.object(server, "is_port_open", return_value=False),
        patch.object(server, "start_one", return_value=123),
        patch.object(server, "_kill_gpu_server"),
        patch.object(server, "_wait_healthy", return_value=True),
    ):
        with pool.open("w") as f, contextlib.redirect_stdout(f):
            info = server.start_pool([0], 41000, 100, 5000)
            print(json.dumps({"started": info}, indent=2))
        with worker.open("w") as f, contextlib.redirect_stdout(f):
            rc = server.ensure(0, 41000, 100, 5000)
    assert info["0"]["listening"] and rc == 0
    build_L4(str(tmp_path / "worker_*.log"), tmp_path / "state", tmp_path)
    with (tmp_path / "figL4_server_boots_current.csv").open() as f:
        (row,) = csv.DictReader(f)
    expect(int(row["server_boots"]), 2, "one successful initial launch plus one recovery")


# Audit #6: infraction denominator is the driven road distance.
def test_infraction_rate_uses_driven_kilometres():
    from leaderboard.utils.statistics_manager import StatisticsManager
    from srunner.scenariomanager.traffic_events import TrafficEventType as T

    start, bend, end = (SimpleNamespace(x=x, y=y, z=0) for x, y in [(0, 0), (300, 0), (300, 400)])
    config = SimpleNamespace(trajectory=[start, end], index=0)
    planner = Mock()
    planner.trace_route.return_value = [
        (SimpleNamespace(transform=SimpleNamespace(location=loc)), 0) for loc in [start, bend, end]
    ]
    deps = {
        "agents.navigation.global_route_planner": SimpleNamespace(
            GlobalRoutePlanner=lambda dao: planner
        ),
        "agents.navigation.global_route_planner_dao": SimpleNamespace(GlobalRoutePlannerDAO=Mock()),
        "agents.navigation.local_planner": SimpleNamespace(RoadOption=Mock()),
    }
    world = Mock()
    world.get_map.return_value.to_opendrive.return_value = "<OpenDRIVE/>"
    with patch.dict(sys.modules, deps):
        from leaderboard.utils.route_manipulation import interpolate_trajectory

        _, interpolated = interpolate_trajectory(world, config.trajectory)
    assert [(tr.location.x, tr.location.y) for tr, _ in interpolated] == [(0, 0), (300, 0), (300, 400)]

    def event(kind):
        return SimpleNamespace(get_type=lambda: kind, get_message=lambda: "fixture")

    criteria = SimpleNamespace(
        list_traffic_events=[event(T.TRAFFIC_LIGHT_INFRACTION), event(T.ROUTE_COMPLETED)]
    )
    stats = StatisticsManager()
    stats.set_route("RouteScenario_0", 0)
    stats.set_scenario(
        SimpleNamespace(
            route=interpolated,
            timeout_node=SimpleNamespace(timeout=False),
            get_criteria=lambda: [criteria],
        )
    )
    record = stats.compute_route_statistics(config)
    assert record.scores["score_route"] == 100
    rate = stats.compute_global_statistics(1).infractions["red_light"]
    expect(rate, pytest.approx(1 / 0.7), "one red light on the independently measured 700 m road")


# Audit #5: boot count is scoped to the current allocation.
def test_previous_allocation_does_not_add_to_boot_count(tmp_path, server, monkeypatch):
    from tools.figure_data_export import build_L4

    worker = tmp_path / "worker_node-A_gpu0.log"
    # Mimic tee -a into the long-lived worker log and two allocation-specific logs.
    with (
        patch.object(server, "is_port_open", return_value=False),
        patch.object(server, "_kill_gpu_server"),
        patch.object(server, "start_one", return_value=1234),
        patch.object(server, "_wait_healthy", return_value=True),
    ):
        for allocation in ("105", "106"):
            monkeypatch.setenv("SLURM_JOB_ID", allocation)
            text = io.StringIO()
            with contextlib.redirect_stdout(text):
                assert server.ensure(0, 41000, 100, 5000) == 0
            (tmp_path / f"slurm-{allocation}.out").write_text(text.getvalue())
            with worker.open("a") as fp:
                fp.write(text.getvalue())
    build_L4(str(worker), tmp_path / "state", tmp_path)
    with (tmp_path / "figL4_server_boots_current.csv").open() as fp:
        count = sum(int(row["server_boots"]) for row in csv.DictReader(fp))
    expect(count, 1, "successful launches in allocation 106")


# The bundle has a copy of the harvest. Made in the harvest's own directory, it emptied the harvest.
def test_figure_data_beside_the_harvest(tmp_path):
    harvest = tmp_path / "per_route_results.csv"
    text = "job_id,attempt_id,agent,status\n1,a,tcp,Completed\n"
    harvest.write_text(text)
    (tmp_path / "job_queue.json").write_text('{"jobs": []}')
    subprocess.run([sys.executable, str(ROOT / "tools/figure_data_export.py"), "--state", str(tmp_path), "--logs", str(tmp_path),
                    "--harvest", str(harvest), "--out", str(tmp_path)], check=True, capture_output=True)
    expect(harvest.read_text(), text, "harvest")


# Audit #5: measured savings require measured boots for the supplied queue.
def test_queue_without_boot_log_does_not_claim_measurement(tmp_path):
    queue = tmp_path / "job_queue.json"
    queue.write_text(json.dumps({"jobs": [{"id": 1, "status": "completed", "duration": 100}]}))
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/gpu_hours_audit.py"),
            "--queue",
            str(queue),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    measured = [line for line in result.stdout.splitlines() if "persistence (measured" in line.lower()]
    expect(measured, [], "measured boot claims without a boot observation")
