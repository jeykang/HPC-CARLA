"""The analysis tools and the paths they are given."""

import csv
import importlib.util
import json
import os
import subprocess
import sys
import tarfile
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from audit_support import ROOT, ROUTE, checkpoint, evaluate, expect, read_jobs, write_jobs

ROUTES, SCENARIOS = ROOT / "leaderboard/data/training_routes", ROOT / "leaderboard/data/scenarios"
HARVEST = "harvest/per_route_results.csv"
GPU = "state/metrics/node/node-A/gpu.jsonl"


def run(words, where, **environment):
    return subprocess.run([sys.executable, str(ROOT / words[0]), *words[1:]], cwd=where, capture_output=True, text=True,
                          env=dict(os.environ, **environment))


def contents(directory):
    return {str(path.relative_to(directory)): path.read_bytes() for path in sorted(directory.rglob("*")) if path.is_file()}


@pytest.fixture
def campaign(manager, tmp_path):
    """The directory of a finished campaign, with all that the tools read."""
    assert manager.reset_queue(["tcp"], [0, 5, 14], [ROUTE]) == 3
    data = checkpoint(4, 4)
    for number, record in enumerate(data["_checkpoint"]["records"]):
        record.update(status=["Completed", "Failed - Agent got blocked"][number % 2],
                      meta={"duration_game": 50, "duration_system": 100})
    for _ in range(3):
        assert evaluate(manager, data) == 0
    completed = read_jobs(manager.completed_file)
    write_jobs(manager.completed_file, [dict(job, duration=60) for job in completed])

    gpu = tmp_path / GPU
    gpu.parent.mkdir(parents=True, exist_ok=True)
    gpu.write_text("".join(json.dumps({"ts": f"2026-12-24T01:0{minute}:00Z", "index": 0, "util_sm": 50}) + "\n" for minute in range(9)))
    (tmp_path / "logs").mkdir(exist_ok=True)
    (tmp_path / "logs/worker.log").write_text("Ratio (Game Time / System Time) | 0.250\n")
    shards = next((tmp_path / "dataset").rglob("results.json")).parent / "shards"
    shards.mkdir()
    (tmp_path / "frame").write_bytes(b"1")
    with tarfile.open(shards / "shard_00000.tar", "w") as tar:
        tar.add(tmp_path / "frame", "rgb/0001.png")
    (tmp_path / "agent.yaml").write_text((ROOT / "leaderboard/team_code/configs/tcp.yaml").read_text())
    (tmp_path / "town.xodr").write_text('<OpenDRIVE><header/><road length="100" junction="-1"/><junction/></OpenDRIVE>')
    (tmp_path / "out").mkdir()

    result = run(["tools/harvest_results.py", "--out-dir", "harvest"], tmp_path)
    assert result.returncode == 0, result.stderr
    (tmp_path / "features.csv").write_text("route_file,route_id,n_distinct_junctions,scenario_exposure\n" + "".join(
        f"{ROUTE},{number},{number},1\n" for number in range(4)))
    return tmp_path


draws = pytest.mark.skipif(not importlib.util.find_spec("matplotlib"), reason="needs matplotlib")


# With a mistyped path these tools replaced the files of an earlier run by empty ones, or reported
# success on nothing: a table without rows, an INDEX of empty tables, "unpacked 0 routes".
# The paths that a command reads are in brackets; each of them is mistyped once.
@pytest.mark.parametrize("command", [
    f"tools/harvest_results.py --queue [state/job_queue.json] --dataset-dir [dataset] --routes-dir [{ROUTES}] --out-dir harvest",
    "tools/classify_outcomes.py --dataset [dataset] --state-root [state] --json out/outcomes.json",
    "tools/classify_outcomes.py --paths [state/job_queue.json]",
    "tools/verification_report.py --dataset [dataset] --state-root [state] --outdir out --ts now",
    "tools/paper_artifacts.py --dataset [dataset] --state-root [state] --outdir out",
    f"tools/figure_data_export.py --state [state] --logs [logs] --harvest [{HARVEST}] --out out",
    f"tools/difficulty_validation.py --state-root [state] --routes-dir [{ROUTES}] --scenarios-dir [{SCENARIOS}] --outdir out",
    f"tools/difficulty_validation.py --per-route [{HARVEST}] --project-root [{ROOT}] --outdir out",
    f"tools/difficulty_model_comparison.py --csv [{HARVEST}] --route-features [features.csv] --routes-dir [{ROUTES}] "
    f"--scenarios-dir [{SCENARIOS}] --min-n 1",
    f"tools/sensitivity_matrix.py --csv [{HARVEST}] --route-features [features.csv] --routes-dir [{ROUTES}] "
    f"--scenarios-dir [{SCENARIOS}] --min-n 1 --out out/sensitivity_matrix.md",
    "tools/gpu_hours_audit.py --queue [state/job_queue.json] --completed [state/completed_jobs.json]",
    f"tools/downsample_gpu_metrics.py -i [{GPU}] -o out/small.csv",
    "tools/parse_sim_ratio.py [logs/worker.log]",
    "tools/unpack_shards.py --recursive [dataset]",
    "tools/validate_config.py [agent.yaml]",
    "tools/map_density.py [town.xodr]",
    "export_metrics.py --state-dir [state] --out-prefix out/metrics",
    pytest.param(f"tools/plot_gpu_util.py --input [{GPU}] --out out/load.png --csv out/load.csv", marks=draws),
    pytest.param("topo_map.py --dataset-root [dataset] --agent [tcp] --town [town07] --outdir out", marks=draws),
    pytest.param(f"genfig.py --state-root [state] --dataset-root [dataset] --scores [{HARVEST}] --outdir out --force "
                 f"--only 6 8 topology", marks=draws),
], ids=lambda command: command.split()[0])
def test_a_mistyped_path_is_an_error_and_changes_nothing(campaign, command):
    words = command.split()
    good = [word.strip("[]") for word in words]
    result = run(good, campaign)
    assert result.returncode == 0, result.stdout + result.stderr
    before = contents(campaign)
    for position, word in enumerate(words):
        if word.startswith("["):
            result = run([*good[:position], "mistyped", *good[position + 1:]], campaign)
            said = result.stdout + result.stderr
            assert result.returncode != 0 and "mistyped" in said and "Traceback" not in said, f"{word}: {said}"
            expect(sorted(set(contents(campaign).items()) ^ set(before.items())), [], f"files changed after {word} was mistyped")


# Started outside the project, these tools did not find the route files. They then took every route for
# one without junctions and scenarios, or for one that is driven once, and said nothing.
@pytest.mark.parametrize("command", [
    "tools/difficulty_validation.py --no-write --per-route",
    "tools/difficulty_model_comparison.py --csv",
    "tools/sensitivity_matrix.py --no-write --csv",
])
def test_statistics_find_the_route_files(tmp_path, monkeypatch, command):
    monkeypatch.delenv("PROJECT_ROOT")
    harvest = tmp_path / "per_route_results.csv"      # like those of July and August 2026, without route_geometry_id
    rows = [("tcp", route, f"RouteScenario_{number}", weather, "Failed" if number * weather % 7 > 3 else "Completed", number)
            for route in ("routes_town03_tiny.xml", ROUTE) for number in range(40) for weather in (0, 5, 14)]
    harvest.write_text("\n".join(",".join(map(str, row)) for row in [
        ("agent", "route_file", "route_id", "weather", "status", "score_composed"), *rows]))
    words = [*command.split(), str(harvest)]
    inside, outside = run(words, ROOT), run(words, tmp_path)
    assert inside.returncode == 0, inside.stderr
    expect(outside.stdout, inside.stdout, "output outside the project")

    (tmp_path / "empty").mkdir()
    result = run([*words, "--routes-dir", "empty"], tmp_path)
    assert result.returncode == 1 and "with --routes-dir" in result.stderr, result.stderr


# Unless told otherwise, it added the attempts of the campaign of July 2026 where these were at hand.
def test_gpu_hours_are_those_of_the_queue(campaign):
    (campaign / "collection_state").mkdir()
    archive = campaign / "state/completed_jobs.json"
    write_jobs(campaign / "collection_state/completed_jobs.prezerowsmoke_20260715.json",
               [dict(job, attempt_id="of July") for job in read_jobs(archive)])
    result = run(["tools/gpu_hours_audit.py", "--queue", "state/job_queue.json"], campaign)
    assert "ATTEMPTS EXECUTED (terminal) = 3 " in result.stdout, result.stdout
    # A copy of a queue goes with the copy of the archive that has the same ending.
    for path in (archive, campaign / "state/job_queue.json"):
        path.rename(path.with_suffix(".smoke.json"))
    expect(run(["tools/gpu_hours_audit.py", "--queue", "state/job_queue.smoke.json"], campaign).stdout, result.stdout, "of the copy")


# The table of an earlier run was replaced by its first line if no town had a map, or no route was found.
# The road networks can also come from the image, in which those of all towns are.
# The tool needs CARLA's Python module. Here a stand-in drives each route as one straight line.
@pytest.mark.parametrize("maps", ["carla_maps/OpenDrive", "image"])
def test_route_density_without_maps_or_routes(tmp_path, monkeypatch, maps):
    def waypoint(location):
        return SimpleNamespace(is_junction=False, transform=SimpleNamespace(location=location, rotation=SimpleNamespace(yaw=0.0)))

    planner = SimpleNamespace(setup=Mock(), trace_route=lambda start, end: [(waypoint(start), None), (waypoint(end), None)])
    monkeypatch.chdir(tmp_path)
    (tmp_path / "routes").mkdir()
    (tmp_path / "routes/routes_town07_line.xml").write_text(
        '<routes><route id="4" town="Town07"><waypoint x="0" y="0" z="0"/><waypoint x="30" y="40" z="0"/></route></routes>')
    table = tmp_path / "table.csv"
    table.write_text("of an earlier run")

    def density(routes):
        monkeypatch.setattr(sys, "argv", ["route_map_density.py", "--routes-dir", routes, "--scenarios-dir", str(SCENARIOS), "--out", "table.csv"])
        with patch.dict(sys.modules, {
            "carla": SimpleNamespace(Map=Mock(), Location=lambda x, y, z: SimpleNamespace(x=x, y=y, z=z)),
            "agents.navigation.global_route_planner": SimpleNamespace(GlobalRoutePlanner=lambda dao: planner),
            "agents.navigation.global_route_planner_dao": SimpleNamespace(GlobalRoutePlannerDAO=Mock()),
            "leaderboard.utils.route_parser": SimpleNamespace(RouteParser=SimpleNamespace(
                parse_annotations_file=Mock(), scan_route_for_scenarios=lambda *route: ([], ["one trigger"]))),
        }):
            from tools import route_map_density

            expect(route_map_density.XODR_DIRS[0], "carla_maps/OpenDrive", "folder that comes first")
            monkeypatch.setattr(route_map_density, "XODR_DIRS", ("carla_maps/OpenDrive", str(tmp_path / "image")))
            route_map_density.main()

    with pytest.raises(SystemExit, match="whose town has a map"):
        density("routes")
    with pytest.raises(SystemExit):
        density("mistyped")
    expect(table.read_text(), "of an earlier run", "table")
    folder = tmp_path / maps
    folder.mkdir(parents=True)
    (folder / "Town07.xodr").write_text("<OpenDRIVE/>")
    density("routes")
    with table.open(newline="") as source:
        row, = csv.DictReader(source)
    expect((row["route_file"], row["route_id"], row["path_len_m"], row["n_distinct_junctions"], row["scenario_exposure"]),
           ("routes_town07_line.xml", "4", "50.0", "0", "1"), "the route's row")
