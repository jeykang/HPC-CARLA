"""Campaign regressions that exercise the real scheduler and file formats without CARLA."""
import csv
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "scenario_runner"))

from leaderboard.utils import checkpoint_tools
from leaderboard.utils.statistics_manager import StatisticsManager
from manage_continuous import ContinuousManager, _attempt_checkpoint
from team_code import sensor_stager
from tools import difficulty_model_comparison as comparison
from tools import harvest_results
from tools.route_difficulty import DifficultyModel
from tools.route_geometry import geometry_ids


def checkpoint(n=1):
    return {"entry_status": "Finished", "_checkpoint": {
        "progress": [n, n], "records": [
            {"index": i, "route_id": "RouteScenario_%d" % i, "status": "Completed",
             "scores": {"score_composed": 100, "score_route": 100}} for i in range(n)]}}


@pytest.mark.parametrize("fault", ["record_count", "duplicate_index", "missing_data", "stale_attempt"])
def test_reject_inconsistent_completion(tmp_path, fault):
    data = checkpoint(2)
    manifest = {"attempt_id": "current"}
    if fault == "record_count":
        data["_checkpoint"]["progress"] = [1, 1]
    elif fault == "duplicate_index":
        data["_checkpoint"]["records"][1]["index"] = 0
    elif fault == "missing_data":
        data["entry_status"] = "Finished with missing data"
    else:
        manifest["attempt_id"] = "previous"
    (tmp_path / "results.json").write_text(json.dumps(data))
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    assert not _attempt_checkpoint(tmp_path, {"attempt_id": "current"})[0]


def test_atomic_checkpoint_keeps_previous_contents_and_mode(tmp_path):
    path = tmp_path / "results.json"
    checkpoint_tools.save_dict(str(path), checkpoint())
    path.chmod(0o640)
    with pytest.raises(TypeError):
        checkpoint_tools.save_dict(str(path), {"records": [object()]})
    assert json.loads(path.read_text()) == checkpoint()
    checkpoint_tools.save_dict(str(path), checkpoint(2))
    assert path.stat().st_mode & 0o777 == 0o640
    assert list(tmp_path.iterdir()) == [path]


def test_statistics_kilometres_and_failure_reason(tmp_path):
    stats = StatisticsManager()
    for i, (length, pct) in enumerate([(1000, 50), (250, 100)]):
        stats.set_route(str(i), i)
        config = SimpleNamespace(index=i, trajectory=[SimpleNamespace(x=x, y=0, z=0) for x in (0, length)])
        stats.set_scenario(SimpleNamespace(timeout_node=SimpleNamespace(timeout=True), get_criteria=lambda: []))
        record = stats.compute_route_statistics(config, failure="Agent crashed")
        assert record.status == "Failed - Agent crashed"
        record.scores["score_route"] = pct
        record.infractions["red_light"].append("light")
    overall = stats.compute_global_statistics(2)
    assert overall.infractions["red_light"] == pytest.approx(2 / 0.75)

    data = checkpoint(2)
    data["_checkpoint"]["records"][1]["index"] = 0
    path = tmp_path / "results.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Incomplete"):
        stats.save_global_record(overall, [], 2, str(path))
    assert json.loads(path.read_text())["entry_status"] == "Finished with missing data"


def test_final_shard_failure_preserves_frames_through_worker_cleanup(tmp_path, monkeypatch):
    stage = tmp_path / "stage"
    final_dir = str(tmp_path / "out")
    monkeypatch.setenv("HPC_CARLA_STAGE_ROOT", str(stage))
    stager = sensor_stager.SensorStager(final_dir, stage_root=str(stage))
    (Path(stager.dir_for("rgb")) / "image").write_bytes(b"frame")
    monkeypatch.setattr(sensor_stager.tarfile, "open", Mock(side_effect=OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        stager.finalize()
    ContinuousManager(tmp_path / "state")._purge_sensor_stage(final_dir)
    sensor_stager.SensorStager(final_dir, stage_root=str(stage))
    assert [path.read_bytes() for path in stage.glob("*.recovery-*/rgb/image")] == [b"frame"]
    assert not (Path(final_dir) / "shard_manifest.json").exists()


def test_legacy_geometry_and_grouped_folds(tmp_path):
    def xml(town, number, x):
        return (f'<routes><route id="{number}" town="{town}"><waypoint x="{x}" y="0" z="1"/>'
                '<waypoint x="3" y="4" z="1"/></route></routes>')

    names = ["routes_town07_a.xml", "routes_town07_b.xml", "routes_town10_b.xml"]
    for name, town, i, x in zip(names, ("Town07", "Town07", "Town10HD"), (1, 2, 3), ("0.0", "-0", "0")):
        (tmp_path / name).write_text(xml(town, i, x))
    path = tmp_path / "rows.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["route_file", "route_id", "status", "weather", "agent"])
        writer.writeheader()
        for i, name in enumerate(names, 1):
            writer.writerow(dict(route_file=name, route_id=f"RouteScenario_{i}", status="Completed",
                                 weather=i, agent=f"agent{i}"))
    rows = comparison.load(path, DifficultyModel(tmp_path, ROOT / "leaderboard/data/scenarios"))
    assert rows[0]["geometry"] == rows[1]["geometry"] != rows[2]["geometry"]
    assert rows[0]["fold"] == rows[1]["fold"]

    (tmp_path / "town07_all_scenarios.json").write_text(json.dumps({"available_scenarios": [{"Town02": []}]}))
    with pytest.raises(ValueError, match="no scenarios for Town07"):
        DifficultyModel(tmp_path, tmp_path, strict=True).route_terms(names[0])
    assert DifficultyModel(tmp_path, tmp_path).scenario_difficulty(names[0]) == 0
    with pytest.raises(FileNotFoundError):
        DifficultyModel(tmp_path, tmp_path / "mistyped").scenario_difficulty(names[0])
    town03 = geometry_ids(ROOT / "leaderboard/data/training_routes/routes_town03_tiny.xml")
    assert (len(town03), len(set(town03.values()))) == (442, 104)


@pytest.mark.parametrize("valid", [True, False])
def test_worker_attempt_isolation_and_seed(tmp_path, monkeypatch, valid):
    # Use a listening socket for the pre-flight probe and a stand-in evaluator
    # that takes a real child-side lease across the scheduler's normal run path.
    dataset = tmp_path / "dataset"
    state = tmp_path / "state"
    monkeypatch.setenv("PROJECT_ROOT", str(ROOT))
    monkeypatch.setenv("DATASET_DIR", str(dataset))
    monkeypatch.setenv("RUN_SEED", "407")
    manager = ContinuousManager(state)
    name = "routes_town07_tiny.xml"
    assert manager.reset_queue(["tcp"], [14], [name]) == 1
    run = dataset / "tcp/weather_14/map_07/routes_town07_tiny"
    (run / "shards").mkdir(parents=True)
    (run / "shards/old.tar").write_bytes(b"previous")

    fixture = tmp_path / "fixture.json"
    data = checkpoint()
    if not valid:
        data["entry_status"] = "Finished with missing data"
    fixture.write_text(json.dumps(data))
    # Reclaim while the worker is evaluating, even with a zero stale threshold.
    evaluator = tmp_path / "evaluate.py"
    evaluator.write_text(
        "import sys, shutil\nfrom manage_continuous import ContinuousManager\n"
        "assert sys.argv[3:] == ['407', '407']\n"
        f"assert ContinuousManager({str(state)!r}).reclaim_stale(0) == (0, 0)\n"
        "shutil.copyfile(sys.argv[1], sys.argv[2])\n")
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    monkeypatch.setenv("EVAL_CMD_TEMPLATE", f'"{sys.executable}" "{evaluator}" "{fixture}" "{{CHECKPOINT}}" {{TM_SEED}} {{PROVIDER_SEED}}')
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        rc = manager.run_next_job(port=listener.getsockname()[1])
    assert (rc == 0) == valid
    job, = json.loads(manager.queue_file.read_text())["jobs"]
    assert job["status"] == ("completed" if valid else "failed")
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["attempt_id"] == job["attempt_id"]
    assert manifest["seed"] == job["effective_seed"] == 407
    assert not (run / "shards").exists()
    archived, = (dataset / ".previous_attempts").rglob("old.tar")
    assert archived.read_bytes() == b"previous"
    rows, _ = harvest_results.harvest([job], dataset)
    assert rows[0]["seed"] == 407 and rows[0]["route_geometry_id"]
    assert harvest_results.harvest([dict(job, attempt_id="old")], dataset)[0] == []


def test_active_lease_blocks_reset_and_reclaim(tmp_path, monkeypatch):
    monkeypatch.setenv("PROJECT_ROOT", str(ROOT))
    manager = ContinuousManager(tmp_path / "state")
    route = "routes_town07_tiny.xml"
    manager.reset_queue(["tcp"], [0], [route])
    data = json.loads(manager.queue_file.read_text())
    data["jobs"][0]["status"] = "running"
    manager.queue_file.write_text(json.dumps(data))
    with manager._attempt_lock(0) as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        assert manager.reclaim_stale(0) == (0, 0)
        with pytest.raises(RuntimeError, match="Cannot reset"):
            manager.reset_queue(["tcp"], [0], [route])
    assert manager.reclaim_stale(0) == (0, 1)


# A damaged queue ends every other command, and `reset` as well, which is there to replace it.
@pytest.mark.parametrize("damaged", ['{"jobs": [', '{"jobs": [{"status": "running"}]}', '{}'])
def test_a_damaged_queue_can_be_replaced(tmp_path, monkeypatch, damaged):
    monkeypatch.setenv("PROJECT_ROOT", str(ROOT))
    monkeypatch.setattr("manage_continuous.time.sleep", lambda seconds: None)    # between two reads of it
    manager = ContinuousManager(tmp_path / "state")
    manager.queue_file.write_text(damaged)
    with manager._attempt_lock(7) as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        with pytest.raises(RuntimeError, match="Cannot reset while workers own"):
            manager.reset_queue(["tcp"], [0], ["routes_town07_tiny.xml"])
        assert manager.queue_file.read_text() == damaged
    assert manager.reset_queue(["tcp"], [0], ["routes_town07_tiny.xml"]) == 1
    assert [job["status"] for job in json.loads(manager.queue_file.read_text())["jobs"]] == ["pending"]
    kept, = (tmp_path / "state" / "previous_queues").iterdir()
    assert (kept / "job_queue.json").read_text() == damaged


def cut_off_while_it_was_recorded(tmp_path, monkeypatch):
    """A campaign whose only job was completed. The process was killed while it recorded that."""
    monkeypatch.setenv("PROJECT_ROOT", str(ROOT))
    monkeypatch.setattr("manage_continuous.time.sleep", lambda seconds: None)
    manager = ContinuousManager(tmp_path / "state")
    manager.reset_queue(["tcp"], [0], ["routes_town07_tiny.xml"])
    queue = json.loads(manager.queue_file.read_text())
    done = dict(queue["jobs"][0], status="completed", attempt_id="first", node="node-A", gpu=0, duration=60)
    queue["jobs"][0].update(status="running", attempt_id="first")
    manager.queue_file.write_text(json.dumps(queue))
    with patch.object(manager, "_publish_terminal"):
        manager._commit_terminal(queue, [done], [done])
    assert manager.journal.exists()
    return manager


# `reset` then carried the record out on the queue that it was there to replace, and could not
# replace a damaged one. The job numbers of a new queue begin at 0 again: carried out there,
# the record would settle a job that was never driven.
def test_reset_carries_out_what_was_being_recorded(tmp_path, monkeypatch):
    manager = cut_off_while_it_was_recorded(tmp_path, monkeypatch)
    assert manager.reset_queue(["tcp"], [0], ["routes_town07_tiny.xml"]) == 1
    kept, = (tmp_path / "state" / "previous_queues").iterdir()
    assert [job["status"] for job in json.loads((kept / "job_queue.json").read_text())["jobs"]] == ["completed"]
    assert [job["attempt_id"] for job in json.loads((kept / "completed_jobs.json").read_text())["jobs"]] == ["first"]
    assert [job["status"] for job in json.loads(manager.queue_file.read_text())["jobs"]] == ["pending"]


@pytest.mark.parametrize("name", ["job_queue.json", "completed_jobs.json", ".terminal-commit.json"])
@pytest.mark.parametrize("damaged", ["{", '{"jobs": 1}', None])
def test_reset_replaces_a_queue_whose_records_are_damaged(tmp_path, monkeypatch, capsys, name, damaged):
    manager = cut_off_while_it_was_recorded(tmp_path, monkeypatch)
    path = manager.state_dir / name
    if damaged is None:
        path.unlink()
    else:
        path.write_text(damaged)
    assert manager.reset_queue(["tcp"], [0], ["routes_town07_tiny.xml"]) == 1
    if damaged is not None:
        assert str(path) in capsys.readouterr().out
        kept, = (tmp_path / "state" / "previous_queues").iterdir()
        assert (kept / name).read_text() == damaged and (kept / ".terminal-commit.json").exists()
    assert not manager.journal.exists()
    assert manager.reclaim_stale(0) == (0, 0)
    assert [job["status"] for job in json.loads(manager.queue_file.read_text())["jobs"]] == ["pending"]
    assert json.loads(manager.completed_file.read_text()) == {"jobs": []}


# Every other command ended with "Expecting value: line 1 column 1" and named no file.
@pytest.mark.parametrize("name", ["completed_jobs.json", ".terminal-commit.json"])
def test_a_damaged_record_is_named(tmp_path, monkeypatch, name):
    manager = cut_off_while_it_was_recorded(tmp_path, monkeypatch)
    (manager.state_dir / name).write_text("")
    with pytest.raises(ValueError, match=f"{name} is damaged: .*`reset`"):
        manager.reclaim_stale(0)


def test_launcher_checks_selected_image_before_reset_and_propagates_failures(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    for name in ("continuous_collection_persistent.sh", "persistent_carla_worker.sh",
                 "carla_server_manager.py", "carla_health_manager.py", "leaderboard/team_code/consolidated_agent.py"):
        path = project / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text((ROOT / name).read_text())
    reset = project / "manage_continuous.py"
    reset.write_text("raise SystemExit(23)")
    sif = tmp_path / "external image.sif"
    state = project / "collection_state"
    state.mkdir()
    original = '{"jobs": []}'
    (state / "job_queue.json").write_text(original)
    submit = tmp_path / "sbatch"
    submit.write_text("#!/bin/sh\necho 'submission rejected' >&2\nexit 17\n")
    submit.chmod(0o755)
    env = dict(os.environ, PATH=str(tmp_path) + os.pathsep + os.environ["PATH"])
    command = [sys.executable, str(ROOT / "continuous_cli.py"), "--project-root", str(project),
               "start", "--slurm", "--sif", str(sif)]
    result = subprocess.run(command + ["--reset"], capture_output=True, text=True, env=env)
    assert result.returncode and "Missing required files" in result.stdout
    assert (state / "job_queue.json").read_text() == original
    sif.touch()
    result = subprocess.run(command + ["--reset"], capture_output=True, text=True, env=env)
    assert result.returncode and "prerequisites found" in result.stdout
    assert not list((project / "logs").glob("slurm_submission*.sh"))
    result = subprocess.run(command, capture_output=True, text=True, env=env)
    assert result.returncode and "submission rejected" in result.stdout


def test_weather_resolved_when_parsing_route(tmp_path, monkeypatch):
    import importlib.util
    from unittest.mock import MagicMock

    # Only the CARLA bindings and the navigation library need stand-ins here.
    import carla
    weather_type = MagicMock()
    weather_type.side_effect = lambda *args, **kw: SimpleNamespace(
        sun_altitude_angle=args[5] if args else kw.get("sun_altitude_angle", 0))
    monkeypatch.setattr(carla, "WeatherParameters", weather_type)
    monkeypatch.setattr(carla, "Location", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setitem(sys.modules, "agents.navigation.local_planner", SimpleNamespace(RoadOption=Mock()))
    spec = importlib.util.spec_from_file_location("test_route_parser", ROOT / "leaderboard/leaderboard/utils/route_parser.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    route = tmp_path / "route.xml"
    route.write_text('<routes><route id="0" town="Town07"><weather sun_altitude_angle="50"/>'
                     '<waypoint x="1" y="2" z="0"/></route></routes>')
    parser = module.RouteParser
    for key in ("WEATHER_INDEX", "WEATHER", "WEATHERS"):
        monkeypatch.delenv(key, raising=False)
    assert parser.parse_routes_file(route, "")[0].weather.sun_altitude_angle == 50
    monkeypatch.setenv("WEATHER_INDEX", "20")
    assert parser.parse_routes_file(route, "")[0].weather.sun_altitude_angle == -90
    monkeypatch.setenv("WEATHER_INDEX", "21")
    with pytest.raises(ValueError, match="out of range"):
        parser.parse_routes_file(route, "")
    with pytest.raises(ValueError, match="No scenario annotations for Town07"):
        parser.scan_route_for_scenarios("Town07", [], {"Town02": []})
    assert parser.scan_route_for_scenarios("Town07", [], {}) == ({}, {})


@pytest.mark.parametrize("agent_error", [True, False])
def test_evaluator_checkpoints_tick_errors_and_uses_night_lights(tmp_path, monkeypatch, agent_error):
    import importlib.util
    from unittest.mock import MagicMock
    import carla

    # Keep the real evaluator and statistics manager. Substitute its CARLA,
    # scenario-runner and package-version interfaces to exercise the route lifecycle.
    class AgentError(Exception):
        pass

    vehicle = Mock()
    scenario = Mock(ego_vehicles=[vehicle])
    scenario.scenario.timeout_node.timeout = False
    scenario.scenario.get_criteria.return_value = []
    dependencies = {
        "srunner.scenariomanager.carla_data_provider": {},
        "srunner.scenariomanager.timer": {"GameTime": Mock()},
        "srunner.scenariomanager.watchdog": {"Watchdog": Mock()},
        "leaderboard.scenarios.scenario_manager": {"ScenarioManager": Mock(), "MapMissing": LookupError},
        "leaderboard.scenarios.route_scenario": {"RouteScenario": Mock(return_value=scenario)},
        "leaderboard.envs.sensor_interface": {"SensorInterface": Mock(), "SensorConfigurationInvalid": ValueError},
        "leaderboard.autoagents.agent_wrapper": {"AgentWrapper": Mock(), "AgentError": AgentError},
        "leaderboard.utils.route_indexer": {"RouteIndexer": Mock()},
        "pkg_resources": {}, "distutils.version": {"LooseVersion": str},
    }
    for name, symbols in dependencies.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**symbols))
    monkeypatch.setattr(carla, "VehicleLightState", int)
    spec = importlib.util.spec_from_file_location("test_evaluator", ROOT / "leaderboard/leaderboard/leaderboard_evaluator.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ev = object.__new__(module.LeaderboardEvaluator)
    ev.statistics_manager = StatisticsManager()
    ev._agent_watchdog = Mock()
    ev.module_agent = SimpleNamespace(get_entry_point=lambda: "Agent", Agent=Mock())
    ev.sensors = ["already validated"]
    ev._load_and_wait_for_world = Mock()
    ev._prepare_ego_vehicles = Mock()
    ev._vehicle_lights = 3
    ev.world = Mock()
    ev._cleanup = Mock()
    ev.manager = MagicMock(scenario_duration_system=1, scenario_duration_game=1)
    ev.manager.run_scenario.side_effect = AgentError() if agent_error else RuntimeError()
    args = SimpleNamespace(checkpoint=str(tmp_path / "results.json"), agent_config="", debug=0, record="")
    config = SimpleNamespace(index=0, name="RouteScenario_0", repetition_index=0, town="Town07",
                             weather=SimpleNamespace(sun_altitude_angle=-90), ego_vehicles=[], trajectory=[])
    if agent_error:
        ev._load_and_run_scenario(args, config)
    else:
        with pytest.raises(SystemExit):
            ev._load_and_run_scenario(args, config)
    data = json.loads(Path(args.checkpoint).read_text())
    record, = data["_checkpoint"]["records"]
    assert record["status"] == ("Failed - Agent crashed" if agent_error else "Failed - Simulation crashed")
    assert data["entry_status"] == ("Started" if agent_error else "Crashed")
    ev.manager.stop_scenario.assert_called_once_with()
    vehicle.set_light_state.assert_called_once_with(3)


def test_orphaned_evaluator_keeps_lease_until_checkpoint_is_written(tmp_path, monkeypatch):
    import time

    def wait_until(predicate):
        deadline = time.monotonic() + 8
        while not predicate():
            if time.monotonic() >= deadline:
                pytest.fail("timed out waiting for child process")
            time.sleep(0.02)

    monkeypatch.setenv("PROJECT_ROOT", str(ROOT))
    monkeypatch.setenv("DATASET_DIR", str(tmp_path / "dataset"))
    state = tmp_path / "state"
    manager = ContinuousManager(state)
    manager.reset_queue(["tcp"], [0], ["routes_town07_tiny.xml"])
    # Exercise migration of a pre-cache queue as well as child-side ownership.
    data = json.loads(manager.queue_file.read_text())
    del data["route_difficulty"]
    manager.queue_file.write_text(json.dumps(data))
    ready, release = tmp_path / "ready", tmp_path / "release"
    evaluator = tmp_path / "evaluate.py"
    evaluator.write_text(
        "import os, sys, time\nfrom pathlib import Path\n"
        "os.closerange(3, 1024)\n"
        f"Path({str(ready)!r}).touch()\n"
        "deadline = time.monotonic() + 10\n"
        f"while not Path({str(release)!r}).exists() and time.monotonic() < deadline: time.sleep(0.02)\n"
        f"Path(sys.argv[1]).write_text({json.dumps(checkpoint())!r})\n")
    monkeypatch.setenv("EVAL_CMD_TEMPLATE", f'"{sys.executable}" "{evaluator}" "{{CHECKPOINT}}"')
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        worker = subprocess.Popen([sys.executable, str(ROOT / "manage_continuous.py"), "--state-dir",
                                   str(state), "run", "--port", str(listener.getsockname()[1])])
        try:
            wait_until(ready.exists)
            worker.kill()
            worker.wait(timeout=5)
            assert manager.reclaim_stale(0) == (0, 0)
            job, = json.loads(manager.queue_file.read_text())["jobs"]
            assert job["status"] == "running"
        finally:
            release.touch()
            if worker.poll() is None:
                worker.kill()
                worker.wait(timeout=5)
    wait_until(lambda: not manager._attempt_is_live(job))
    assert manager.reclaim_stale(0) == (1, 0)
    assert "routes_town07_tiny.xml" in json.loads(manager.queue_file.read_text())["route_difficulty"]
