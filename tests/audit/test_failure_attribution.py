import contextlib
import errno
import importlib.util
import io
import json
import signal
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock, patch

import pytest
from audit_support import ROOT, ROUTE, evaluate, expect


# Audit #2: simulator watchdog stalls are infrastructure failures.
def test_expiry_during_stalled_world_is_infrastructure(tmp_path):
    from leaderboard.utils.statistics_manager import StatisticsManager
    from srunner.scenariomanager.watchdog import Watchdog

    from tools.classify_outcomes import classify_results

    provider, world = Mock(), Mock()
    provider.get_world.return_value = world
    timer = Mock()
    timer.get_time.return_value = 1.0
    wrapped_world = Mock()
    wrapped_world.ego_vehicles = [Mock()]
    wrapped_world.scenario.get_criteria.return_value = []
    wrapped_world.scenario.timeout_node.timeout = False
    deps = {
        "carla": MagicMock(),
        "py_trees": MagicMock(),
        "srunner.scenariomanager.carla_data_provider": NS(CarlaDataProvider=provider),
        "srunner.scenariomanager.timer": NS(GameTime=timer),
        "leaderboard.autoagents.agent_wrapper": NS(AgentWrapper=Mock(), AgentError=ValueError),
        "leaderboard.envs.sensor_interface": NS(
            SensorInterface=Mock(), SensorReceivedNoData=EOFError, SensorConfigurationInvalid=TypeError
        ),
        "leaderboard.scenarios.route_scenario": NS(RouteScenario=Mock(return_value=wrapped_world)),
        "leaderboard.utils.route_indexer": NS(RouteIndexer=Mock()),
        "leaderboard.utils.result_writer": NS(ResultOutputProvider=Mock()),
        "pkg_resources": Mock(),
        "distutils.version": NS(LooseVersion=str),
    }
    with patch.dict(sys.modules, deps):
        from leaderboard.leaderboard_evaluator import LeaderboardEvaluator
        from leaderboard.scenarios.scenario_manager import ScenarioManager

        saved_handler = signal.getsignal(signal.SIGINT)
        try:
            ev = object.__new__(LeaderboardEvaluator)
            ev.statistics_manager = StatisticsManager()
            ev.manager = ScenarioManager(600, False)
            ev._agent_watchdog = Watchdog(600)
            ev.module_agent = NS(get_entry_point=lambda: "Policy", Policy=Mock())
            ev.sensors = ["already validated"]
            ev._load_and_wait_for_world = Mock()
            ev._prepare_ego_vehicles = Mock()
            ev.world, ev.traffic_manager = world, Mock()
            signal.signal(signal.SIGINT, ev._signal_handler)

            # The RPC boundary is answering but exposes no advancing clock.
            # Trigger the timer's real expiry callback at this snapshot instead
            # of sleeping for ten minutes. This sends a real SIGINT to this interpreter.
            def stalled_world():
                if world.get_snapshot.call_count > 1:
                    pytest.fail("scenario continued ticking after watchdog expiry")
                ev.manager._watchdog._event()

            world.get_snapshot.side_effect = stalled_world
            config = NS(
                index=0,
                name="RouteScenario_0",
                repetition_index=0,
                town="Town07",
                weather=NS(sun_altitude_angle=45),
                ego_vehicles=[],
                trajectory=[],
            )
            path = tmp_path / "results.json"
            args = NS(checkpoint=str(path), agent_config="", debug=0, record="")
            with contextlib.redirect_stdout(io.StringIO()):
                try:
                    ev._load_and_run_scenario(args, config)
                except SystemExit:
                    pass
            assert not ev.manager.get_running_status(), "watchdog did not expire"
            data = json.loads(path.read_text())
            info = classify_results(data)
            expect(
                info["outcomes"]["infra_fail"],
                1,
                f"{data['_checkpoint']['records'][0]['status']!r} -> {dict(info['outcomes'])}",
            )
        finally:
            signal.signal(signal.SIGINT, saved_handler)


# Audit #2: policy exceptions fail the enclosing job.
def test_policy_exception_fails_job(tmp_path, manager):
    from leaderboard.utils.statistics_manager import StatisticsManager

    from tools import harvest_results as hr

    class AgentError(Exception):
        pass

    config = NS(
        name="RouteScenario_0",
        trajectory=[],
        weather=NS(sun_altitude_angle=50),
        town="Town07",
        ego_vehicles=[],
    )
    scenario = Mock()
    scenario.scenario.get_criteria.return_value = []
    scenario.scenario.timeout_node.timeout = False
    deps = {
        "dictor": NS(dictor=Mock()),
        "srunner.scenarioconfigs.route_scenario_configuration": NS(RouteScenarioConfiguration=Mock()),
        "leaderboard.utils.route_parser": NS(RouteParser=NS(parse_routes_file=lambda *args: [config])),
        "carla": NS(),
        "pkg_resources": NS(),
        "distutils.version": NS(LooseVersion=str),
        "srunner.scenariomanager.carla_data_provider": NS(),
        "srunner.scenariomanager.timer": NS(GameTime=Mock()),
        "srunner.scenariomanager.watchdog": NS(Watchdog=Mock()),
        "leaderboard.scenarios.scenario_manager": NS(ScenarioManager=Mock(), MapMissing=LookupError),
        "leaderboard.scenarios.route_scenario": NS(RouteScenario=Mock(return_value=scenario)),
        "leaderboard.envs.sensor_interface": NS(
            SensorInterface=Mock(), SensorConfigurationInvalid=ValueError
        ),
        "leaderboard.autoagents.agent_wrapper": NS(AgentWrapper=Mock(), AgentError=AgentError),
    }

    def run(checkpoint_path):
        with patch.dict(sys.modules, deps):
            spec = importlib.util.spec_from_file_location(
                "targeted_evaluator", ROOT / "leaderboard/leaderboard/leaderboard_evaluator.py"
            )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            evaluator = object.__new__(mod.LeaderboardEvaluator)
            evaluator.statistics_manager = StatisticsManager()
            evaluator._agent_watchdog = Mock()
            evaluator.sensors = ["validated"]
            evaluator.sensor_icons = []
            evaluator.world = Mock()
            evaluator.module_agent = NS(get_entry_point=lambda: "Agent", Agent=Mock())
            evaluator._load_and_wait_for_world = Mock()
            evaluator._prepare_ego_vehicles = Mock()
            evaluator._cleanup = Mock()
            evaluator.manager = Mock(scenario_duration_game=1, scenario_duration_system=1)
            evaluator.manager.run_scenario.side_effect = AgentError("synthetic policy failure")
            args = NS(
                routes=ROUTE,
                scenarios="",
                repetitions=1,
                resume=False,
                agent_config="",
                checkpoint=checkpoint_path,
                record="",
                debug=0,
            )
            with contextlib.redirect_stderr(io.StringIO()):
                try:
                    evaluator.run(args)
                except SystemExit as exc:
                    return exc.code
            return 0

    evaluate(manager, run)
    (job,) = json.loads(manager.queue_file.read_text())["jobs"]
    saved = json.loads(Path(hr.results_path_for(tmp_path / "dataset", job)).read_text())
    assert saved["_checkpoint"]["records"][0]["status"] == "Failed - Agent crashed"
    expect(job["status"], "failed", "enclosing job status after a recorded policy exception")


# A print() raises when the log disk is full. The leaderboard took that for a crash of
# the agent or of the simulator, on every route of every job.
def test_full_log_disk_does_not_fail_the_routes(monkeypatch):
    driven = []

    class Evaluator:
        def __init__(self, *_args):
            pass

        def run(self, _arguments):
            for route in range(3):
                print("x" * 10_000, flush=True)
                driven.append(route)

    with contextlib.suppress(OSError), open("/dev/full", "w") as full:
        run_the_evaluator(monkeypatch, Evaluator, full)
    expect(driven, [0, 1, 2], "routes driven with a full log disk")


# What the evaluator said stayed in its memory until some thousand characters had come
# together. If CARLA's client crashed or the time limit struck, the log showed none of it.
def test_the_log_shows_what_the_evaluator_says_at_once(monkeypatch, tmp_path):
    log, seen = tmp_path / "worker.log", []

    class Evaluator:
        def __init__(self, *_args):
            pass

        def run(self, _arguments):
            print("Preparing: RouteScenario_7")
            seen.append(log.read_text())

    with open(log, "w") as out:
        run_the_evaluator(monkeypatch, Evaluator, out)
    expect(seen, ["Preparing: RouteScenario_7\n"], "log while the route is driven")


def run_the_evaluator(monkeypatch, evaluator, stdout):
    """The evaluator's main() with another class for the work, and what it says in `stdout`."""
    module = the_evaluator(monkeypatch)
    monkeypatch.setattr(module, "LeaderboardEvaluator", evaluator)
    monkeypatch.setattr(sys, "stdout", stdout)
    module.main()


# An evaluation is ended in the middle of a drive when its time is up, and the next one uses the same
# server. The world was still waiting for a tick then. In that state CARLA 0.9.10.1 takes up more
# and more memory once a traffic manager runs and a world is loaded: a real server had 8 GB before it
# was killed, and with it the next job lost its attempt.
def test_a_world_left_by_a_killed_evaluation_is_set_free_before_anything_else(monkeypatch):
    calls = []
    left_behind = NS(synchronous_mode=True, fixed_delta_seconds=0.05)

    class Client:
        def __init__(self, host, port):
            calls.append(f"connect to {port}")

        def set_timeout(self, seconds):
            pass

        def get_world(self):
            return NS(get_settings=lambda: left_behind, apply_settings=lambda settings: calls.append(vars(settings)))

        def get_trafficmanager(self, port):
            calls.append(f"traffic manager on {port}")
            raise RuntimeError("far enough")

    module = the_evaluator(monkeypatch, "--port=2010", "--trafficManagerPort=7010")
    module.carla.Client = Client
    with open("/dev/null", "w") as nowhere, pytest.raises(SystemExit):
        monkeypatch.setattr(sys, "stdout", nowhere)
        module.main()
    expect(calls, ["connect to 2010", {"synchronous_mode": False, "fixed_delta_seconds": None},
                   "traffic manager on 7010"], "what was asked of the server")


# CARLA's image has only Town01 to Town05. A route of another town was taken for a crash of the
# simulator, and nothing in the log said what to do about it.
@pytest.mark.parametrize("error, status", [("map not found", 78), ("time-out of 600000ms", -1)])
def test_a_missing_map_is_told_from_a_crash(monkeypatch, capsys, error, status):
    def load_world(town):
        raise RuntimeError(error)

    module = the_evaluator(monkeypatch)
    evaluator = object.__new__(module.LeaderboardEvaluator)
    evaluator.client = NS(load_world=load_world,
                          get_available_maps=lambda: ["/Game/Carla/Maps/Town02", "/Game/Carla/Maps/Town01"])
    evaluator.module_agent = NS(get_entry_point=lambda: "Agent", Agent=Mock())
    evaluator.sensors = ["known from the route before"]
    evaluator.statistics_manager, evaluator._agent_watchdog = Mock(), Mock()
    recorded = []
    evaluator._register_statistics = lambda *record: recorded.append(record[2:])
    evaluator._cleanup = lambda: None
    route = NS(name="RouteScenario_0", index=0, repetition_index=0, town="Town06", ego_vehicles=[])
    with pytest.raises(SystemExit) as ended:
        evaluator._load_and_run_scenario(NS(agent_config="", checkpoint="", record=""), route)
    expect((ended.value.code, recorded), (status, [("Crashed", "Simulation crashed")]), "exit status and record")
    said = "The CARLA server does not have the map Town06. It has: Town01, Town02"
    expect(said in capsys.readouterr().out, status == 78, "the reason in the log")


# CARLA loads a town without an error when the meshes of its roads are missing. They lie outside the Maps
# folder, the only one that `carla_maps/` replaces. The car falls then, or drives metres below the road
# network, and OutsideRouteLanesTest, which measures in three dimensions, takes away the whole score.
@pytest.mark.parametrize("height, ends_after", [(-4.0, 20), (2.5, 20), (-0.07, None), (0.25, None), (None, None)])
def test_a_town_without_its_roads_ends_the_evaluation(monkeypatch, height, ends_after):
    ticks, running = [], object()
    lane = NS(transform=NS(location=NS(z=3.0)))
    provider = Mock()
    provider.get_map.return_value = NS(name="Town07", get_waypoint=lambda _location: lane)
    provider.get_location.return_value = None if height is None else NS(z=3.0 + height)
    for name, content in {
        "carla": MagicMock(), "py_trees": NS(common=NS(Status=NS(RUNNING=running))),
        "srunner.scenariomanager.carla_data_provider": NS(CarlaDataProvider=provider),
        "srunner.scenariomanager.timer": NS(GameTime=NS(
            restart=lambda: ticks.clear(), on_carla_tick=ticks.append, get_time=lambda: 0.05 * len(ticks))),
        "srunner.scenariomanager.watchdog": NS(Watchdog=Mock()),
        "leaderboard.autoagents.agent_wrapper": NS(AgentWrapper=Mock(), AgentError=ValueError),
        "leaderboard.envs.sensor_interface": NS(SensorReceivedNoData=EOFError),
        "leaderboard.utils.result_writer": NS(ResultOutputProvider=Mock()),
    }.items():
        monkeypatch.setitem(sys.modules, name, content)
    monkeypatch.setattr(signal, "signal", Mock())
    spec = importlib.util.spec_from_file_location(
        "ground_scenario_manager", ROOT / "leaderboard/leaderboard/scenarios/scenario_manager.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    manager = module.ScenarioManager(600)
    for _route in range(2):                 # each route is looked at anew
        manager.load_scenario(NS(ego_vehicles=[Mock()], other_actors=[],
                                 scenario=NS(scenario_tree=NS(status=running, tick_once=Mock()))), Mock(), 0)
        manager._running, said = True, None
        for _tick in range(60):
            manager._timestamp_last_run = -1.0
            try:
                manager._tick_scenario(NS(elapsed_seconds=0.0))
            except module.MapMissing as error:
                said = str(error)
                break
        expect(len(ticks) if said else None, ends_after, "ticks until the evaluation ends")
        expect("Town07 without its roads" in (said or ""), ends_after is not None, "the reason")


# When a route was over but its last sensor data or its result did not fit on the disk, the simulator
# was held to have crashed. A sound server was replaced, or the route driven again for the same disk.
@pytest.mark.parametrize("fails, error, status", [
    ("_cleanup", OSError(errno.ENOSPC, "No space left on device"), 74),
    ("_register_statistics", OSError(errno.EDQUOT, "Disk quota exceeded"), 74),
    ("_cleanup", RuntimeError("failed to destroy actor"), -1),
    (None, None, 78),       # nothing fails here, but the drive has found a town without roads
])
@pytest.mark.parametrize("crashed", [False, True])
def test_a_full_disk_or_a_missing_road_is_told_from_a_crash(monkeypatch, fails, error, status, crashed):
    module = the_evaluator(monkeypatch)
    module.RouteScenario, module.AgentError = Mock(), ValueError
    evaluator = object.__new__(module.LeaderboardEvaluator)
    evaluator.module_agent = NS(get_entry_point=lambda: "Agent", Agent=Mock())
    evaluator.sensors = ["known from the route before"]
    evaluator.statistics_manager, evaluator._agent_watchdog, evaluator.manager = Mock(), Mock(), Mock()
    drive = RuntimeError("time-out") if crashed else None if fails else module.MapMissing("no roads")
    evaluator.manager.run_scenario.side_effect = [drive]
    evaluator.world = None
    evaluator._load_and_wait_for_world = evaluator._prepare_ego_vehicles = Mock()
    evaluator._register_statistics = evaluator._cleanup = Mock()
    if fails:
        setattr(evaluator, fails, Mock(side_effect=error))
    route = NS(name="RouteScenario_0", index=0, repetition_index=0, town="Town02", ego_vehicles=[],
               weather=NS(sun_altitude_angle=45.0))
    with pytest.raises(SystemExit) as ended:
        evaluator._load_and_run_scenario(NS(agent_config="", checkpoint="", record="", debug=0), route)
    expect(ended.value.code, -1 if crashed else status, "exit status")
    evaluator._cleanup = Mock()         # for the end of the object


# The file that says how far the evaluation has got is written between the routes.
@pytest.mark.parametrize("code, status", [("ENOSPC", 74), ("ENOENT", 1)])
def test_a_full_disk_between_two_routes(monkeypatch, code, status):
    module = the_evaluator(monkeypatch)
    error = OSError(getattr(errno, code), "of the evaluation")
    module.LeaderboardEvaluator = Mock(return_value=NS(run=Mock(side_effect=error)))
    with open("/dev/null", "w") as nowhere, pytest.raises(SystemExit) as ended:
        monkeypatch.setattr(sys, "stdout", nowhere)
        module.main()
    expect(ended.value.code, status, "exit status")


# When the evaluator could not start, for example because the agent's file has a mistake, the last
# error in the log was another one: 'LeaderboardEvaluator' object has no attribute 'manager'.
def test_an_evaluator_that_cannot_start_shows_only_the_reason(monkeypatch, capsys):
    def connect(*_args):
        raise RuntimeError("no simulator")

    module = the_evaluator(monkeypatch)
    module.carla.Client = connect
    others = []             # (Python 3.7 has no such hook and writes "Exception ignored in" to stderr)
    monkeypatch.setattr(sys, "unraisablehook", lambda error: others.append(str(error.exc_value)), raising=False)
    with open("/dev/null", "w") as nowhere, pytest.raises(SystemExit) as ended:
        monkeypatch.setattr(sys, "stdout", nowhere)
        module.main()
    expect((ended.value.code, others), (1, []), "exit status and further errors")
    said = capsys.readouterr().err
    assert "RuntimeError: no simulator" in said and "Exception ignored" not in said, said


def the_evaluator(monkeypatch, *options):
    """The evaluator's module without CARLA, and its command line."""
    for name, content in {
        "pkg_resources": {}, "carla": {"VehicleLightState": NS(Position=1, LowBeam=2)},
        "srunner.scenariomanager.carla_data_provider": {"CarlaDataProvider": NS(cleanup=lambda: None)},
    }.items():
        monkeypatch.setitem(sys.modules, name, NS(**content))
    for name, symbols in {
        "distutils.version": ["LooseVersion"], "srunner.scenariomanager.timer": ["GameTime"],
        "srunner.scenariomanager.watchdog": ["Watchdog"],
        "leaderboard.scenarios.scenario_manager": ["ScenarioManager", "MapMissing"],
        "leaderboard.scenarios.route_scenario": ["RouteScenario"],
        "leaderboard.envs.sensor_interface": ["SensorInterface", "SensorConfigurationInvalid"],
        "leaderboard.autoagents.agent_wrapper": ["AgentWrapper", "AgentError"],
        "leaderboard.utils.route_indexer": ["RouteIndexer"],
    }.items():
        monkeypatch.setitem(sys.modules, name, NS(**dict.fromkeys(symbols)))
    spec = importlib.util.spec_from_file_location(
        "logging_evaluator", ROOT / "leaderboard/leaderboard/leaderboard_evaluator.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.MapMissing = type("MapMissing", (RuntimeError,), {})
    monkeypatch.setattr(sys, "argv", ["leaderboard_evaluator.py", "--routes=r", "--scenarios=s", "--agent=a", *options])
    return module
