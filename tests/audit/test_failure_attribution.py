import contextlib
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
        "leaderboard.scenarios.scenario_manager": NS(ScenarioManager=Mock()),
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
    for name in ("carla", "pkg_resources", "srunner.scenariomanager.carla_data_provider"):
        monkeypatch.setitem(sys.modules, name, NS())
    for name, symbols in {
        "distutils.version": ["LooseVersion"], "srunner.scenariomanager.timer": ["GameTime"],
        "srunner.scenariomanager.watchdog": ["Watchdog"],
        "leaderboard.scenarios.scenario_manager": ["ScenarioManager"],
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
    monkeypatch.setattr(module, "LeaderboardEvaluator", evaluator)
    monkeypatch.setattr(sys, "argv", ["leaderboard_evaluator.py", "--routes=r", "--scenarios=s", "--agent=a"])
    monkeypatch.setattr(sys, "stdout", stdout)
    module.main()
