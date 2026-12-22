"""One evaluator process drives every route of a route file and builds a new agent,
with its own copy of the model, for each. A finished route's agent and model must
become reclaimable when the route ends, not when the job does."""

import contextlib
import gc
import importlib.util
import io
import sys
import weakref
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
from audit_support import ROOT, ROUTE, expect


class Network:
    """Stands in for a loaded model."""


def loaded_agent(agent_type):
    """An agent after a route: pipeline built, model loaded, nothing left to write."""
    agent = object.__new__(agent_type)
    agent._global_step, agent._data_collection_started_at = 0, None
    agent.collect_data, agent.save_path, agent._stager = False, None, None
    agent._extensions, agent._frames_saved_by_sensor = [], {}
    network = Network()
    agent._pipeline = NS(modules=[NS(net=network)], context={"agent": agent})   # refers back to the agent
    agent._pipeline_last_control = NS(source=network)
    agent._inner_agent = None
    return agent, weakref.ref(network)


# ------------------------------------------------------------------- the agent


# The leaderboard keeps the agent object of a finished route (see below), so
# whatever the agent still refers to after destroy() stays in memory.
def test_destroyed_agent_no_longer_holds_its_model(agent_type):
    agent, network = loaded_agent(agent_type)
    agent.destroy()
    expect(network() is None, True, "model reclaimed while the agent object is still referenced")
    expect((agent._pipeline, agent._inner_agent), (None, None), "what the destroyed agent still refers to")


def test_wrapped_agent_is_destroyed_then_let_go(agent_type):
    agent, _ = loaded_agent(agent_type)
    inner = NS(net=Network(), destroy=Mock())
    agent._pipeline, agent._pipeline_last_control, agent._inner_agent = None, None, inner
    network, destroy = weakref.ref(inner.net), inner.destroy
    del inner
    agent.destroy()
    expect(destroy.call_count, 1, "destroy() calls forwarded to the wrapped agent")
    expect(network() is None, True, "wrapped agent's model reclaimed")


def test_model_is_let_go_even_when_destroy_fails(agent_type):
    agent, network = loaded_agent(agent_type)
    agent._inner_agent = NS(destroy=Mock(side_effect=RuntimeError("inner destroy failed")))
    with pytest.raises(RuntimeError, match="inner destroy failed"):
        agent.destroy()
    expect(network() is None, True, "model reclaimed after a failing destroy()")


def test_release_does_not_need_torch(agent_type):
    agent, network = loaded_agent(agent_type)
    with patch.dict(sys.modules, {"torch": NS(cuda=NS(is_available=Mock(side_effect=RuntimeError("no driver"))))}):
        agent.destroy()                # a failing CUDA query must not turn into a failed route
    expect(network() is None, True, "model reclaimed")


def test_cuda_cache_is_emptied_when_torch_is_loaded(agent_type):
    agent, _ = loaded_agent(agent_type)
    torch = NS(cuda=NS(is_available=lambda: True, empty_cache=Mock()))
    with patch.dict(sys.modules, {"torch": torch}):
        agent.destroy()
    expect(torch.cuda.empty_cache.call_count, 1, "torch.cuda.empty_cache() calls")


# --------------------------------------------------------------- the evaluator


class AgentError(Exception):
    pass


class Manager:
    """Scenario manager: holds the agent of the route it is running, as the real one does."""

    scenario_duration_game = scenario_duration_system = 1

    def load_scenario(self, scenario, agent, repetition):
        self.agent = agent

    def run_scenario(self):
        pass

    def get_running_status(self):
        return True

    def stop_scenario(self):
        self.agent = None

    def cleanup(self):
        pass


def run_routes(tmp_path, count):
    """Drive `count` routes through the real evaluator loop; return per-route observations."""
    from leaderboard.utils.statistics_manager import StatisticsManager

    alive_when_built, agents = [], []

    class Agent:
        track = "SENSORS"

        def __init__(self, config_path):
            gc.collect()
            alive_when_built.append(sum(1 for ref in agents if ref() is not None))
            agents.append(weakref.ref(self))
            self.network = Network()

        def sensors(self):
            return []

        def destroy(self):
            pass

    configs = [
        NS(name=f"RouteScenario_{index}", trajectory=[], weather=NS(sun_altitude_angle=50), town="Town07",
           ego_vehicles=[])
        for index in range(count)
    ]

    def scenario(**kwargs):
        built = Mock()
        built.scenario.get_criteria.return_value = []
        built.scenario.timeout_node.timeout = False
        return built

    deps = {
        "dictor": NS(dictor=Mock()),
        "srunner.scenarioconfigs.route_scenario_configuration": NS(RouteScenarioConfiguration=Mock()),
        "leaderboard.utils.route_parser": NS(RouteParser=NS(parse_routes_file=lambda *args: configs)),
        "carla": NS(),
        "pkg_resources": NS(),
        "distutils.version": NS(LooseVersion=str),
        "srunner.scenariomanager.carla_data_provider": NS(CarlaDataProvider=NS(cleanup=lambda: None)),
        "srunner.scenariomanager.timer": NS(GameTime=Mock()),
        "srunner.scenariomanager.watchdog": NS(Watchdog=Mock()),
        "leaderboard.scenarios.scenario_manager": NS(ScenarioManager=Mock()),
        "leaderboard.scenarios.route_scenario": NS(RouteScenario=scenario),
        "leaderboard.envs.sensor_interface": NS(SensorInterface=Mock(), SensorConfigurationInvalid=ValueError),
        "leaderboard.autoagents.agent_wrapper": NS(AgentWrapper=Mock(), AgentError=AgentError),
    }
    with patch.dict(sys.modules, deps):
        spec = importlib.util.spec_from_file_location(
            "release_evaluator", ROOT / "leaderboard/leaderboard/leaderboard_evaluator.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        evaluator = object.__new__(module.LeaderboardEvaluator)
        evaluator.statistics_manager = StatisticsManager()
        evaluator._agent_watchdog = NS(_timer=None, start=lambda: None, stop=lambda: None)
        evaluator.sensors, evaluator.sensor_icons = ["validated"], []
        evaluator.world, evaluator.traffic_manager, evaluator.ego_vehicles = None, None, []
        evaluator.module_agent = NS(get_entry_point=lambda: "Agent", Agent=Agent)
        evaluator._load_and_wait_for_world = lambda *args: None
        evaluator._prepare_ego_vehicles = lambda *args: None
        evaluator.manager = Manager()
        args = NS(routes=ROUTE, scenarios="", repetitions=1, resume=False, agent_config="",
                  checkpoint=str(tmp_path / "results.json"), record="", debug=0)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            evaluator.run(args)
        gc.collect()
        return alive_when_built, sum(1 for ref in agents if ref() is not None), evaluator


# The route list is kept for the whole job and each entry kept its route's agent:
# with N routes done, N agents (and N copies of the model) were still in memory.
def test_finished_routes_do_not_keep_their_agents(tmp_path):
    alive_when_built, alive_after, evaluator = run_routes(tmp_path, 4)
    expect(alive_when_built, [0, 0, 0, 0], "earlier agents still alive when each route's agent is built")
    expect(alive_after, 0, "agents alive after the last route")
    expect(evaluator.agent_instance, None, "agent the evaluator still refers to")
