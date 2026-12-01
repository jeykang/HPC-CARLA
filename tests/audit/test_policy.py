"""Check the deployed control contracts with the numerical stages on CPU."""

import sys
from contextlib import nullcontext
from enum import IntEnum
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import yaml
from audit_support import ROOT, expect, finding


def config(agent):
    path = ROOT / "leaderboard/team_code/configs" / f"{agent}.yaml"
    return {
        step["class"]: step.get("args", {}) for step in yaml.safe_load(path.read_text())["pipeline"]
    }


@finding(17, "previous steering must reach configured consumers on each tick")
@pytest.mark.parametrize("policy", ["tcp", "lav"])
def test_previous_steering_reaches_policy(policy):
    np = pytest.importorskip("numpy")
    import _mock_carla
    from team_code import pipeline_modules as stages

    spec = config(policy)
    if policy == "tcp":
        consumer = stages.TurningStatusDetector(**spec["TurningStatusDetector"])
    else:
        consumer = stages.EKFEgoLocalizer(**spec["EKFEgoLocalizer"])
        consumer._ekf = Mock(x=np.zeros(3))
        consumer._initialized = True
    received = []

    class Tick:
        def run(self, context):
            context.update(speed=1.0, compass=0.0, gps_raw=np.zeros(2))
            consumer.run(context)
            received.append(
                context[consumer.out_key] if policy == "tcp" else consumer._ekf.step.call_args.args[1]
            )
            context["control"] = {"steer": 0.8, "throttle": 0.0, "brake": 0.0}
            return context

    deps = {
        "carla": _mock_carla,
        "cv2": SimpleNamespace(),
        "leaderboard.autoagents.autonomous_agent": SimpleNamespace(
            AutonomousAgent=object, Track=SimpleNamespace(SENSORS=1)
        ),
    }
    with patch.dict(sys.modules, deps):
        from team_code.consolidated_agent import ConsolidatedAgent

        agent = object.__new__(ConsolidatedAgent)
        agent._global_step = -1
        agent._pipeline_last_control = _mock_carla.VehicleControl()
        agent._config, agent.external_config, agent.collect_data = {}, {}, False
        agent._pipeline = Tick()
        for name in (
            "_ensure_config_loaded",
            "_ensure_extensions_loaded",
            "_ensure_pipeline_or_inner_loaded",
            "_initialize_data_collection",
            "_call_extension_hook_chain",
        ):
            setattr(agent, name, Mock(return_value=None))
        for tick in range(21):
            agent.run_step({}, float(tick))
    expect(received[-1], 1 if policy == "tcp" else 0.8, f"{policy} after sustained steer 0.8")


class ModelOutput:
    def __init__(self, value):
        self.value = value

    def detach(self):
        return self

    def cpu(self):
        return self

    def to(self, device):
        return self

    def numpy(self):
        return self.value


@finding(17, "lane-follow must select the reference LAV command and trajectory")
@pytest.mark.parametrize("consumer", ["model", "pid"])
def test_lav_lane_follow_selects_the_ordinary_plan(consumer):
    np = pytest.importorskip("numpy")
    from team_code import pipeline_modules as stages

    class RoadOption(IntEnum):
        LANEFOLLOW = 4

    spec = config("lav")
    ctx = {
        "gps_raw": np.zeros(2),
        "agent": SimpleNamespace(_global_plan=[({"lat": 0.0, "lon": 0.0}, RoadOption.LANEFOLLOW)]),
        "lav_features": [None],
        "lav_detections": [[], []],
        "target_point": [0.0, 1.0],
    }
    # Debug drawing is unrelated to the route planner's command output.
    with patch("team_code.planner.Plotter"):
        stages.RoutePlannerNextCommand(**spec["RoutePlannerNextCommand"]).run(ctx)
    if consumer == "model":
        planner = stages.LAVUniPlannerRunner(**{**spec["LAVUniPlannerRunner"], "device": "cpu"})
        planner._model = Mock()
        planner._model.infer.return_value = tuple(
            ModelOutput(s) for s in ["ego", "cast", "other", "cmd"]
        )
        with patch.dict(
            sys.modules, {"torch": SimpleNamespace(no_grad=nullcontext, from_numpy=ModelOutput)}
        ):
            planner.run(ctx)
        expect(
            (planner._model.infer.call_args.args[2], ctx["lav_ego_plan"]),
            (3, "ego"),
            "LAV lane-follow planner",
        )
    else:
        pid = stages.WaypointTrackingPID(**spec["WaypointTrackingPID"])
        # The published lane-follow aim point is straight ahead; the lane-change
        # aim point on this path is to the side. Neutral steering distinguishes them.
        ctx[pid.waypoints_key] = np.array(
            [[0.0, -1.0], [0.0, -2.0], [0.0, -3.0], [0.0, -4.0], [1.0, -4.0], [2.0, -4.0], [3.0, -4.0]]
        )
        ctx[pid.speed_key] = 0.0
        pid.run(ctx)
        expect(
            ctx[pid.out_key]["steer"],
            pytest.approx(0.0),
            "steer towards the straight lane-follow aim point",
        )
