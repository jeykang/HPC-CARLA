"""Check the deployed control contracts with the numerical stages on CPU."""

import importlib
import inspect
import math
import sys
from contextlib import nullcontext
from enum import Enum
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import yaml
from audit_support import ROOT, expect


def config(agent):
    path = ROOT / "leaderboard/team_code/configs" / f"{agent}.yaml"
    return {
        step["class"]: step.get("args", {}) for step in yaml.safe_load(path.read_text())["pipeline"]
    }


def wrapped_agent(pipeline):
    """The agent the evaluator drives, around a stand-in for the YAML's pipeline."""
    import _mock_carla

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
        agent._pipeline = pipeline
        for name in (
            "_ensure_config_loaded",
            "_ensure_extensions_loaded",
            "_ensure_pipeline_or_inner_loaded",
            "_initialize_data_collection",
            "_call_extension_hook_chain",
        ):
            setattr(agent, name, Mock(return_value=None))
    return agent


# Audit #17: previous steering must reach configured consumers on each tick.
@pytest.mark.parametrize("policy", ["tcp", "lav"])
def test_previous_steering_reaches_policy(policy):
    np = pytest.importorskip("numpy")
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
            received.append(context[consumer.out_key] if policy == "tcp" else None)
            context["control"] = {"steer": 0.8, "throttle": 0.0, "brake": 0.0}
            return context

    agent = wrapped_agent(Tick())
    for tick in range(21):
        agent.run_step({}, float(tick))
    if policy == "lav":
        received = [update[0][1] for update in consumer._ekf.step.call_args_list]
    expect(received[-1], 1 if policy == "tcp" else 0.8, f"{policy} after sustained steer 0.8")


# TCP and CILRS can accelerate and brake at once, and each has its own rule for
# when one ends the other: TCP drops the throttle above a brake of 0.5, CILRS the
# brake below the throttle. The wrapper dropped the throttle at any brake above 0.
@pytest.mark.parametrize("policy,network,driven", [
    ("tcp", {"ctrl_ctrl": (0.0, 0.07), "ctrl_traj": (0.75, 0.0)}, (0.525, 0.021)),
    ("tcp", {"ctrl_ctrl": (0.6, 0.0), "ctrl_traj": (0.0, 1.0)}, (0.0, 0.7)),
    ("cilrs", {"cilrs_pred": (0.3, 0.4)}, (0.3, 0.4)),
    ("cilrs", {"cilrs_pred": (0.4, 0.3)}, (0.4, 0.0)),
])
def test_throttle_follows_the_agents_own_rule(policy, network, driven):
    pytest.importorskip("numpy")
    from team_code.cilrs.modules import CILRSControl
    from team_code.pipeline_modules import TCPBlendControl

    last_step = TCPBlendControl if policy == "tcp" else CILRSControl
    step = last_step(**config(policy)[last_step.__name__])

    class Tick:
        def run(self, context):
            context["turning_status"] = 0
            for key, (throttle, brake) in network.items():
                context[key] = {"steer": 0.0, "throttle": throttle, "brake": brake}
            return step.run(context)

    control = wrapped_agent(Tick()).run_step({}, 0.0)
    expect((control.throttle, control.brake), pytest.approx(driven), f"{policy}'s throttle and brake")


# Each agent has to drive with the controller settings of its own code. TCP had
# InterFuser's steering gain, in its YAML and as the default of its step.
@pytest.mark.parametrize("policy,step,original", [
    ("tcp", "TCPPIDControl", "tcp/TCP/config.py"),
    ("interfuser", "InterfuserControllerModule", "interfuser/interfuser_config.py"),
    ("neat", "NEATControlPID", "neat/config.py"),
    ("lav", "WaypointTrackingPID", "lav/config.yaml"),
])
def test_controller_settings_are_the_agents_own(policy, step, original):
    pytest.importorskip("numpy")
    if original.endswith(".yaml"):
        own = yaml.safe_load((ROOT / "leaderboard/team_code" / original).read_text())
    else:
        module = importlib.import_module("team_code." + original[:-3].replace("/", "."))
        own = vars(module.GlobalConfig)
    stages = importlib.import_module("team_code.neat.modules" if policy == "neat" else "team_code.pipeline_modules")
    defaults = {name: p.default for name, p in inspect.signature(getattr(stages, step)).parameters.items()}
    for source, settings in (("the YAML", config(policy)[step]), ("the step's defaults", defaults)):
        shared = {name: list(value) if isinstance(value, tuple) else value
                  for name, value in settings.items() if name in own}
        assert {"turn_KP", "speed_KP"} <= set(shared), f"no gains found in {source}"
        expect(shared, {name: own[name] for name in shared}, f"{policy}'s controller settings in {source}")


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


class RoadOption(Enum):
    """The Leaderboard's commands (agents.navigation.local_planner)."""

    VOID, LEFT, RIGHT, STRAIGHT, LANEFOLLOW, CHANGELANELEFT, CHANGELANERIGHT = -1, 1, 2, 3, 4, 5, 6


FOLLOW = RoadOption.LANEFOLLOW


class LavDrive:
    """The configured steps from the GPS position to LAV's planning network, on a given route.

    `route` holds a CARLA position (x, y) and a command per metre of road. The
    Leaderboard's own functions thin it out and turn it into GPS coordinates.
    """

    def __init__(self, route):
        pytest.importorskip("numpy")
        self.modules = {
            "agents.navigation.local_planner": SimpleNamespace(RoadOption=RoadOption),
            "agents.navigation.global_route_planner": SimpleNamespace(GlobalRoutePlanner=object),
            "agents.navigation.global_route_planner_dao": SimpleNamespace(GlobalRoutePlannerDAO=object),
            "torch": SimpleNamespace(no_grad=nullcontext, from_numpy=ModelOutput),
        }
        with patch.dict(sys.modules, self.modules):
            from leaderboard.utils.route_manipulation import _location_to_gps, downsample_route
        self.gps = lambda x, y: _location_to_gps(0.0, 0.0, SimpleNamespace(x=x, y=y, z=0.0))

        class Location(SimpleNamespace):
            def distance(self, other):
                return math.hypot(self.x - other.x, self.y - other.y)

        road = [(SimpleNamespace(location=Location(x=x, y=y)), command) for (x, y), command in route]
        plan = [(self.gps(*route[i][0]), route[i][1]) for i in downsample_route(road, 50)]
        self.agent = SimpleNamespace(_global_plan=plan)
        self.network = Mock()
        self.network.infer.return_value = tuple(ModelOutput(s) for s in ["ego", "cast", "other", "cmd"])
        self.steps = self.configured_steps()

    def configured_steps(self):
        """The steps of lav.yaml that write or read the command or the target, up to the network."""
        from team_code import pipeline_modules as stages

        steps = []
        for step in yaml.safe_load((ROOT / "leaderboard/team_code/configs/lav.yaml").read_text())["pipeline"]:
            if any(value in ("next_command", "target_point") for value in step["args"].values()):
                steps.append(getattr(stages, step["class"])(**{
                    name: "cpu" if name == "device" else value for name, value in step["args"].items()}))
                if step["class"] == "LAVUniPlannerRunner":
                    steps[-1]._model = self.network
                    return steps

    def tick(self, x, y, yaw=0.0):
        """Command and target that reach the network with the car at (x, y), and the context."""
        point = self.gps(x, y)
        context = {
            "agent": self.agent,
            "gps_raw": [point["lat"], point["lon"]],
            "compass": math.radians(yaw) + math.pi / 2,  # 0 is north, which is -y in CARLA
            "lav_features": [None],
            "lav_detections": [[], []],
        }
        with patch.dict(sys.modules, self.modules):
            for step in self.steps:
                step.run(context)
        command, target = self.network.infer.call_args[0][2:]
        return command, target.value, context


# LAV's network counts x to the right and y backwards. It was handed the target
# with both signs turned, 20 m behind the car instead of 20 m ahead.
@pytest.mark.parametrize("yaw", [0, 90, -120])
def test_lav_gets_the_route_target_in_front_of_the_car(yaw):
    ahead = (math.cos(math.radians(yaw)), math.sin(math.radians(yaw)))
    road = [((50 + metre * ahead[0], -30 + metre * ahead[1]), FOLLOW) for metre in range(200)]
    drive = LavDrive(road)
    drive.tick(*road[0][0], yaw)
    x, y = road[30][0]  # the target is the next point of the thinned route, 22 m on
    for turned, (right, backwards) in ((0, (0, -22)), (90, (-22, 0)), (-90, (22, 0))):
        _, target, _ = drive.tick(x, y, yaw + turned)
        expect(tuple(target), pytest.approx((right, backwards), abs=0.1), f"target with the car turned by {turned} degrees")


# LAV's planner needs the command of a turn while the car drives through it. The
# route planner of the other agents drops it 4 m before the turn begins.
@pytest.mark.parametrize("turn,side,expected", [(RoadOption.LEFT, -1, 0), (RoadOption.RIGHT, 1, 1)])
@pytest.mark.parametrize("start", [60, 85, 130])
def test_lav_keeps_the_turn_command_through_the_turn(turn, side, expected, start):
    radius, length = 10.0, 16  # a quarter circle, 15.7 m long
    road = [((float(metre), 0.0), FOLLOW) for metre in range(start)]
    road += [((start + radius * math.sin(a), side * radius * (1 - math.cos(a))), turn)
             for a in (math.pi / 2 * step / length for step in range(length))]
    road += [((start + radius, side * (radius + metre)), FOLLOW) for metre in range(100)]
    drive = LavDrive(road)
    commands = [drive.tick(*position)[0] for position, _ in road[:-10]]
    expect(set(commands[:start - 5]), {3}, "commands on the straight before the turn")
    expect(set(commands[start:start + length - 4]), {expected}, "commands inside the turn")
    expect(set(commands[start + length:]), {3}, "commands after the turn")


# A lane change counts as completed after 300 ticks. The controller aims further
# ahead during a lane change, so it has to get the same command as the network.
def test_lav_ends_a_long_lane_change_for_network_and_controller():
    road = [((float(metre), 0.0), RoadOption.CHANGELANELEFT if 20 <= metre < 30 else FOLLOW) for metre in range(100)]
    drive = LavDrive(road)
    for metre in range(18):
        drive.tick(float(metre), 0.0)
    waiting = [drive.tick(25.0, 0.0) for _ in range(400)]
    commands = [command for command, _, _ in waiting]
    ended = commands.index(3)
    assert 280 < ended <= 300, f"lane change ended after {ended} ticks of waiting"
    expect((set(commands[:ended]), set(commands[ended:])), ({4}, {3}), "commands before and after the end")
    expect([context["next_command"] for _, _, context in waiting], commands, "commands for the controller")


# Audit #17: lane-follow must select the reference LAV command and trajectory.
@pytest.mark.parametrize("consumer", ["model", "pid"])
def test_lav_lane_follow_selects_the_ordinary_plan(consumer):
    np = pytest.importorskip("numpy")
    from team_code import pipeline_modules as stages

    spec = config("lav")
    drive = LavDrive([((0.0, 0.0), FOLLOW), ((1.0, 0.0), FOLLOW)])
    command, _, ctx = drive.tick(0.0, 0.0)
    if consumer == "model":
        expect((command, ctx["lav_ego_plan"]), (3, "ego"), "LAV lane-follow planner")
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
