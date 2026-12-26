"""Check the deployed control contracts with the numerical stages on CPU."""

import importlib
import inspect
import math
import sys
from collections import deque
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


def steps_until(agent, last=None):
    """The agent's configured steps, up to the class `last` if one is given."""
    from team_code.pipeline_engine import PipelineEngine

    path = ROOT / "leaderboard/team_code/configs" / f"{agent}.yaml"
    steps = yaml.safe_load(path.read_text())["pipeline"]
    if last is not None:
        steps = steps[:[step["class"] for step in steps].index(last) + 1]
    engine = PipelineEngine(steps)
    engine.build()
    return engine


def numpy_torch():
    """As much of torch as the steps between the sensors and the car use, on numpy."""
    np = pytest.importorskip("numpy")

    class Tensor(np.ndarray):
        def detach(self):
            return self

        cpu = contiguous = detach

        def numpy(self):
            return np.array(self)

        def to(self, device=None, dtype=None):
            return self if dtype is None else self.astype(dtype)

        def permute(self, *axes):
            return self.transpose(axes)

        def view(self, *shape):
            return self.reshape(shape)

        def unsqueeze(self, axis):
            return np.expand_dims(self, axis)

        def clamp(self, min):
            return np.maximum(self, min)

    def tensor(values, dtype=np.float32):
        return np.array(values, dtype=dtype).view(Tensor)

    return SimpleNamespace(float32=np.float32, no_grad=nullcontext, full_like=np.full_like, tensor=tensor,
                           from_numpy=lambda array: np.array(array).view(Tensor))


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


def sensor_data(policy, tick):
    """What the Leaderboard hands an agent for the sensors of its YAML, different on every tick."""
    np = pytest.importorskip("numpy")
    data = {}
    for sensor in yaml.safe_load((ROOT / "leaderboard/team_code/configs" / f"{policy}.yaml").read_text())["sensors"]:
        kind = sensor["type"]
        if kind == "sensor.camera.rgb":
            value = np.full((sensor["height"], sensor["width"], 4), tick, dtype=np.uint8)
        elif kind.startswith("sensor.lidar"):
            value = np.full((3 + tick, 4), float(tick), dtype=np.float32)
        elif kind == "sensor.other.gnss":
            value = np.array([1e-4 + 1e-6 * tick, 2e-4, 0.0])
        elif kind == "sensor.other.imu":
            value = np.array([0, 0, 9.8, 0, 0, 0, 0.1 + 0.02 * tick])
        else:
            value = {"speed": 0.5 * tick}
        data[sensor["id"]] = (tick, value)
    return data


# TCP, CILRS and LAV answer the first tick with a zero control and ask no network
# yet. What their own code does before that differs: TCP and CILRS plan the route,
# LAV sets its position filter and keeps the LiDAR points. TCP's and LAV's networks
# were asked on the first tick, and the car set off with their answer. (Where torch
# and CARLA are missing, a step that needs them ends this test, too.)
@pytest.mark.parametrize("policy,done,not_yet", [
    ("tcp", ["target_point"], ["rgb_t"]),
    ("cilrs", ["next_command"], ["rgb_t"]),
    ("lav", ["ekf_pos", "lidar_two_ticks"], ["next_command", "rgb_batch"]),
])
def test_first_tick_prepares_and_stands(policy, done, not_yet):
    pytest.importorskip("numpy")
    pytest.importorskip("PIL.Image")
    plan = [({"lat": 1e-4 * n, "lon": 2e-4, "z": 0.0}, FOLLOW) for n in range(5)]
    context = {"agent": SimpleNamespace(_global_plan=plan), "input_data": sensor_data(policy, 0),
               "timestamp": 0.0, "global_step": 0, "last_control": None}
    context = steps_until(policy).run(context)
    control = context["control"]
    expect([control[name] for name in ("steer", "throttle", "brake")], [0.0, 0.0, 0.0], f"{policy}'s first control")
    assert set(done) <= set(context), f"{policy} left out {set(done) - set(context)} on its first tick"
    assert not set(not_yet) & set(context), f"{policy} already did {set(not_yet) & set(context)}"


# One tick holds half a turn of the LiDAR. LAV adds the half of the tick before and
# paints both with the current pictures. The pipeline painted each half with the
# pictures of its own tick. LAV also moves its older points with the pose that its
# filter had at the start of a tick, and updates the filter with the steering that
# the tick then decided on. The pipeline used the steering of the tick before.
def test_lav_prepares_points_and_pose_as_its_own_agent_does():
    pytest.importorskip("numpy")
    from team_code.lav.ekf import EKF

    settings = config("lav")["EKFEgoLocalizer"]
    own = EKF(settings["cos0"], settings["lf"], settings["lr"], settings["gnss_noise"],
              settings["compass_noise"], settings["max_steer_angle"], settings["freq"])
    steps, steer = steps_until("lav", "WarmupAndFrameSkip"), None
    for tick in range(40):
        data = sensor_data("lav", tick)
        gps, compass = data["GPS"][1], data["IMU"][1][-1] - math.pi / 2
        if tick == 0:
            own.init(gps[0], gps[1], compass)
        context = steps.run({
            "input_data": data, "timestamp": tick * 0.05, "global_step": tick,
            "last_control": None if steer is None else SimpleNamespace(steer=steer)})
        pose = (*context["ekf_pos"], context["ekf_compass"])
        expect(pose, pytest.approx(tuple(own.x), abs=1e-9), f"pose on tick {tick}")
        expect(list(context["lidar_two_ticks"][:, 3]), [tick] * (3 + tick) + ([tick - 1] * (2 + tick) if tick else []),
               f"ticks whose points are used on tick {tick}")
        steer = 0.5 * math.sin(tick / 5) if tick else 0.0
        if tick:  # the original's first tick ends before its filter's update
            own.step(data["EGO"][1]["speed"], steer, gps[0], gps[1], compass)
    from team_code.pipeline_modules import LidarVehicleBodyFilter
    expect(LidarVehicleBodyFilter(**config("lav")["LidarVehicleBodyFilter"]).lidar_key, "lidar_two_ticks",
           "points that the next step works on")


# LAV starts to creep after 600 ticks without moving, the first tick of a route
# included, on which only its sensors are read.
def test_lav_counts_the_first_tick_as_standing():
    pytest.importorskip("numpy")
    from team_code.pipeline_modules import EmergencyBrakeOverride

    spec = config("lav")["EmergencyBrakeOverride"]
    step, throttle = EmergencyBrakeOverride(**spec), {0: 0.0}
    for tick in range(1, 640):
        context = {spec["control_key"]: {"steer": 0.0, "throttle": 0.0, "brake": 1.0}, spec["speed_key"]: 0.0,
                   spec["brake_pred_key"]: 1.0, spec["collision_key"]: False, "global_step": tick}
        throttle[tick] = step.run(context)[spec["out_key"]]["throttle"]
    expect([tick for tick in throttle if throttle[tick] > 0][0], 599, "first tick with throttle")


# InterFuser decides on every tick, but from the sixth on it passes on only every
# second control and repeats it on the tick after. The car got a new one each tick.
# What is repeated is the agent's own control, whatever an extension made of it.
def test_interfuser_holds_every_control_for_two_ticks():
    pytest.importorskip("numpy")
    from team_code.pipeline_modules import HoldControl

    hold, seen = HoldControl(**config("interfuser")["HoldControl"]), []

    class Tick:
        def run(self, context):
            seen.append(context["global_step"])
            context["control"] = {"steer": context["global_step"] / 100, "throttle": 0.5, "brake": 0.0}
            return hold.run(context)

    def extension(name, value, *_):
        if name == "on_after_run_step":
            value.throttle = 0.1
        return value

    agent = wrapped_agent(Tick())
    agent._call_extension_hook_chain = extension
    controls = [agent.run_step({}, float(tick)) for tick in range(10)]
    expect([round(control.steer * 100) for control in controls], [0, 1, 2, 3, 4, 4, 6, 6, 8, 8], "tick whose control is used")
    expect(seen, list(range(10)), "ticks on which the steps before ran")
    expect({control.throttle for control in controls}, {0.1}, "throttle set by the extension")
    expect(agent._pipeline_last_control.throttle, 0.5, "throttle of the agent's own last control")


# Clipping passes on what is not a number, and the simulator got it. It is also the
# steering that LAV's position filter reads on the next tick, and would never leave it.
@pytest.mark.parametrize("part", ["steer", "throttle", "brake"])
@pytest.mark.parametrize("source", ["pipeline", "extension"])
def test_control_that_is_not_a_number_brakes(source, part, capsys):
    pytest.importorskip("numpy")
    given, seen = {"steer": 0.2, "throttle": 0.6, "brake": 0.0}, []

    class Tick:
        def run(self, context):
            seen.append(context["last_control"])
            bad = source == "pipeline" and context["global_step"] == 1
            context["control"] = dict(given, **{part: math.nan}) if bad else dict(given)
            return context

    def extension(name, value, *_):
        if source == "extension" and name == "on_after_run_step" and agent._global_step == 1:
            setattr(value, part, math.nan)
        return value

    agent = wrapped_agent(Tick())
    agent._call_extension_hook_chain = extension
    controls = [agent.run_step({}, float(tick)) for tick in range(3)]
    expect([(c.steer, c.throttle, c.brake) for c in controls],
           [(0.2, 0.6, 0.0), (0.0, 0.0, 1.0), (0.2, 0.6, 0.0)], "what the car gets")
    assert not any(math.isnan(value) for c in seen[1:] for value in (c.steer, c.throttle, c.brake)), seen
    said = capsys.readouterr().out
    assert said.count("not a number") == 1 and "at step 1" in said, said


# The option's name used to be brake_wins_over_throttle, and it did the opposite. A
# configuration that still says so is refused rather than driven the other way round.
def test_clamp_says_which_pedal_wins():
    pytest.importorskip("numpy")
    from team_code.pipeline_engine import instantiate
    from team_code.pipeline_modules import ClampControl

    def clamped(throttle, brake, **options):
        control = ClampControl(**options).run({"control": {"throttle": throttle, "brake": brake}})["control"]
        return control["throttle"], control["brake"]

    expect(clamped(0.6, 0.2), (0.6, 0.0), "by default the larger throttle releases the brake")
    expect(clamped(0.6, 0.2, zero_brake_when_throttle_larger=False), (0.6, 0.2), "both kept")
    expect(clamped(0.2, 0.6), (0.0, 0.6), "a strong brake releases the throttle")
    expect(clamped(0.9, 0.6), (0.9, 0.0), "but not a larger one")
    expect(clamped(0.9, 0.6, zero_brake_when_throttle_larger=False), (0.0, 0.6), "unless that is switched off")
    with pytest.raises(ValueError, match="unknown argument 'brake_wins_over_throttle'.*zero_brake_when_throttle_larger"):
        instantiate(ClampControl, {"brake_wins_over_throttle": True})


# InterFuser shrinks its pictures with PIL's default filter, which is bicubic, and
# cuts out the middle with torchvision, which rounds an odd margin to the even
# pixel. The pipeline used bilinear, and its side views sat one pixel to the left.
def test_interfuser_gets_its_pictures_as_from_its_own_agent():
    np = pytest.importorskip("numpy")
    Image = pytest.importorskip("PIL.Image")
    from team_code.pipeline_modules import ImageHWCToTorchCHW

    path = ROOT / "leaderboard/team_code/configs/interfuser.yaml"
    steps = [step["args"] for step in yaml.safe_load(path.read_text())["pipeline"] if step["class"] == "ImageHWCToTorchCHW"]
    # As in interfuser_agent.py: create_carla_rgb_transform(224), (128) and (128, need_scale=False).
    own = {"rgb": ((800, 600), (341, 256), 224), "rgb_left": ((400, 300), (195, 146), 128),
           "rgb_right": ((400, 300), (195, 146), 128), "rgb_center": ((800, 600), None, 128)}
    expect(len(steps), len(own), "pictures")
    for args in steps:
        camera, small, side = next(own[name] for name in sorted(own, reverse=True) if args["out_key"].startswith(name))
        picture = np.random.RandomState(3).randint(0, 256, (camera[1], camera[0], 3), dtype=np.uint8)
        view = Image.fromarray(picture)
        view = view if small is None else view.resize(small)
        left, top = (int(round((size - side) / 2.0)) for size in view.size)
        view = np.asarray(view.crop((left, top, left + side, top + side)), dtype=np.float32) / 255
        view = (view - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
        with patch.dict(sys.modules, torch=numpy_torch()):
            got = ImageHWCToTorchCHW(**args).run({args["in_key"]: picture})[args["out_key"]]
        np.testing.assert_allclose(np.asarray(got)[0].transpose(1, 2, 0), view, atol=1e-5, err_msg=args["out_key"])


# TCP blends the throttle and brake of its two halves as they are and limits the
# result. The pipeline had limited the network's half before, to a throttle of 0.75
# and no brake below 0.05.
@pytest.mark.parametrize("acceleration", [0.9, 0.4, -0.02, -0.7])
def test_tcp_blends_what_its_network_says(acceleration):
    pytest.importorskip("numpy")
    from team_code import pipeline_modules as stages

    spec, torch = config("tcp"), numpy_torch()
    # The peak of a Beta distribution with these parameters is at (action + 1) / 2.
    alpha, beta = ([1 + 4 * (1 + sign * action) for action in (acceleration, 0.2)] for sign in (1, -1))
    context = {"tcp_pred": {"mu_branches": torch.tensor([alpha]), "sigma_branches": torch.tensor([beta])},
               "ctrl_traj": {"steer": 0.1, "throttle": 0.5, "brake": 0.0}, "turning_status": 0}
    with patch.dict(sys.modules, torch=torch):
        stages.TCPBetaControl(**spec["TCPBetaControl"]).run(context)
    stages.TCPBlendControl(**spec["TCPBlendControl"]).run(context)
    control = context["control"]
    expect((control["steer"], control["throttle"], control["brake"]), pytest.approx(
        (0.3 * 0.2 + 0.7 * 0.1, 0.3 * max(acceleration, 0) + 0.7 * 0.5, 0.3 * max(-acceleration, 0)), abs=1e-6),
        "blended steer, throttle and brake")


# TCP's controller averages the error over its whole window from the first tick on,
# with zeros for the ticks before. The pipeline averaged over the ticks so far and
# steered almost twice as hard at the start of a route.
def test_tcp_steers_with_a_full_window_from_the_start():
    np = pytest.importorskip("numpy")
    from team_code.pipeline_modules import TCPPIDControl

    spec = config("tcp")["TCPPIDControl"]
    step, window = TCPPIDControl(**spec), deque([0.0] * spec["turn_n"], maxlen=spec["turn_n"])
    # Waypoints along a line to the right; the route's target lies further to the side.
    path = np.array([[0.3, -1.0], [0.6, -2.0], [0.9, -3.0], [1.2, -4.0]]) * 1.5
    for tick in range(60):
        with patch.dict(sys.modules, torch=numpy_torch()):
            context = {spec["pred_key"]: {"pred_wp": numpy_torch().tensor([path])}, spec["speed_key"]: 3.0,
                       spec["target_point_key"]: np.array([20.0, -20.0])}
            steer = step.run(context)[spec["out_key"]]["steer"]
        window.append((math.pi / 2 - math.atan2(1.0, 0.3)) / (math.pi / 2))
        expected = (spec["turn_KP"] * window[-1] + spec["turn_KI"] * sum(window) / len(window)
                    + spec["turn_KD"] * (window[-1] - window[-2]))
        expect(steer, pytest.approx(expected, abs=1e-6), f"steer on tick {tick}")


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
