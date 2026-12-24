"""Drive the original TCP, InterFuser and LAV agents and their pipelines side by side.

tcp.yaml, interfuser.yaml and lav.yaml promise the behaviour of the agents in
team_code/{tcp,interfuser,lav}/*_agent.py. Each test gives both the same sensor data
and compares, tick by tick, what reaches the networks and what reaches the car. The
networks are stand-ins with plausible answers, so this needs neither weights nor a
GPU nor CARLA, but it needs torch, torchvision and OpenCV: run it in the container.
The repository has no original agent for CILRS, NEAT and Roach. The last tests look at
the real networks.
"""
import copy
import importlib
import math
import sys
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("cv2")
pytest.importorskip("PIL.Image")

import _mock_carla

TEAM_CODE = Path(__file__).resolve().parents[1] / "leaderboard" / "team_code"
TICKS = 170


class RoadOption(Enum):
    VOID, LEFT, RIGHT, STRAIGHT, LANEFOLLOW, CHANGELANELEFT, CHANGELANERIGHT = -1, 1, 2, 3, 4, 5, 6


class Transform:
    """carla.Transform, as far as LAV's camera geometry needs it: a yaw and a position."""

    def __init__(self, location, rotation=None):
        self.location, self.rotation = location, rotation

    def get_matrix(self):
        yaw = math.radians(getattr(self.rotation, "yaw", 0.0))
        at = self.location
        return [[math.cos(yaw), -math.sin(yaw), 0.0, at.x], [math.sin(yaw), math.cos(yaw), 0.0, at.y],
                [0.0, 0.0, 1.0, at.z], [0.0, 0.0, 0.0, 1.0]]

    def get_inverse_matrix(self):
        return np.linalg.inv(np.array(self.get_matrix())).tolist()


def point(x=0.0, y=0.0, z=0.0, **angles):
    return SimpleNamespace(x=x, y=y, z=z, **angles)


NO_COMPASS = (108, 109)     # ticks on which it is NaN, "for a few frames" as TCP's own agent says
CARLA = SimpleNamespace(VehicleControl=_mock_carla.VehicleControl, Location=point, Rotation=point, Transform=Transform)


@pytest.fixture
def stand_ins():
    """Everything the agents import that is neither under test nor at hand."""
    modules = {
        "carla": CARLA,
        "easydict": SimpleNamespace(EasyDict=dict),
        "matplotlib": SimpleNamespace(cm=None),
        "matplotlib.cm": SimpleNamespace(),
        "agents.navigation.local_planner": SimpleNamespace(RoadOption=RoadOption),
        "leaderboard.autoagents": SimpleNamespace(autonomous_agent=None),
        "leaderboard.autoagents.autonomous_agent": SimpleNamespace(
            AutonomousAgent=object, Track=SimpleNamespace(SENSORS=1)),
        "imp": SimpleNamespace(load_source=lambda name, path: importlib.import_module(
            "team_code.interfuser.interfuser_config")),
    }
    modules["leaderboard.autoagents"].autonomous_agent = modules["leaderboard.autoagents.autonomous_agent"]
    to, cpu, device = torch.Tensor.to, torch.Tensor.cpu, torch.device
    with patch.dict(sys.modules, modules), \
            patch.object(torch, "load", lambda *a, **k: {"state_dict": {}}), \
            patch.object(torch, "device", lambda name: device("cpu")), \
            patch.object(torch.nn.Module, "cuda", lambda self: self), \
            patch.object(torch.Tensor, "cuda", lambda self: self.clone()), \
            patch.object(torch.Tensor, "cpu", lambda self: cpu(self).clone()), \
            patch.object(torch.Tensor, "to", lambda self, *a, **k: to(
                self, *["cpu" if x == "cuda" else x for x in a], **k).clone()):
        yield modules


def tensor(values):
    return torch.tensor(values, dtype=torch.float32)


def numbers(name, value):
    """Every number in a network's input, by where it stands: {"0.rgb": array, ...}."""
    if not isinstance(value, (dict, list, tuple)):
        return {name: np.array(value)}
    entries = value.items() if isinstance(value, dict) else enumerate(value)
    return {where: array for key, entry in entries for where, array in numbers(f"{name}.{key}", entry).items()}


class Network(torch.nn.Module):
    """A network that notes what it is given and answers with `answer(call, *inputs)`."""

    def __init__(self, answer):
        super().__init__()
        self.answer, self.seen = answer, []

    def forward(self, *inputs):
        self.seen.append(numbers("input", inputs))
        return self.answer(len(self.seen), *inputs)

    def load_state_dict(self, state, strict=True):
        return None

    def to(self, device):
        return self


def path(call, bend, speed, points, seconds=0.5):
    """`points` waypoints of a curve ahead, x to the right and y backwards, as all three networks give them."""
    heading, x, y, out = 0.0, 0.0, 0.0, []
    for _ in range(points):
        heading += bend * seconds
        x += speed * seconds * math.sin(heading)
        y -= speed * seconds * math.cos(heading)
        out.append([x, y])
    return tensor(out)


def drive():
    """Position, heading and speed on each tick: from rest straight on, round a left turn, a stop, and on."""
    x, y, yaw, speed = 12.0, -7.0, -90.0, 0.0
    for tick in range(TICKS):
        speed = 0.0 if 120 <= tick < 135 else min(7.0, speed + 0.2)
        if 60 <= tick < 100:
            yaw -= 90.0 / 40
        x += speed * 0.05 * math.cos(math.radians(yaw))
        y += speed * 0.05 * math.sin(math.radians(yaw))
        yield x, y, yaw, speed


def gps(x, y):
    return {"lat": -y / 111324.60662786, "lon": x / 111319.490945, "z": 0.0}


def global_plan():
    """A route a little beside the driven path, with a lane change, a turn and a VOID on it.

    It ends far beyond the drive. A last point straight behind the car would leave the side to
    steer to, and with it the whole comparison, to the rounding of a float.
    """
    commands = {0: RoadOption.LANEFOLLOW, 15: RoadOption.CHANGELANERIGHT, 30: RoadOption.LANEFOLLOW,
                50: RoadOption.LEFT, 75: RoadOption.LEFT, 100: RoadOption.VOID, 160: RoadOption.LANEFOLLOW}
    driven = [(x + 0.3, y + 0.2) for x, y, _, _ in drive()]
    plan = [(gps(*driven[tick]), command) for tick, command in commands.items()]
    return plan + [(gps(driven[-1][0] - 60.0, driven[-1][1]), RoadOption.LANEFOLLOW)]


def sensor_data(sensors):
    """What the Leaderboard hands an agent with these sensors on each tick of the drive."""
    rng = np.random.RandomState(5)
    for tick, (x, y, yaw, speed) in enumerate(drive()):
        data = {}
        for sensor in sensors:
            kind = sensor["type"]
            if kind == "sensor.camera.rgb":
                height, width = sensor["height"], sensor["width"]
                blocks = rng.randint(0, 256, (height // 16 + 1, width // 16 + 1, 4), dtype=np.uint8)
                value = blocks.repeat(16, axis=0).repeat(16, axis=1)[:height, :width]
            elif kind.startswith("sensor.lidar"):
                value = np.concatenate([rng.uniform([-3, -15, -2], [30, 15, 1], (400, 3)), rng.rand(400, 1)], 1)
                value = value.astype(np.float32)
            elif kind == "sensor.other.gnss":
                value = np.array([gps(x, y)["lat"], gps(x, y)["lon"], 0.0])
            elif kind == "sensor.other.imu":
                compass = math.nan if tick in NO_COMPASS else math.radians((yaw + 90) % 360)
                value = np.array([0, 0, 9.8, 0, 0, 0, compass])
            else:
                value = {"speed": speed}
            data[sensor["id"]] = (tick, value)
        yield data


def pipeline_agent(config):
    """The agent the evaluator drives, with the YAML's pipeline and everything on the CPU."""
    def on_cpu(value):
        if isinstance(value, dict):
            return {key: on_cpu(entry) for key, entry in value.items()}
        return [on_cpu(entry) for entry in value] if isinstance(value, list) else "cpu" if value == "cuda" else value

    from team_code.consolidated_agent import ConsolidatedAgent

    agent = object.__new__(ConsolidatedAgent)
    agent._global_step, agent._pipeline_last_control = -1, None
    agent._pipeline, agent._inner_agent, agent._sensor_list = None, None, None
    agent._config, agent.external_config, agent.collect_data = on_cpu(config), {}, False
    for name in ("_ensure_config_loaded", "_ensure_extensions_loaded",
                 "_initialize_data_collection", "_call_extension_hook_chain"):
        setattr(agent, name, lambda *args, **kwargs: None)
    agent._ensure_pipeline_or_inner_loaded()
    return agent


def compare(original, pipeline, networks, names, sensors):
    """Give both agents the same drive and compare what they ask their networks and answer.

    `networks` lists the stand-ins made so far, as (name, network). The original makes its own in
    setup(), the pipeline on its first tick or later, so each name's first one is the original's.
    """
    controls = []
    for tick, data in enumerate(sensor_data(sensors)):
        controls.append([agent.run_step(copy.deepcopy(data), tick * 0.05) for agent in (original, pipeline)])
    for name in names:
        first, second = [network for label, network in networks if label == name]
        calls = len(first.seen), len(second.seen)
        assert calls[0] == calls[1] >= TICKS - 1, f"calls of the {name} network (original, pipeline): {calls}"
        for call, (given, got) in enumerate(zip(first.seen, second.seen)):
            assert sorted(given) == sorted(got), f"inputs of the {name} network"
            for where in given:
                np.testing.assert_allclose(got[where], given[where], rtol=0, atol=1e-5,
                                           err_msg=f"{where} of the {name} network in call {call}")
    values = np.array([[(c.steer, c.throttle, c.brake) for c in pair] for pair in controls])
    np.testing.assert_allclose(values[:, 1], values[:, 0], rtol=0, atol=1e-5,
                               err_msg="(steer, throttle, brake) per tick, pipeline against original")
    return values[:, 0]


def tcp_network(made):
    """TCP's network with its own post-processing and plausible predictions; every one built is noted in `made`."""
    from team_code.tcp.TCP import model

    class Tcp(Network):
        process_action, control_pid = model.TCP.process_action, model.TCP.control_pid
        _get_action_beta = model.TCP._get_action_beta

        def __init__(self, config):
            super().__init__(self.predict)
            self.config = config
            self.turn_controller = model.PIDController(config.turn_KP, config.turn_KI, config.turn_KD, config.turn_n)
            self.speed_controller = model.PIDController(
                config.speed_KP, config.speed_KI, config.speed_KD, config.speed_n)
            made.append(("policy", self))

        @staticmethod
        def predict(call, *_):
            # From full throttle to full brake, with a stretch of hardly any brake, and long enough turns.
            acc, steer = math.sin(call / 7.0) * (1.0 if call % 50 < 35 else 0.04), 0.8 * math.sin(call / 25.0)
            alpha, beta = zip(*[(1 + 5 * (1 + v), 1 + 5 * (1 - v)) for v in (acc, steer)])
            if call % 17 == 0:
                alpha, beta = (0.5, 2.0), (0.7, 0.6)
            speed = 0.3 if call % 60 > 50 else 5.0 + 2.0 * math.sin(call / 11.0)
            return {"mu_branches": tensor([alpha]), "sigma_branches": tensor([beta]),
                    "pred_wp": path(call, 0.8 * math.sin(call / 25.0), speed, 4)[None]}

    return patch.object(model, "TCP", Tcp)


def test_tcp(stand_ins):
    made = []
    with tcp_network(made):
        from team_code.tcp.tcp_agent import TCPAgent

        original = object.__new__(TCPAgent)
        original.setup("no checkpoint")
        config = yaml.safe_load((TEAM_CODE / "configs/tcp.yaml").read_text())
        pipeline = pipeline_agent(config)
        original._global_plan = pipeline._global_plan = global_plan()
        # The original also asks for a view from above, which it only stores.
        above = {"type": "sensor.camera.rgb", "id": "bev", "width": 8, "height": 8}
        driven = compare(original, pipeline, made, ["policy"], config["sensors"] + [above])
    assert driven[:, 1].max() == pytest.approx(0.75), "the drive should reach the throttle's limit"
    assert (driven[:, 2] > 0.5).any(), "the drive should brake hard"


def test_way_back_to_the_original_tcp(stand_ins, monkeypatch, tmp_path):
    """The recipe in tcp.yaml's header, followed to the letter: the wrapper drives the original class."""
    from test_config_schema import _recipe

    made = []
    with tcp_network(made):
        from team_code.tcp.tcp_agent import TCPAgent

        original = object.__new__(TCPAgent)
        original.setup("no checkpoint")
        monkeypatch.setenv("SAVE_PATH", str(tmp_path))      # as the scheduler sets them for every job
        monkeypatch.setenv("ROUTES", "/workspace/leaderboard/data/routes_town07_tiny.xml")
        config = _recipe(TEAM_CODE / "configs/tcp.yaml")
        workspace = str(TEAM_CODE.parents[1])
        wrapped = pipeline_agent({key: {name: value.replace("/workspace", workspace) for name, value in entry.items()}
                                  for key, entry in config.items()})
        original._global_plan = wrapped._inner_agent._global_plan = global_plan()
        compare(original, wrapped, made, ["policy"], wrapped.sensors())


def test_interfuser(stand_ins):
    made = []

    def answer(call, given):
        meta = torch.rand((1, 400, 7), generator=torch.Generator().manual_seed(call)) * tensor([0.02, 1, 1, 1, 2, 2, 5])
        if call % 23 > 17:
            meta[0, 90:93, 0] = 0.9  # a car ahead now and then
        red = [3.0, 0.0] if call % 41 > 36 else [-3.0, 0.0]
        waypoints = path(call, 0.1 * math.sin(call / 9.0), 4.0 + call % 3, 10)
        return meta, waypoints[None], tensor([[3.0, 0.0]]), tensor([red]), tensor([[3.0, 0.0]]), None

    def interfuser_baseline(**options):
        made.append(("policy", Network(answer)))
        return made[-1][1]

    package = "team_code.interfuser.interfuser"
    vendored = {name: SimpleNamespace(__path__=[]) for name in (package, package + ".timm", package + ".timm.models")}
    vendored[package + ".timm.models.interfuser"] = SimpleNamespace(interfuser_baseline=interfuser_baseline)
    with patch.dict(sys.modules, vendored):
        from team_code.interfuser.interfuser_agent import InterfuserAgent

        original = object.__new__(InterfuserAgent)
        original.setup("interfuser_config.py")
        config = yaml.safe_load((TEAM_CODE / "configs/interfuser.yaml").read_text())
        pipeline = pipeline_agent(config)
        original._global_plan = pipeline._global_plan = global_plan()
        driven = compare(original, pipeline, made, ["policy"], config["sensors"])
    assert (driven[:, 1] > 0).any() and (driven[:, 2] > 0).any(), "the drive should accelerate and brake"


def test_lav(stand_ins):
    made = []

    def network(name, answer):
        def build(*args, **kwargs):
            built = Network(answer)
            built.infer = built.forward
            made.append((name, built))
            return built
        return build

    def segmentation(call, images):  # classes that depend on the picture
        level = images / 25.5 - 5
        return torch.cat([level[:, :1] * 0, level, level[:, :1] * 0 - 5], 1)

    def lidar(call, points, counts):
        nothing = torch.full((1, 2, 32, 32), -9.0)
        return torch.zeros((1, 384, 1, 1)), nothing, nothing * 0, nothing * 0, torch.zeros((1, 3, 1, 1))

    def plan(call, features, detections, command, target):
        ahead = target / max(float(target.norm()), 1e-6)
        steps = torch.arange(1, 21).float()[:, None]
        wanted = ahead * steps * (0.2 + 0.02 * command)
        return wanted, wanted + tensor([0.05, 0.0]) * steps, torch.zeros((0, 6, 20, 2)), torch.zeros((0, 6))

    models = "team_code.lav.models."
    vendored = {
        models + "rgb": SimpleNamespace(
            RGBSegmentationModel=network("segmentation", segmentation),
            RGBBrakePredictionModel=network("brake", lambda call, *_: tensor([1.0 if call % 90 > 85 else 0.0]))),
        models + "lidar": SimpleNamespace(LiDARModel=network("LiDAR", lidar)),
        models + "uniplanner": SimpleNamespace(UniPlanner=network("planning", plan)),
        models + "bev_planner": SimpleNamespace(BEVPlanner=network("teacher", None)),
    }
    with patch.dict(sys.modules, vendored):
        from team_code.lav.lav_agent import LAVAgent

        original = object.__new__(LAVAgent)
        original.setup(str(TEAM_CODE / "lav/config.yaml"))
        original.visualize = lambda *args, **kwargs: None
        config = yaml.safe_load((TEAM_CODE / "configs/lav.yaml").read_text())
        pipeline = pipeline_agent(config)
        original._global_plan = pipeline._global_plan = global_plan()
        driven = compare(original, pipeline, made, ["segmentation", "brake", "LiDAR", "planning"], config["sensors"])
    assert (driven[:, 1] > 0).any() and (driven[:, 2] > 0).any(), "the drive should accelerate and brake"


@pytest.mark.parametrize("name", ["cilrs", "interfuser", "lav", "neat", "roach", "tcp"])
def test_networks_need_no_download(name, stand_ins, monkeypatch, tmp_path):
    """The checkpoint holds every weight: a node without internet must not have to fetch ImageNet's first."""
    if name == "interfuser":
        pytest.importorskip("timm")

    def download(url, *args, **kwargs):
        pytest.fail(f"{name}.yaml downloads {url}")

    monkeypatch.setenv("TORCH_HOME", str(tmp_path))     # which holds nothing from an earlier download
    monkeypatch.setattr(torch.hub, "download_url_to_file", download)
    monkeypatch.setattr(torch.nn.Module, "load_state_dict", lambda *args, **kwargs: None)
    built = []
    real = torch.nn.Module.eval
    monkeypatch.setattr(torch.nn.Module, "eval", lambda self: built.append(type(self).__name__) or real(self))

    agent = pipeline_agent(yaml.safe_load((TEAM_CODE / f"configs/{name}.yaml").read_text()))
    for step in agent._pipeline._modules:               # what is not loaded yet comes with the first tick
        for load in ("_load", "_load_model", "_ensure_net"):
            getattr(step, load, lambda: None)()
    assert built, "no network was built"


def test_lav_pillar_maximum():
    """LAV's network takes, per pillar and feature, the largest value of the pillar's points."""
    from team_code.lav.models.point_pillar import _scatter_max

    random = torch.Generator().manual_seed(1)
    for points, pillars in ((1, 1), (7, 7), (50, 3), (400, 390), (3000, 200)):
        values = torch.randn((points, 5), generator=random)
        pillar = torch.cat([torch.arange(pillars), torch.randint(pillars, (points - pillars,), generator=random)])
        largest = torch.stack([values[pillar == index].max(dim=0)[0] for index in range(pillars)])
        assert torch.equal(_scatter_max(values, pillar), largest), f"{points} points in {pillars} pillars"
