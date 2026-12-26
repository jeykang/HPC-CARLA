"""Sensor collection under shared-storage errors and CPU-only acquisition."""

import errno
import os
import sys
import tarfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest
import yaml
from audit_support import ROOT, expect, wait_until


def archived_payloads(destination):
    files = []
    for path in destination.glob("shards/*.tar*"):
        if path.name.endswith(".tmp"):
            continue
        with tarfile.open(path) as archive:
            for entry in archive.getmembers():
                if entry.isfile():
                    files.append((entry.name, archive.extractfile(entry).read()))
    return files


def stage_ticks(stager, count):
    issued = []
    for tick in range(count):
        name, contents = f"{tick}.png", f"frame-{tick}".encode()
        (Path(stager.dir_for("rgb")) / name).write_bytes(contents)
        issued.append((f"rgb/{name}", contents))
        stager.after_tick()
    return issued


def fail_shard_publish(monkeypatch, count):
    real_replace = os.replace
    failed = []

    def replace(src, dst):
        if str(dst).endswith(".tar") and len(failed) < count:
            failed.append(str(dst))
            raise OSError(errno.ENOSPC, "fault while publishing shared tar")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", replace)
    return failed


# Audit #19: interrupted flushes keep loss below one shard.
def test_interrupted_rolls_bound_loss(tmp_path, manager, monkeypatch):
    from team_code.sensor_stager import SensorStager

    destination, staging = tmp_path / "dataset" / "route", tmp_path / "stage"
    stager = SensorStager(str(destination), str(staging), shard_size=3)
    faults = fail_shard_publish(monkeypatch, 2)
    issued = stage_ticks(stager, 8)
    # The evaluator exits without a final flush. Run the worker's actual cleanup.
    manager._purge_sensor_stage(str(destination))
    recovered = set(archived_payloads(destination))
    for base in (staging, destination):
        recovered.update(("rgb/" + p.name, p.read_bytes()) for p in base.rglob("*.png"))
    assert faults, "fault boundary never reached"
    missing = set(issued) - recovered
    expect(len(missing) < 3, True, f"missed {len(missing)} of eight issued frames at shard size three")


def test_single_failed_roll_recovers_each_payload_once(tmp_path, monkeypatch):
    from team_code.sensor_stager import SensorStager

    destination = tmp_path / "dataset" / "route"
    stager = SensorStager(str(destination), str(tmp_path / "stage"), shard_size=3)
    faults = fail_shard_publish(monkeypatch, 1)
    issued = stage_ticks(stager, 8)
    stager.finalize()
    assert len(faults) == 1
    expect(sorted(archived_payloads(destination)), sorted(issued), "complete, uncorrupted frame ledger")


@pytest.fixture
def sensor_types():
    pytest.importorskip("numpy")
    dependencies = {
        "carla": MagicMock(),
        "cv2": SimpleNamespace(imencode=Mock(return_value=(False, None))),
        "leaderboard.autoagents.autonomous_agent": SimpleNamespace(
            AutonomousAgent=object, Track=Mock()
        ),
        "leaderboard.envs.sensor_interface": SimpleNamespace(
            CallBack=Mock(),
            OpenDriveMapReader=Mock(),
            SpeedometerReader=Mock(),
            SensorConfigurationInvalid=ValueError,
        ),
        "srunner.scenariomanager.carla_data_provider": SimpleNamespace(CarlaDataProvider=Mock()),
    }
    with patch.dict(sys.modules, dependencies):
        from leaderboard.autoagents.agent_wrapper import AgentWrapper, CarlaDataProvider
        from team_code.consolidated_agent import ConsolidatedAgent

        yield ConsolidatedAgent, AgentWrapper, CarlaDataProvider


def simulated(sensor_types, specs):
    """What the simulator is told about the sensors of an agent's YAML: the attributes of the last one."""
    agent, wrapper, provider = sensor_types
    sensors = agent._build_sensors_from_config(None, specs)
    blueprint = provider.get_world.return_value.get_blueprint_library.return_value.find.return_value
    blueprint.set_attribute.reset_mock()
    provider.get_world.return_value.get_settings.return_value.fixed_delta_seconds = 0.05
    wrapper(SimpleNamespace(sensors=lambda: sensors, sensor_interface=Mock())).setup_sensors(Mock())
    return {name: float(value) for name, value in (call[0] for call in blueprint.set_attribute.call_args_list)}


def lidar_attributes(sensor_types, config, **changes):
    config = yaml.safe_load((ROOT / "leaderboard/team_code/configs" / config).read_text())
    spec = next(s for s in config["sensors"] if s["type"] == "sensor.lidar.ray_cast")
    return simulated(sensor_types, [{**spec, **changes}])


# Audit #18: spawn sensors with their configured physical parameters.
@pytest.mark.parametrize("sensor_type", ["sensor.lidar.ray_cast", "sensor.lidar.ray_cast_semantic"])
def test_lidar_blueprint_uses_requested_parameters(sensor_types, sensor_type):
    requested = {"range": 91, "points_per_second": 860000, "rotation_frequency": 15}
    attributes = lidar_attributes(sensor_types, "template.yaml.dev", type=sensor_type, **requested)
    expect({name: attributes.get(name) for name in requested}, requested, "LiDAR blueprint parameters")


# InterFuser and LAV say nothing about their LiDAR and rely on the Leaderboard's.
# The agent wrapper filled the gaps with weaker values of its own: 32 channels,
# 50 m and 100,000 points per second.
@pytest.mark.parametrize("policy", ["interfuser", "lav"])
def test_unspecified_lidar_is_the_leaderboards(sensor_types, policy):
    leaderboards = {"channels": 64, "range": 85, "points_per_second": 600000,
                    "rotation_frequency": 10, "upper_fov": 10, "lower_fov": -30}
    attributes = lidar_attributes(sensor_types, f"{policy}.yaml")
    expect({name: attributes.get(name) for name in leaderboards}, leaderboards, f"{policy}'s LiDAR")


# The settings below were dropped on the way, and the simulator used the Leaderboard's.
def test_lidar_attenuation_reaches_the_simulator(sensor_types):
    requested = {"atmosphere_attenuation_rate": 0.01, "dropoff_general_rate": 0.0,
                 "dropoff_intensity_limit": 1.0, "dropoff_zero_intensity": 0.1}
    attributes = lidar_attributes(sensor_types, "lav.yaml", **requested)
    expect({name: attributes[name] for name in requested}, requested, "LiDAR attenuation and drop-off")


# The Leaderboard reads a radar's field of view without a default: KeyError.
def test_radar_can_be_used(sensor_types):
    attributes = simulated(sensor_types, [
        {"type": "sensor.other.radar", "id": "radar", "x": 2.0, "y": 0.0, "z": 1.0, "fov": 40}])
    expect((attributes["horizontal_fov"], attributes["vertical_fov"]), (40, 40), "the radar's field of view")


# The reference's example leaves out what is zero. The Leaderboard does not know these
# defaults: KeyError again, recorded as a crash of the simulator.
def test_documented_example_can_be_driven(sensor_types):
    text = (ROOT / "leaderboard/team_code/PIPELINE_MODULES.md").read_text()
    example = yaml.safe_load(text.split("## Minimal Pipeline Example")[1].split("```yaml")[1].split("```")[0])
    simulated(sensor_types, example["sensors"])
    ids = [call[0][0] for call in sys.modules["leaderboard.envs.sensor_interface"].CallBack.call_args_list]
    expect(ids, ["rgb", "gps", "imu", "speed"], "sensors created")


CAMERA = {"type": "sensor.camera.rgb", "id": "front", "x": 1.3, "y": 0.0, "z": 2.3}


# A setting with a misspelled name went without a word, and the camera had its default.
@pytest.mark.parametrize("change, complaint", [
    ({"widht": 900}, "'front'.*no such setting: widht .*width"),
    ({"x": None}, "'front'.*x missing"),
    ({"fov": "1e2"}, "'front'.*fov is '1e2', not a number"),       # YAML reads 1e2 as text
    ({"z": float("nan")}, "'front'.*z is nan"),
    ({"type": "sensor.radar"}, "no sensor of type 'sensor.radar'"),
    ({"type": "sensor.lidar.ray_cast_semantic", "dropoff_general_rate": 0}, "no such setting: dropoff_general_rate"),
    ({"width": -5}, "'front'.*width is -5, not a positive whole number"),
    ({"height": 300.5}, "'front'.*height is 300.5, not a positive whole number"),
    ({"fov": 0}, "'front'.*fov is 0, not above 0"),
    ({"fov": 180}, "'front'.*fov is 180, not below 180"),
    ({"id": None}, "needs a type and an id"),
])
def test_sensor_that_cannot_be_built_is_refused(sensor_types, change, complaint):
    agent, _, _ = sensor_types
    with pytest.raises(ValueError, match=complaint):
        agent._build_sensors_from_config(None, [{**CAMERA, **change}])


# The Leaderboard waits for every sensor on every step. For a LiDAR with a longer
# sensor_tick it waited in vain, which counted as a crash of the simulator, three times
# over. The other sensors kept no such setting: they were read on every step.
@pytest.mark.parametrize("sensor, slow, fast", [
    ({"type": "sensor.lidar.ray_cast", "id": "lidar", "x": 0.0, "y": 0.0, "z": 2.5}, {"sensor_tick": 0.1}, {"sensor_tick": 0.05}),
    (CAMERA, {"sensor_tick": 0.2}, {"sensor_tick": 0.0}),
    ({"type": "sensor.other.imu", "id": "imu"}, {"sensor_tick": 1}, {"sensor_tick": 0.01}),
    ({"type": "sensor.speedometer", "id": "speed"}, {"reading_frequency": 5}, {"reading_frequency": 20}),
])
def test_sensor_slower_than_the_simulation_is_refused(sensor_types, sensor, slow, fast):
    with pytest.raises(ValueError, match="on every step"):
        sensor_types[0]._build_sensors_from_config(None, [{**sensor, **slow}])
    assert "sensor_tick" not in simulated(sensor_types, [{**sensor, **fast}]), "one measurement per step is the default"


# An agent class can bring its own list. What was missing in it came out only when the
# simulator was asked for the sensors, and counted as a crash of the simulator: the job
# was driven again, on a new server, with the same end.
@pytest.mark.parametrize("sensor, missing", [
    (dict(CAMERA, roll=0, pitch=0, yaw=0, width=800, height=600), "fov"),
    ({"type": "sensor.other.gnss", "id": "gps", "x": 0.0}, "y, z"),
    ({"type": "sensor.other.imu", "id": "imu", "x": 0.0, "y": 0.0, "z": 0.0}, "roll, pitch, yaw"),
])
def test_incomplete_sensor_of_an_agent_class_is_the_agents_fault(sensor_types, sensor, missing):
    _, wrapper, _ = sensor_types
    track = sys.modules["leaderboard.autoagents.autonomous_agent"].Track.return_value
    with pytest.raises(ValueError, match=rf"\[{sensor['id']}\] has no {missing}$"):
        wrapper.validate_sensor_configuration([sensor], track, "SENSORS")
    complete = dict(sensor, **{key: 0.0 for key in missing.split(", ")})
    wrapper.validate_sensor_configuration([complete], track, "SENSORS")


@pytest.fixture
def evaluator_sensors():
    """The evaluator's own sensor readers and its clock, importable without CARLA."""
    pytest.importorskip("numpy")
    tree = SimpleNamespace(behaviour=SimpleNamespace(Behaviour=object))
    provider = SimpleNamespace(CarlaDataProvider=Mock())
    with patch.dict(sys.modules, {"carla": MagicMock(), "py_trees": tree,
                                  "srunner.scenariomanager.carla_data_provider": provider}):
        for name in ("srunner.scenariomanager.timer", "leaderboard.envs.sensor_interface"):
            sys.modules.pop(name, None)
        import leaderboard.envs.sensor_interface as module

        yield module


class Route:
    """A car on one route of a route file, with a GNSS receiver and a speedometer. It drives as
    many metres per second as the number of the frame."""

    def __init__(self, module, frame):
        self.module, self.clock, self.frame = module, module.GameTime, frame
        self.clock.restart()
        self.interface = module.SensorInterface()
        self.interface._queue_timeout = 2
        car = SimpleNamespace(
            get_velocity=lambda: SimpleNamespace(x=float(self.frame), y=0.0, z=0.0),
            get_transform=lambda: SimpleNamespace(rotation=SimpleNamespace(pitch=0.0, yaw=0.0)))
        self.reader = module.SpeedometerReader(car, 20.0)
        for tag in ("speed", "gps"):
            self.interface.register_sensor(tag, "sensor", None)
        self.reader.listen(lambda value: self.interface.update_sensor("speed", value.data, value.frame))

    def tick(self):
        """The simulator's next frame, then the evaluator's step. Returns what the agent is given."""
        self.frame += 1
        self.clock.on_carla_tick(SimpleNamespace(frame=self.frame, delta_seconds=0.05000000074505806,
                                                 elapsed_seconds=self.frame * 0.05))
        self.interface.update_sensor("gps", "position", self.frame)
        return {tag: (frame, data) for tag, (frame, data) in self.interface.get_data().items()}


# The evaluator reads the speed in a thread of its own. From the second route of a file on, the thread
# sent a value before the first tick, with the number of the last frame of the route before. It stayed
# ahead in the queue: the agent got every speed a tick late, for a part of the route or all of it, and
# two frames of a job had the same name.
def test_every_speed_is_that_of_its_tick(evaluator_sensors):
    frame = 0
    for _ in range(3):
        route = Route(evaluator_sensors, frame)
        time.sleep(0.05)                # the maps and the scenarios are loaded; the thread runs
        for _ in range(4):
            given = route.tick()
            assert given == {"gps": (route.frame, "position"), "speed": (route.frame, {"speed": route.frame})}
        route.reader.destroy()
        frame = route.frame + 300


# Whatever the thread is held up by, the next tick has a speed: the evaluator waits ten seconds for one
# and then takes its absence for a crash of the simulator.
def test_no_tick_goes_without_a_speed(evaluator_sensors):
    route = Route(evaluator_sensors, 0)
    route.tick()
    sent = []

    def slow(value):                    # the evaluator is a tick ahead before the thread goes on
        sent.append(value.frame)
        if len(sent) == 1:
            route.clock.on_carla_tick(SimpleNamespace(frame=3, delta_seconds=0.05000000074505806,
                                                      elapsed_seconds=0.15))

    route.reader.listen(slow)
    route.clock.on_carla_tick(SimpleNamespace(frame=2, delta_seconds=0.05000000074505806, elapsed_seconds=0.1))
    wait_until(lambda: len(sent) == 2, 2)
    route.reader.destroy()
    assert sent == [2, 3]


# Audit #19: the summary counts only persisted camera frames.
def test_camera_write_failure_is_excluded_from_count(sensor_types, tmp_path):
    import json

    import numpy as np

    agent_type, _, _ = sensor_types
    agent = object.__new__(agent_type)
    agent.collect_data, agent.save_path = True, str(tmp_path)
    agent.sensor_data_paths = {"rgb": str(tmp_path)}
    agent._frames_saved_by_sensor, agent._stager, agent._inner_agent = {}, None, None
    agent._global_step, agent._data_collection_started_at = 0, None
    agent._extensions = []
    with pytest.raises(OSError, match="rgb"):           # run_step notes it and drives on
        agent._save_sensor_data({"rgb": (11, np.zeros((2, 2, 4), dtype=np.uint8))}, 1.0)
    agent.destroy()
    count = json.loads((tmp_path / "run_summary.json").read_text())["frames_saved_by_sensor"].get(
        "rgb", 0
    )
    expect(count, len(list(tmp_path.glob("*.png"))), "saved frames after encoder returned False")
