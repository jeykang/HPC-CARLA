"""Sensor collection under shared-storage errors and CPU-only acquisition."""

import errno
import os
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest
import yaml
from audit_support import ROOT, expect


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


def lidar_attributes(sensor_types, config, **changes):
    """What the simulator is told about the LiDAR in an agent's YAML."""
    agent, wrapper, provider = sensor_types
    config = yaml.safe_load((ROOT / "leaderboard/team_code/configs" / config).read_text())
    spec = next(s for s in config["sensors"] if s["type"] == "sensor.lidar.ray_cast")
    sensors = agent._build_sensors_from_config(None, [{**spec, **changes}])
    blueprint = provider.get_world.return_value.get_blueprint_library.return_value.find.return_value
    wrapper(SimpleNamespace(sensors=lambda: sensors, sensor_interface=Mock())).setup_sensors(Mock())
    return {name: float(value) for name, value in (call[0] for call in blueprint.set_attribute.call_args_list)}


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
