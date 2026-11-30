"""Exercise the six configured model pipelines through a full tick inside the GPU image."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from team_code.pipeline_engine import PIPELINE_STOP_KEY, PipelineEngine

_CONFIGS = sorted((Path(__file__).resolve().parents[1] / "leaderboard/team_code/configs").glob("*.yaml"))


def sensor_payloads(np, sensors):
    rng = np.random.RandomState(17)
    data = {}
    for sensor in sensors:
        kind = sensor["type"]
        if kind == "sensor.camera.rgb":
            value = rng.randint(0, 256, (sensor["height"], sensor["width"], 4), dtype=np.uint8)
        elif kind == "sensor.lidar.ray_cast":
            value = rng.uniform([-15, -15, -2, 0], [15, 15, 2, 1], (4096, 4)).astype(np.float32)
        elif kind == "sensor.other.gnss":
            value = np.zeros(3, dtype=np.float64)
        elif kind == "sensor.other.imu":
            value = np.zeros(7, dtype=np.float64)
        elif kind == "sensor.speedometer":
            value = {"speed": 2.0}
        else:
            pytest.fail("Missing synthetic input for " + kind)
        data[sensor["id"]] = value
    return data


@pytest.mark.heavy
@pytest.mark.parametrize("cfg_path", _CONFIGS, ids=lambda p: p.stem)
def test_agent_pipeline_produces_control(cfg_path):
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    import yaml

    if not torch.cuda.is_available():
        pytest.skip("configured model runners require CUDA")

    cfg = yaml.safe_load(cfg_path.read_text())
    engine = PipelineEngine(cfg["pipeline"])
    agent = SimpleNamespace()
    engine.setup(agent, cfg)
    agent._global_plan = [({"lat": i * 0.0001, "lon": 0.0, "z": 0.0}, SimpleNamespace(value=4))
                          for i in range(12)]
    payloads = sensor_payloads(np, cfg["sensors"])
    last_control = None
    with torch.no_grad():
        for frame in range(10):
            ctx = engine.run({
                "agent": agent, "config": cfg, "external_config": None,
                "input_data": {name: (frame, data) for name, data in payloads.items()},
                "global_step": frame, "timestamp": frame / 20.0, "last_control": last_control,
            })
            control = ctx["control"]
            if not ctx.get(PIPELINE_STOP_KEY):
                for key, lo in (("steer", -1.0), ("throttle", 0.0), ("brake", 0.0)):
                    assert lo <= float(control[key]) <= 1.0, (key, control)
                return
            last_control = SimpleNamespace(**control) if isinstance(control, dict) else control
    pytest.fail("Pipeline produced only warm-up controls")
