import os

import pytest
from audit_support import ROOT, ROUTE


@pytest.fixture(autouse=True)
def isolated_campaign(monkeypatch, tmp_path):
    for path in (ROOT, ROOT / "tools", ROOT / "leaderboard", ROOT / "scenario_runner"):
        monkeypatch.syspath_prepend(str(path))
    for key in list(os.environ):
        if key.startswith(("SLURM_", "SLURMD_", "CARLA_", "COVERAGE_", "EVAL_CMD_", "SMOKE_")):
            monkeypatch.delenv(key)
    for key, value in {
        "PROJECT_ROOT": ROOT,
        "STATE_DIR": tmp_path / "state",
        "DATASET_DIR": tmp_path / "dataset",
        "LOG_DIR": tmp_path / "logs",
        "HPC_CARLA_STAGE_ROOT": tmp_path / "stage",
        "GPU_ID": 0,
        "GPUS_PER_NODE": 1,
        "SLURMD_NODENAME": "node-A",
    }.items():
        monkeypatch.setenv(key, str(value))


@pytest.fixture
def manager(tmp_path):
    from manage_continuous import ContinuousManager

    instance = ContinuousManager(tmp_path / "state")
    assert instance.reset_queue(["tcp"], [0], [ROUTE]) == 1
    return instance


@pytest.fixture
def server():
    # State paths and the node label are bound at module import.
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "audit_server_manager", ROOT / "carla_server_manager.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
