import os
import re
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest
from audit_support import ROOT, ROUTE


# All that a test sees of the shell that the suite runs in. On a cluster some of the many
# settings that the pipeline reads from the environment may be exported there.
KEPT = re.compile(r"PATH|HOME|USER|LANG|TMPDIR|(LC_|LD_|PYTHON|PYTEST|CONDA|VIRTUAL_ENV)\w*")


@pytest.fixture
def clean_environment():
    """Also undoes what the code under test sets: the launcher does so for its children."""
    with patch.dict(os.environ, {k: v for k, v in os.environ.items() if KEPT.fullmatch(k)}, clear=True):
        yield


@pytest.fixture(autouse=True)
def isolated_campaign(clean_environment, monkeypatch, tmp_path):
    for path in (ROOT, ROOT / "tools", ROOT / "leaderboard", ROOT / "scenario_runner"):
        monkeypatch.syspath_prepend(str(path))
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
    # The scheduler looks for evaluators on its CARLA port, 2000 by default. Tests
    # must not see one that really runs there; test_busy_server.py uses its own port.
    import manage_continuous

    monkeypatch.setattr(manage_continuous, "evaluations_on_port", lambda port: {})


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


@pytest.fixture
def agent_type():
    """The agent wrapper class, importable without CARLA, OpenCV or the leaderboard."""
    pytest.importorskip("numpy")
    dependencies = {
        "carla": MagicMock(),
        "cv2": SimpleNamespace(imencode=Mock(return_value=(True, b"png"))),
        "leaderboard.autoagents.autonomous_agent": SimpleNamespace(AutonomousAgent=object, Track=Mock()),
        "leaderboard.envs.sensor_interface": SimpleNamespace(
            CallBack=Mock(), OpenDriveMapReader=Mock(), SpeedometerReader=Mock(),
            SensorConfigurationInvalid=ValueError,
        ),
        "srunner.scenariomanager.carla_data_provider": SimpleNamespace(CarlaDataProvider=Mock()),
    }
    with patch.dict(sys.modules, dependencies):
        from team_code.consolidated_agent import ConsolidatedAgent

        yield ConsolidatedAgent
