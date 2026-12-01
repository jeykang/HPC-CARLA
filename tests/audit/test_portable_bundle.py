"""Run the shipped shell entry point in temporary project roots, without a cluster."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from audit_support import ROOT, expect, finding


def launcher(root):
    dest = root / "examples/run_cluster.sh"
    dest.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "examples/run_cluster.sh", dest)
    return dest


def executable(path, text):
    path.write_text(text)
    path.chmod(0o755)


@finding(15, "setup provides a way to provision configured policy weights")
@pytest.mark.parametrize("agent", ["tcp", "interfuser", "lav"])
def test_setup_can_provision_missing_policy_weights(tmp_path, agent):
    script = launcher(tmp_path)
    # The guide's documented opt-in mechanism is to edit the roster in the launcher.
    lines = script.read_text().splitlines()
    (roster,) = [i for i, line in enumerate(lines) if line.startswith("AGENTS=(")]
    lines[roster] = f"AGENTS=({agent})"
    script.write_text("\n".join(lines) + "\n")
    team = tmp_path / "leaderboard/team_code"
    (team / "configs").mkdir(parents=True)
    config_file = ROOT / "leaderboard/team_code/configs" / (agent + ".yaml")
    shutil.copyfile(config_file, team / "configs" / config_file.name)
    paths = set()
    for stage in yaml.safe_load(config_file.read_text())["pipeline"]:
        for key, value in stage.get("args", {}).items():
            if key in {
                "checkpoint_path",
                "encoder_checkpoint",
                "decoder_checkpoint",
                "bev_checkpoint_path",
            }:
                paths.add(str(Path(value).relative_to("/workspace")))
    assert paths
    # Keep any genuinely shipped checkpoints. Replace only transport for a
    # fetch entry point present in the checkout; the launcher must discover it.
    for name in paths:
        if (ROOT / name).is_file():
            (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / name).write_bytes(b"bundled")
    fetch = Path("leaderboard/team_code") / agent / "fetch_weights.sh"
    if (ROOT / fetch).is_file():
        (tmp_path / fetch).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / fetch).write_text("python3 provide_checkpoint.py\n")
    (tmp_path / "provide_checkpoint.py").write_text(
        "from pathlib import Path\n"
        f"for name in {sorted(paths)!r}:\n"
        "    path = Path(name)\n    path.parent.mkdir(parents=True, exist_ok=True)\n    path.write_bytes(b'fixture')\n"
    )
    (tmp_path / "continuous_cli.py").write_text(
        "import sys\nassert sys.argv[1:] == ['validate-config', '--all']\n"
    )
    (tmp_path / "carla_official.sif").touch()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for cmd in ["sbatch", "singularity", "curl", "wget", "git"]:
        executable(bin_dir / cmd, "#!/bin/sh\nexit 91\n")
    (bin_dir / "python3").symlink_to(sys.executable)
    env = dict(
        os.environ, PATH=f"{bin_dir}:/usr/bin:/bin", CARLA_SIF=str(tmp_path / "carla_official.sif")
    )
    result = subprocess.run(
        ["bash", str(script), "setup"],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    missing = [name for name in sorted(paths) if not (tmp_path / name).is_file()]
    expect(
        (result.returncode, missing),
        (0, []),
        f"{agent} clean setup with reachable local fetch transport",
    )


@pytest.fixture
def bundle(tmp_path):
    script = launcher(tmp_path)
    (tmp_path / "tools").symlink_to(ROOT / "tools", target_is_directory=True)
    (tmp_path / "leaderboard").symlink_to(ROOT / "leaderboard", target_is_directory=True)
    state = tmp_path / "collection_state"
    state.mkdir()
    sample = {
        "id": 1,
        "agent": "tcp",
        "town": "07",
        "route": "routes_town07_tiny.xml",
        "status": "completed",
        "weather": 0,
        "score_composed": 90,
        "score_route": 90,
    }
    for name in ["job_queue.json", "completed_jobs.json"]:
        (state / name).write_text(json.dumps({"jobs": [sample]}))
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "worker_node-A_gpu0.log").write_text("Ratio (System Time / Game Time) | 0.200\n")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    executable(bin_dir / "nvidia-smi", "#!/bin/sh\nexit 1\n")

    def run(failed_child=None, real_child=None):
        python = bin_dir / "python3"
        executable(
            python,
            "#!"
            + sys.executable
            + "\nimport os, sys\n"
            + "args = sys.argv[1:]\n"
            + f"if args[0] == {failed_child!r}:\n"
            "    if args[0] != 'tools/difficulty_validation.py' or '--per-route' in args: sys.exit(32)\n"
            + f"if args[0] == {real_child!r}: os.execv(sys.executable, [sys.executable, *args])\n",
        )
        env = dict(
            os.environ,
            CLUSTER_NAME="fixture",
            PATH=f"{bin_dir}:/usr/bin:/bin",
            STATE_DIR=str(state),
            LOG_DIR=str(logs),
            MPLCONFIGDIR=str(tmp_path / "mpl"),
        )
        result = subprocess.run(
            ["bash", str(script), "export"],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        return result, tmp_path / "results/fixture"

    return run


@finding(16, "the comparison bundle must contain the promised report at the promised granularity")
@pytest.mark.parametrize(
    "child",
    [
        "continuous_cli.py",
        "tools/harvest_results.py",
        "tools/classify_outcomes.py",
        "tools/verification_report.py",
        "tools/difficulty_validation.py",
    ],
)
def test_ready_bundle_requires_successful_exports(bundle, child):
    result, dest = bundle(
        failed_child=child, real_child=child if child.endswith("difficulty_validation.py") else None
    )
    ready = result.returncode == 0 and "bundle ready" in result.stdout
    detail = "failed required export " + child
    if ready and child.endswith("difficulty_validation.py"):
        body = (dest / "difficulty_validation.md").read_text()
        detail += f", file-level fallback emitted={('completed file-level job' in body)}"
    expect(ready, False, detail)


@finding(16, "supply worker logs to the bundle's simulation-ratio report")
def test_ready_bundle_reports_measured_ratio(bundle):
    result, dest = bundle(real_child="tools/parse_sim_ratio.py")
    assert result.returncode == 0
    lines = (dest / "sim_ratio.txt").read_text().splitlines()
    overall = [line for line in lines if line.startswith("OVERALL:")]
    import re

    expect(
        any(re.search(r"n=\s*1\b", line) and re.search(r"mean=0\.200\b", line) for line in overall),
        True,
        "one measured ratio of 0.2",
    )
