"""Run the shipped shell entry point in temporary project roots, without a cluster."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from audit_support import ROOT, expect


def launcher(root):
    dest = root / "examples/run_cluster.sh"
    dest.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "examples/run_cluster.sh", dest)
    return dest


def executable(path, text):
    path.write_text(text)
    path.chmod(0o755)


# Audit #15: setup provides a way to provision configured policy weights.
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
    executable(bin_dir / "python3", f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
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


# Audit #16: the comparison bundle must contain the promised report at the promised granularity.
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
    assert child in result.stderr or child == "continuous_cli.py", "the step that failed is named"
    if child != "tools/harvest_results.py":       # that one comes first
        assert (dest / "cluster_meta.txt").read_text().startswith("cluster_name: fixture")
    ready = result.returncode == 0 and "bundle ready" in result.stdout
    detail = "failed required export " + child
    if ready and child.endswith("difficulty_validation.py"):
        body = (dest / "difficulty_validation.md").read_text()
        detail += f", file-level fallback emitted={('completed file-level job' in body)}"
    expect(ready, False, detail)


# Audit #16: supply worker logs to the bundle's simulation-ratio report.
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


# Without a worker log there is no simulation speed to report. The export ended there,
# without a word, before the difficulty report and the description of the cluster.
def test_bundle_without_worker_logs(bundle):
    result, dest = bundle(failed_child="tools/parse_sim_ratio.py")
    assert result.returncode == 0 and "bundle ready" in result.stdout, result.stderr
    assert "goes without the simulation speed" in result.stderr
    expect((dest / "difficulty_validation.md").exists(), True, "report made after it")


# An export of a campaign without results emptied the bundle of the one before. Files that a later
# campaign does not have stayed in the bundle and passed for its own.
def test_bundle_is_about_one_campaign(bundle, tmp_path):
    dest = tmp_path / "results/fixture"
    dest.mkdir(parents=True)
    earlier = ["cluster_meta.txt", "harvest_summary.txt", "outcomes.txt", "per_route_results.csv", "sim_ratio.txt", "my_notes.txt"]
    for name in earlier:
        (dest / name).write_text("of an earlier campaign")
    result, _dest = bundle(failed_child="tools/harvest_results.py")
    assert result.returncode != 0 and "[FAILED] python3 tools/harvest_results.py" in result.stderr
    expect({path.name: path.read_text() for path in dest.iterdir()}, dict.fromkeys(earlier, "of an earlier campaign"), "bundle")

    result, _dest = bundle(failed_child="tools/parse_sim_ratio.py")
    assert result.returncode == 0, result.stderr
    names = {path.name for path in dest.iterdir()}
    expect(("sim_ratio.txt" in names, "sim_ratio.txt.part" in names, "my_notes.txt" in names), (False, False, True), "files left")
    assert (dest / "outcomes.txt").read_text() != "of an earlier campaign"


@pytest.fixture
def submitted(tmp_path):
    """Runs a command of the launcher; returns the arguments that continuous_cli.py got, and the result."""
    script = launcher(tmp_path)
    for route_file in ("training_routes/routes_town07_tiny.xml", "validation_routes/routes_town09_tiny.xml"):
        (tmp_path / "leaderboard/data" / route_file).parent.mkdir(parents=True)
        (tmp_path / "leaderboard/data" / route_file).touch()
    (tmp_path / "continuous_cli.py").write_text(
        "import json, sys\njson.dump(sys.argv[1:], open('arguments', 'w'))\n")

    def run(*command, edit=lambda text: text, **settings):
        script.write_text(edit((ROOT / "examples/run_cluster.sh").read_text()))
        (tmp_path / "arguments").unlink(missing_ok=True)
        environment = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_")}
        result = subprocess.run(["bash", str(script), *command], cwd=tmp_path, env=dict(environment, **settings),
                                capture_output=True, text=True, check=False)
        got = tmp_path / "arguments"
        return (json.loads(got.read_text()) if got.exists() else None), result

    return run


# A misspelled kind ended the launcher without a word. A kind without files queued every
# route file there is. Queues are built from the training routes only.
@pytest.mark.parametrize("kind, complaint", [("long", "unknown ROUTES_KIND=long"), ("short", "no route files of kind 'short'")])
def test_launcher_says_what_is_wrong_with_the_routes(submitted, kind, complaint):
    arguments, result = submitted("run", ROUTES_KIND=kind)
    expect((arguments, result.returncode), (None, 2), "nothing submitted")
    assert complaint in result.stderr, result.stderr
    arguments, _ = submitted("run", ROUTES_KIND="tiny")
    begin = arguments.index("--routes") + 1
    expect(arguments[begin:begin + 2], ["routes_town07_tiny.xml", "--slurm-nodes"], "routes of the kind that has files")


# Started from an interactive job, the launcher took that job's nodes and GPUs for the new one.
def test_launcher_does_not_copy_the_job_it_is_started_from(submitted):
    inside = dict(SLURM_JOB_ID="77", SLURM_NODELIST="gpu01", SLURM_GPUS_PER_NODE="1")
    arguments, result = submitted("run", **inside)
    expect(("--slurm-nodelist" in arguments, arguments[arguments.index("--slurm-gpus") + 1]), (False, "8"),
           "nodes pinned, GPUs per node")
    assert "inside SLURM job 77" in result.stderr
    arguments, _ = submitted("run", SLURM_NODELIST="gpu01", SLURM_GPUS_PER_NODE="4")
    expect((arguments[arguments.index("--slurm-nodelist") + 1], arguments[arguments.index("--slurm-gpus") + 1]),
           ("gpu01", "4"), "settings given to the launcher itself")


def test_launcher_passes_other_options_on(submitted):
    def edit(text):
        assert text.count("\nSLURM_EXTRA=()") == 1
        return text.replace("\nSLURM_EXTRA=()", '\nSLURM_EXTRA=(--constraint=l40s "--gres=gpu:$SLURM_GPUS_PER_NODE")')

    arguments, _ = submitted("resume", edit=edit)
    expect([a for a in arguments if a.startswith("--slurm-extra")],
           ["--slurm-extra=--constraint=l40s", "--slurm-extra=--gres=gpu:8"], "options")


# "harvest_results.py not present" was the answer to every failure of it.
def test_summary_shows_why_a_part_is_missing(submitted, tmp_path):
    (tmp_path / "tools").mkdir()
    for name in ("harvest_results", "verification_report", "classify_outcomes", "parse_sim_ratio", "difficulty_validation"):
        (tmp_path / f"tools/{name}.py").write_text("import sys\nsys.exit('the reason of ' + sys.argv[0])\n")
    _, result = submitted("summary")
    expect(result.returncode, 0, "exit status")
    for name in ("harvest_results", "difficulty_validation"):
        assert f"the reason of tools/{name}.py" in result.stderr
        assert f"(no result: 'python3 tools/{name}.py' ended with status 1)" in result.stdout
