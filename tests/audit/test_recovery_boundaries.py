"""Recovery and reporting boundaries that cross more than one output file."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import zipfile

import pytest

from audit_support import ROOT, ROUTE, checkpoint, evaluate, read_jobs


def test_terminal_publication_recovers_gpu_totals_once(manager, tmp_path, monkeypatch):
    replace = os.replace

    def lose_gpu_write(src, dst):
        if Path(dst) == manager.gpu_status_file:
            raise OSError("injected loss of GPU accounting write")
        return replace(src, dst)

    with monkeypatch.context() as fault:
        fault.setattr(os, "replace", lose_gpu_write)
        with pytest.raises(OSError, match="GPU accounting"):
            evaluate(manager, checkpoint(1, 1))
    manager.export_results(tmp_path / "export.json")
    manager.reclaim_stale(0)
    assert [row["status"] for row in read_jobs(manager.completed_file)] == ["completed"]
    totals = json.loads(manager.gpu_status_file.read_text())["nodes"]["node-A"]["0"]
    assert totals["jobs_completed"] == 1
    events = [json.loads(line) for line in (manager.state_dir / "metrics/events.jsonl").read_text().splitlines()]
    assert [event["event"] for event in events] == ["start", "end"]
    assert not manager.journal.exists()


def test_sidecar_joins_route_ids_and_preserves_zero_exposure(tmp_path):
    from tools import difficulty_model_comparison, sensitivity_matrix
    from tools.route_difficulty import DifficultyModel

    data = ROOT / "leaderboard/data"
    model = DifficultyModel(data / "training_routes", data / "scenarios")
    harvest = tmp_path / "harvest.csv"
    harvest.write_text(f"agent,route_file,route_id,weather,status\n"
                       f"tcp,{ROUTE},RouteScenario_0,0,Completed\n"
                       f"tcp,{ROUTE},RouteScenario_1,0,Completed\n")
    (tmp_path / "route_map_density.csv").write_text(
        f"route_file,route_id,n_distinct_junctions,scenario_exposure\n"
        f"{ROUTE},1,2,0\n{ROUTE},0,3,17\n")
    for loader in (sensitivity_matrix.load_rows, difficulty_model_comparison.load):
        stats = {}
        rows = loader(harvest, model, stats=stats)
        assert [(r["feat"]["geom"], r["feat"]["scen"]) for r in rows] == [(3, 17), (2, 0)]
        assert stats["reconstruction"] == "interpolated"


@pytest.mark.parametrize("agent,names", [
    ("tcp", ["tcp_model.ckpt"]),
    ("interfuser", ["interfuser.pth.tar"]),
    ("lav", ["seg_1.th", "bra_v2_9.th", "lidar_v2_7.th", "bev_v2_64.th", "uniplanner_v2_7.th"]),
])
def test_actual_weight_fetch_scripts_install_from_local_mirror(tmp_path, agent, names):
    scripts = ROOT / "leaderboard/team_code"
    target = tmp_path / "team_code" / agent
    target.mkdir(parents=True)
    shutil.copy(scripts / "fetch_checkpoint.py", target.parent)
    shutil.copy(scripts / agent / "fetch_weights.sh", target)
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    for name in names:
        with zipfile.ZipFile(mirror / name, "w") as archive:
            archive.writestr("fixture/data.pkl", name)
    source = mirror if agent == "lav" else mirror / names[0]
    env = dict(os.environ, **{agent.upper() + "_WEIGHTS_SOURCE": str(source)})
    subprocess.run(["bash", "-c", f"umask 022; bash {target}/fetch_weights.sh"], check=True, env=env)
    for name in names:
        path = target / "weights" / name if agent == "lav" else target / name
        assert path.read_bytes() == (mirror / name).read_bytes()
        # Nobody but the one who had fetched them could load the weights.
        assert path.stat().st_mode & 0o777 == 0o644


def test_ratio_report_requires_a_measurement(tmp_path):
    from tools.parse_sim_ratio import main
    log = tmp_path / "worker.log"
    log.write_text("worker started\n")
    assert main([str(log)]) != 0
    log.write_text("Ratio (Game Time / System Time) | 0.250\n")
    assert main([str(log)]) == 0


# A name that fits no file was listed as a log without data.
def test_ratio_report_says_when_there_is_no_log(tmp_path, capsys):
    from tools.parse_sim_ratio import main
    assert main([str(tmp_path / "worker_*.log")]) != 0
    assert f"No log file: {tmp_path}/worker_*.log" in capsys.readouterr().err


def test_harvest_survives_retry_reservation_before_output_move(manager, tmp_path):
    from tools.harvest_results import harvest, load_finished_jobs

    assert evaluate(manager, checkpoint(1, 2), rc=1) == 1
    assert manager.retry_failed() == 1
    state = json.loads(manager.queue_file.read_text())
    job = state["jobs"][0]
    saved_attempt = job["attempt_id"]
    job.update(status="running", previous_attempt_id=saved_attempt, attempt_id="reserved", attempts=2)
    manager.queue_file.write_text(json.dumps(state))
    rows, _ = harvest(load_finished_jobs(manager.queue_file), tmp_path / "dataset")
    assert [(r["route_index"], r["attempt_id"]) for r in rows] == [(0, saved_attempt)]
