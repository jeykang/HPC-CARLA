"""genfig.py and topo_map.py on the files of a small campaign. Needs matplotlib and pandas, like the scripts."""

import csv
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

Image = pytest.importorskip("PIL.Image")
pytest.importorskip("matplotlib")
pytest.importorskip("pandas")
import genfig  # noqa: E402
import topo_map  # noqa: E402


def png(colour, size=(4, 3)):
    data = io.BytesIO()
    Image.new("RGB", size, colour).save(data, "PNG")
    return data.getvalue()


@pytest.fixture
def campaign(tmp_path):
    """Four evaluations in allocation 77, two server starts for them, and camera images in both layouts."""
    state, dataset = tmp_path / "state", tmp_path / "dataset"
    (state / "metrics/servers/node-A").mkdir(parents=True)
    job = {"agent": "tcp", "route": "routes_town01_tiny.xml", "town": "01", "allocation_id": "77",
           "start_time": "2026-07-16T07:00:00Z", "end_time": "2026-07-16T09:00:00Z"}
    (state / "completed_jobs.json").write_text(json.dumps({"jobs": [
        dict(job, weather=0, duration=3600, score_composed=10.0),
        dict(job, weather=2, duration=600, score_composed=30.0),
        dict(job, weather=10, duration=600),
        # In July 2026 completed jobs had no duration, and the span could hold a day of waiting.
        dict(job, weather=3, duration=None, start_time="2026-07-16T08:00:00Z", end_time="2026-07-17T08:00:00Z"),
    ]}))
    (state / "runtime_estimates.json").write_text('{"default": 3600}')
    start = {"event": "boot", "listening": True, "ready_seconds": 90.0, "slurm_job_id": "77", "ts": "2026-07-16T06:58:00+00:00"}
    (state / "metrics/servers/node-A/carla_pool.jsonl").write_text("".join(json.dumps(event) + "\n" for event in (
        dict(start, ready_seconds=300.0, slurm_job_id="12"), start, dict(start, ready_seconds=110.0),
        dict(start, listening=False, ready_seconds=None))))

    loose = dataset / "interfuser/weather_2/map_01/routes_town01_tiny"
    for folder, colour in (("rgb", "red"), ("rgb_left", "lime"), ("rgb_right", "blue")):
        (loose / folder).mkdir(parents=True)
        for frame in range(3):
            (loose / folder / f"{frame:04d}.png").write_bytes(png(colour))
    packed = dataset / "tcp/weather_10/map_01/routes_town01_tiny/shards"
    packed.mkdir(parents=True)
    for number in range(2):
        with tarfile.open(packed / f"shard_{number:05d}.tar", "w") as tar:
            for name in ("lidar_top/7.npy", f"rgb_rgb/{number}0.png", f"rgb_rgb/{number}1.png"):
                data = png("yellow")
                member = tarfile.TarInfo(name)
                member.size = len(data)
                tar.addfile(member, io.BytesIO(data))
    (packed / "shard_00002.tar.tmp").write_bytes(b"half a shard")
    moved = dataset / ".previous_attempts/a1/tcp/weather_0/map_01/routes_town01_tiny/rgb_rgb"
    moved.mkdir(parents=True)
    return state, dataset


def draw(monkeypatch, tmp_path, campaign, *options):
    """Runs the command in an empty directory. Returns its exit status."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["genfig.py", "--state-root", str(campaign[0]), "--dataset-root", str(campaign[1]),
                                      "--outdir", "figures", *options])
    try:
        genfig.main()
    except SystemExit as end:
        return end.code
    return 0


# The scheduler writes `duration`. The script looked for `duration_s` and ended at the one entry of
# runtime_estimates.json, so the published Fig. 6 showed one job of an hour for any number of GPUs.
def test_throughput_uses_the_recorded_durations(campaign):
    durations = genfig.load_job_durations(campaign[0])
    assert sorted(durations) == [600, 600, 3600, 3600]
    assert [genfig.simulate_makespan(durations, n) for n in (1, 2, 4)] == [8400, 4200, 3600]


# One minute was assumed for each start, and the starts that did happen counted as saved.
def test_savings_use_the_recorded_server_starts(campaign):
    state = campaign[0]
    assert genfig.server_start_seconds(state, genfig.load_attempts(state)) == [90, 110]


# Without an allocation on record, the server starts of every campaign in the folder were counted.
@pytest.mark.parametrize("queue, seconds", [({"created_at": "2026-07-16T06:30:00Z"}, [80, 90, 110]), ({}, [90, 110])])
def test_savings_count_the_starts_of_this_campaign_only(campaign, tmp_path, queue, seconds):
    state = campaign[0]
    jobs = [dict(job, allocation_id=None) for job in genfig.load_attempts(state)[:3]]
    pool = state / "metrics/servers/node-A/carla_pool.jsonl"
    start = json.loads(pool.read_text().splitlines()[1])
    with pool.open("a") as target:
        for taken, ready in (("2026-07-15T07:00:00+00:00", 500), ("2026-07-16T06:40:00+00:00", 80), ("2026-07-17T07:00:00+00:00", 600)):
            target.write(json.dumps(dict(start, ts=taken, ready_seconds=ready, slurm_job_id=None)) + "\n")
    pool.write_text("".join(pool.read_text().splitlines(True)[1:]))
    for folder in (state, state / "previous_queues/20260720T080000Z"):      # as `reset` leaves the earlier queue
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "completed_jobs.json").write_text(json.dumps({"jobs": jobs}))
        (folder / "job_queue.json").write_text(json.dumps(dict(queue, jobs=[])))
        assert sorted(genfig.server_start_seconds(folder, genfig.load_attempts(folder))) == seconds


# Only a folder called rgb/ was counted. The consolidated agent calls it rgb_<sensor>, and packs it.
def test_frames_are_counted_loose_and_packed(campaign):
    found = genfig.collect_route_dirs(campaign[1], ["interfuser", "tcp"])
    assert [(agent, weather, genfig.count_frames(directory)) for agent, weather, _, _, directory, _ in found] == [
        ("interfuser", "2", 3), ("tcp", "10", 4)]


# tools/unpack_shards.py keeps the archives, and every frame counted twice from then on.
def test_unpacked_frames_are_counted_once(campaign):
    route = campaign[1] / "tcp/weather_10/map_01/routes_town01_tiny"
    unpack = Path(genfig.__file__).parent / "tools/unpack_shards.py"
    subprocess.run([sys.executable, str(unpack), str(route)], check=True, capture_output=True)
    assert len(list((route / "rgb_rgb").glob("*.png"))) == 4 == genfig.count_frames(route)
    (route / "rgb_rgb/99.png").write_bytes(png("yellow"))
    assert genfig.count_frames(route) == 5


# The routes were looked for beside the maps instead of inside them: "No images found".
@pytest.mark.parametrize("agent, colours", [(None, ["red", "lime", "blue"]), ("tcp", ["yellow"])])
def test_mosaic_shows_each_camera(campaign, tmp_path, agent, colours):
    genfig.fig09_sensor_mosaic(campaign[1], tmp_path, agent_choice=agent)
    with Image.open(tmp_path / "fig09_sensor_mosaic.png") as mosaic:
        seen = [mosaic.getpixel((4 * n + 2, 1)) for n in range(mosaic.width // 4)]
    assert seen == [Image.new("RGB", (1, 1), colour).getpixel((0, 0)) for colour in colours]


# One picture that was cut short ended the whole script.
def test_mosaic_skips_pictures_that_cannot_be_read(campaign, tmp_path):
    route = campaign[1] / "interfuser/weather_2/map_01/routes_town01_tiny"
    (route / "rgb/0000.png").write_bytes(png("black")[:40])
    (route / "rgb_left/0000.png").write_bytes(b"")
    shards = campaign[1] / "tcp/weather_10/map_01/routes_town01_tiny/shards"
    (shards / "shard_00000.tar").write_bytes((shards / "shard_00000.tar").read_bytes()[:3000])
    assert [image.getpixel((0, 0)) for image in genfig.first_images(route)] == [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
    assert len(genfig.first_images(shards.parent)) == 1


# The scores were looked for as `score`: "No scores found".
def test_topology_scores_from_the_queue_and_from_a_harvest(campaign, tmp_path):
    scores = genfig.load_scores(None, campaign[0])
    assert sorted(zip(scores["weather"], scores["score"])) == [("0", 10.0), ("2", 30.0)]
    harvest = tmp_path / "per_route_results.csv"
    with harvest.open("w", newline="") as target:
        rows = csv.writer(target)
        rows.writerow(["agent", "route_file", "town", "weather", "route_id", "score_composed"])
        rows.writerow(["tcp", "routes_town01_tiny.xml", "01", 14, "RouteScenario_0", 55.5])
    scores = genfig.load_scores(harvest, campaign[0])
    assert list(scores[["weather", "route", "score"]].iloc[0]) == [14, "routes_town01_tiny.xml", 55.5]


# Simulator crashes were drawn as driving with score 0, and a repeated job as the mean of its attempts.
def test_topology_map_leaves_out_what_was_not_driven(campaign, tmp_path):
    harvest = tmp_path / "per_route_results.csv"
    harvest.write_text("agent,route_file,town,weather,status,score_composed\n"
                       "tcp,routes_town01_tiny.xml,01,0,Completed,80\n"
                       "tcp,routes_town01_tiny.xml,01,0,Failed - Simulation crashed,0\n"
                       "tcp,routes_town01_tiny.xml,01,14,Failed - Simulation crashed,0\n"
                       "tcp,routes_town01_tiny.xml,01,14,Failed - Agent timed out,20\n"
                       "tcp,routes_town02_tiny.xml,02,14,Failed - Simulation crashed,0\n")
    scores = genfig.load_scores(harvest, campaign[0])
    assert list(zip(scores["map"], scores["weather"], scores["score"])) == [(1, 0, 80), (1, 14, 20)]

    job = {"agent": "tcp", "route": "routes_town01_tiny.xml", "town": "01", "route_statuses": ["Completed"], "status": "failed"}
    crashed = dict(job, route_statuses=["Failed - Simulation crashed"], score_composed=0.0)
    (campaign[0] / "completed_jobs.json").write_text(json.dumps({"jobs": [
        dict(job, id=1, weather=1, score_composed=20.0), dict(job, id=1, weather=1, score_composed=60.0, status="completed"),
        dict(job, id=2, weather=2, score_composed=30.0), dict(job, id=2, weather=2, score_composed=50.0), dict(crashed, id=2, weather=2),
        dict(crashed, id=3, weather=3)]}))
    scores = genfig.load_scores(None, campaign[0])
    assert list(zip(scores["weather"], scores["score"])) == [("1", 60.0), ("2", 50.0)]


# The map was drawn from the job scores instead, and the exit status was 0.
def test_mistyped_scores_file_is_reported(campaign, tmp_path, monkeypatch, capsys):
    assert draw(monkeypatch, tmp_path, campaign, "--only", "topology", "--scores", "per_route_result.csv") == 1
    assert "there is no per_route_result.csv" in capsys.readouterr().out
    assert list((tmp_path / "figures").iterdir()) == []


def test_every_figure_is_drawn_once(campaign, tmp_path, monkeypatch, capsys):
    assert draw(monkeypatch, tmp_path, campaign) == 0
    drawn = {path.name for path in (tmp_path / "figures").glob("*.png")}
    assert {"fig06_throughput_scaling.png", "fig07_persistence_savings.png", "fig08_scenario_coverage_heatmap.png",
            "fig09_sensor_mosaic.png", "topology_3d_route_weather_score.png"} <= drawn
    assert ".previous_attempts" not in (tmp_path / "figures/fig05_dataset_tree.txt").read_text()
    capsys.readouterr()
    assert draw(monkeypatch, tmp_path, campaign) == 0
    assert capsys.readouterr().out.count("already done") == 11


# Figures without data were drawn all the same, one of them from made-up durations, and counted as done.
def test_figures_without_data_are_not_drawn(campaign, tmp_path, monkeypatch, capsys):
    state, dataset = tmp_path / "no state", tmp_path / "no data"
    state.mkdir()
    dataset.mkdir()
    assert draw(monkeypatch, tmp_path, (state, dataset), "--only", "6", "7", "8", "9", "topology") == 1
    assert list((tmp_path / "figures").iterdir()) == []
    log = capsys.readouterr().out
    assert log.count("Not drawn") == 5 and "there is no" in log and "no camera images under" in log
    assert draw(monkeypatch, tmp_path, campaign, "--only", "6", "9") == 0


# The score was looked for in metadata.json, where the agent does not write it.
def test_topology_map_reads_the_scores_of_the_results(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset"
    for path, scores in (("tcp/weather_0/map_01/routes_town01_tiny", (10, 30, 0)), ("tcp/weather_14/map_01/routes_town01_tiny", (50,)),
                         ("tcp/weather_2/map_01/routes_town01_tiny", ()), ("tcp/weather_5/map_01/routes_town01_tiny", (0,)), ("lav/weather_0/map_10/routes_town10_short", (70,)),
                         (".previous_attempts/a1/tcp/weather_3/map_01/routes_town01_tiny", (90,))):
        (dataset / path).mkdir(parents=True)
        (dataset / path / "metadata.json").write_text('{"agent": "tcp", "mean_brake_score": 1}')
        (dataset / path / "results.json").write_text(json.dumps({"_checkpoint": {"records": [
            {"status": "Completed" if score else "Failed - Simulation crashed", "scores": {"score_composed": score}}
            for score in scores]}}))
    monkeypatch.setattr(sys, "argv", ["topo_map.py", "--dataset-root", str(dataset), "--outdir", str(tmp_path / "out")])
    topo_map.main()
    with (tmp_path / "out/topology_scores.csv").open(newline="") as source:
        found = sorted((row["agent"], row["weather_id"], row["town"], float(row["score"])) for row in csv.DictReader(source))
    assert found == [("lav", "0", "town10", 70.0), ("tcp", "0", "town01", 20.0), ("tcp", "14", "town01", 50.0)]
    assert sorted(path.name for path in (tmp_path / "out").glob("*.png")) == ["topology_lav_town10.png", "topology_tcp_town01.png"]
