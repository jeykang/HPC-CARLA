"""The shell scripts around the pipeline, run as they are: weight downloads, the SLURM stand-ins,
and the two tools for looking at a dataset."""

import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch
from xml.etree import ElementTree

import pytest
from audit_support import ROOT, expect, spawn, wait_until

TEAM_CODE = ROOT / "leaderboard/team_code"


def run(*argv, **options):
    return subprocess.run([str(a) for a in argv], capture_output=True, text=True, timeout=60, **options)


def executable(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)


# ------------------------------------------------------------- weight downloads


@pytest.fixture
def server():
    """A web server; `replies` maps a path to (status, announced length, body)."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            status, length, body = self.server.replies[self.path]
            self.send_response(status)
            self.send_header("Content-Length", str(length))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    web = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    web.replies, web.url = {}, f"http://127.0.0.1:{web.server_port}"
    threading.Thread(target=web.serve_forever, daemon=True).start()
    yield web
    web.shutdown()
    web.server_close()


def direct(environment):
    """Without the proxies of this machine: the server above is on it."""
    return {k: v for k, v in environment.items() if not k.lower().endswith("_proxy")}


@pytest.fixture
def scripts(tmp_path):
    """The download script of an agent, in a copy of its directory."""

    def copy(agent):
        target = tmp_path / "team_code" / agent
        target.mkdir(parents=True)
        shutil.copy(TEAM_CODE / "fetch_checkpoint.py", target.parent)
        shutil.copy(TEAM_CODE / agent / "fetch_weights.sh", target)
        return target

    return copy


PICKLE = b"\x80\x02" + b"weights" * 1000


# Nothing was compared with the announced length. Of the older checkpoint format only the
# first byte is looked at, so half a file was installed, and taken for the whole from then on.
def test_download_that_breaks_off_is_not_installed(server, scripts):
    target = scripts("tcp")
    env = dict(direct(os.environ), TCP_WEIGHTS_SOURCE=server.url + "/tcp")
    server.replies["/tcp"] = 200, len(PICKLE), PICKLE[:3000]
    assert run("bash", target / "fetch_weights.sh", env=env).returncode != 0
    expect(sorted(p.name for p in target.iterdir()), ["fetch_weights.sh"], "files after half a download")
    server.replies["/tcp"] = 200, len(PICKLE), PICKLE
    result = run("bash", target / "fetch_weights.sh", env=env)
    expect((result.returncode, (target / "tcp_model.ckpt").read_bytes() == PICKLE), (0, True), "whole file")


# Roach's script wrote to the final name, whatever it received. After a time-out, or an
# error page, the next `setup` said "Already present" and every route failed.
@pytest.mark.parametrize("reply", [(200, len(PICKLE), PICKLE[:3000]), (403, 15, b"<html>no</html>")])
def test_roach_weights_are_complete_or_absent(server, scripts, tmp_path, reply):
    target = scripts("roach")
    listing = {"data": {"project": {"run": {"files": {"edges": [
        {"node": {"name": f"ckpt/ckpt_{n}.pth", "sizeBytes": len(PICKLE), "directUrl": f"{server.url}/{n}?a=1&b=2"}}
        for n in (3, 24)]}}}}}
    (tmp_path / "listing.json").write_text(json.dumps(listing))
    curl = shutil.which("curl") or "/bin/false"
    executable(tmp_path / "bin/curl", "#!/bin/bash\n"
               f'[[ "$*" == *api.wandb.ai/graphql* ]] && exec cat {tmp_path}/listing.json\nexec {curl} "$@"\n')
    env = dict(direct(os.environ), PATH=f"{tmp_path}/bin:{os.environ['PATH']}")
    server.replies["/24?a=1&b=2"] = reply
    run("bash", target / "fetch_weights.sh", env=env)
    expect(sorted(p.name for p in target.iterdir()), ["fetch_weights.sh"], "files after a failed download")
    server.replies["/24?a=1&b=2"] = 200, len(PICKLE), PICKLE
    result = run("bash", target / "fetch_weights.sh", env=env)
    expect(result.returncode, 0, "second download")
    expect((target / "cilrs_ckpt_lk_12uzu2lu.pth").read_bytes() == PICKLE, True, "whole file installed")


# unzip leaves behind what it could write, for example on a full disk, and the script
# stops at a file that exists.
@pytest.mark.skipif(not shutil.which("unzip"), reason="needs unzip")
@pytest.mark.parametrize("agent, names", [
    ("cilrs", ["best_model.pth"]), ("neat", ["best_encoder.pth", "best_decoder.pth", "args.txt"])])
def test_unpacked_weights_are_complete_or_absent(scripts, tmp_path, agent, names):
    target = scripts(agent)
    good, bad = tmp_path / "good.zip", tmp_path / "bad.zip"
    with zipfile.ZipFile(good, "w") as archive:
        for name in names:
            archive.writestr(f"{agent}/{name}", f"content of {name} " * 50)
    data = bytearray(good.read_bytes())
    at = data.index(f"content of {names[-1]}".encode())
    data[at:at + 7] = b"corrupt"                           # the last file fails its checksum
    bad.write_bytes(data)
    executable(tmp_path / "bin/curl", '#!/bin/bash\nwhile [ "$1" != -o ]; do shift; done\ncp "$ARCHIVE" "$2"\n')
    env = dict(os.environ, PATH=f"{tmp_path}/bin:{os.environ['PATH']}")
    assert run("bash", target / "fetch_weights.sh", env=dict(env, ARCHIVE=str(bad))).returncode != 0
    expect(sorted(p.name for p in target.iterdir()), ["fetch_weights.sh"], "files after a failed unpacking")
    result = run("bash", target / "fetch_weights.sh", env=dict(env, ARCHIVE=str(good)))
    expect((result.returncode, sorted(p.name for p in target.iterdir())),
           (0, sorted(["fetch_weights.sh", *names])), "files after a good download")


# ------------------------------------------------------------ the SLURM stand-ins


@pytest.fixture
def stand_ins(tmp_path, monkeypatch):
    if not shutil.which("jq"):
        pytest.skip("needs jq")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PATH", f"{ROOT}/slurm-shim:{os.environ['PATH']}")
    yield tmp_path
    for record in (tmp_path / "home/.slurm-shim/state/jobs").glob("*.pids"):
        for line in record.read_text().splitlines():
            try:
                os.killpg(int(line.split()[0]), signal.SIGKILL)
            except ProcessLookupError:
                pass


# scancel ended without a word when the job's process was gone, so `stop` could never
# forget such a job, and it signalled the process group that sbatch had been called from.
def test_launcher_submits_and_cancels_with_the_stand_ins(stand_ins, manager, capfd):
    from continuous_cli import ContinuousCLI, SLURMConfig

    cli, told = ContinuousCLI(None), stand_ins / "told"
    cli.coordinator_script = stand_ins / "coordinator.sh"
    cli.coordinator_script.write_text(
        f'echo "$SLURM_JOB_ID $GPUS_PER_NODE ${{SLURM_ARRAY_TASK_ID-no array}}" > {told}\nsleep 60\n')
    config = SLURMConfig()
    config.gpus_per_node = 2
    with patch.object(cli, "check_prerequisites", return_value=True):
        assert cli.start(use_slurm=True, slurm_config=config)
    wait_until(lambda: told.exists() and told.read_text())
    job, = cli._recorded_slurm_jobs()
    expect(told.read_text().split(None, 2), [job, "2", "no array\n"], "what the job was given")
    assert job in run("squeue", "-h", "-j", job).stdout
    assert cli.stop()
    wait_until(lambda: run("squeue", "-h", "-j", job).stdout == "")
    expect(cli._recorded_slurm_jobs(), [], "jobs still on record")

    # A job that ended by itself.
    cli.coordinator_script.write_text("exit 0\n")
    with patch.object(cli, "check_prerequisites", return_value=True):
        assert cli.start(use_slurm=True, slurm_config=config)
    job, = cli._recorded_slurm_jobs()
    wait_until(lambda: run("squeue", "-h", "-j", job).stdout == "")
    capfd.readouterr()
    assert cli.stop()
    assert "has already ended" in capfd.readouterr().out
    assert "Invalid job id" in run("scancel", "12345").stderr


# exec "$@" took the first option for the program to run.
def test_srun_stand_in_takes_options(stand_ins, monkeypatch):
    monkeypatch.setenv("SLURM_GPU_LIST", "2,5")
    script = 'echo "$SLURM_PROCID $CUDA_VISIBLE_DEVICES $1"'
    result = run("srun", "--nodes=2", "--ntasks-per-node=1", "bash", "-c", script, "_", "a b")
    expect((result.returncode, result.stdout), (0, "0 2,5 a b\n"), "one task")
    for tasks in (["--ntasks=2", "--ntasks-per-node=1"], ["--ntasks-per-node", "1", "-n", "2"]):     # one on each node
        result = run("srun", "--nodes=2", *tasks, "bash", "-c", script, "_", "a b")
        expect((result.returncode, result.stdout), (0, "0 2,5 a b\n"), f"the task of this node with {tasks}")
    result = run("srun", "-N", "1", "-n3", "--label", "--", "bash", "-c", script + "; exit $SLURM_PROCID", "_", "x")
    expect((result.returncode, sorted(result.stdout.splitlines())), (2, ["0 2 x", "1 5 x", "2 2 x"]), "three tasks")


# A type without a number ended sbatch with "a100: unbound variable", and of several types only
# the last one counted. There is one machine, however many nodes are asked for.
@pytest.mark.parametrize("asked, gpus", [
    ("--gpus-per-node=4", 4), ("--gpus-per-node=a100", 1), ("--gpus-per-node=a100:2,3090:1", 3), ("--gpus-per-node=3090:08", 8),
    ("--gres=gpu:a100", 1), ("--gres=nvme:1,gpu:a100:2,gpu:1", 3)])
def test_sbatch_stand_in_counts_the_gpus(stand_ins, asked, gpus):
    script, told = stand_ins / "job.sh", stand_ins / "told"
    script.write_text(f"#!/bin/bash\n#SBATCH {asked}\n#SBATCH --nodes=2\n"
                      f'echo "$SLURM_GPUS_ON_NODE $SLURM_GPU_LIST $SLURM_JOB_NUM_NODES $SLURM_NNODES" > {told}\n')
    result = run("sbatch", script, cwd=stand_ins)
    expect((result.returncode, result.stderr), (0, ""), "exit status and errors of sbatch")
    wait_until(lambda: told.exists() and told.read_text())
    expect(told.read_text().split(), [str(gpus), ",".join(map(str, range(gpus))), "1", "1"], "GPUs, their list, nodes")


# sbatch looked at the process of a job that had ended by then, and printed an error for it.
# Without --error, the errors of a job went to a file of their own.
def test_stand_ins_with_a_job_that_ends_at_once(stand_ins, monkeypatch):
    executable(stand_ins / "bin/awk", f'#!/bin/bash\nsleep 0.3\nexec {shutil.which("awk")} "$@"\n')
    monkeypatch.setenv("PATH", f"{stand_ins}/bin:{os.environ['PATH']}")
    (stand_ins / "job.sh").write_text("#!/bin/bash\necho text\necho error >&2\n")
    result = run("sbatch", "job.sh", cwd=stand_ins)
    expect((result.returncode, result.stderr), (0, ""), "exit status and errors of sbatch")
    job = result.stdout.split()[-1]
    expect((stand_ins / f"slurm-{job}.out").read_text(), "text\nerror\n", "output of the job")
    expect((run("squeue", "-h").stdout, run("scancel", job).returncode), ("", 1), "running jobs, status of scancel")


# ----------------------------------------------------------------- starting over


@pytest.fixture
def checkout(tmp_path):
    """The project's code, with results of its own. SLURM's commands and `sleep` note their calls. They
    answer with the files <command>.1, <command>.2, ...: exit status, then the text."""
    for path in ROOT.iterdir():
        if path.name not in ("logs", "dataset", "collection_state", "ref.sh", ".git"):
            (tmp_path / path.name).symlink_to(path)
    shutil.copy(ROOT / "ref.sh", tmp_path)
    (tmp_path / "dataset/tcp").mkdir(parents=True)
    (tmp_path / "dataset/tcp/results.json").touch()
    (tmp_path / "logs").mkdir()
    for name in ("squeue", "scancel", "sbatch", "sleep"):
        executable(tmp_path / "bin" / name, f"""#!/bin/bash
echo "{name} $* with $(ls {tmp_path}/dataset 2>/dev/null | wc -l) agent" >> {tmp_path}/calls
answer=$(ls {tmp_path}/{name}.* 2>/dev/null | head -1)
[ -n "$answer" ] || exit 0
status=$(head -1 "$answer")
tail -n +2 "$answer" >&$(( status ? 2 : 1 ))
rm "$answer"
exit "$status"
""")
    return tmp_path


def start_over(checkout, **exported):
    environment = {k: v for k, v in os.environ.items() if k not in ("PROJECT_ROOT", "STATE_DIR", "DATASET_DIR", "LOG_DIR")}
    environment.update(exported, PATH=f"{checkout}/bin:{os.environ['PATH']}")
    result = run("bash", checkout / "ref.sh", env=environment)
    calls = checkout / "calls"
    return result, calls.read_text().splitlines() if calls.exists() else []


# An error of squeue, for example when SLURM did not answer, counted as "the job has ended".
def test_starting_over_waits_until_slurm_says_that_the_job_has_ended(checkout):
    marker = checkout / "collection_state/slurm_jobs/77.node-A"
    marker.parent.mkdir(parents=True)
    marker.touch()
    (checkout / "squeue.1").write_text("0\nR 0\n")                    # `stop` asks first
    (checkout / "squeue.2").write_text("1\nUnable to contact slurm controller\n")
    (checkout / "squeue.3").write_text("0\n77 main carla CG\n")
    (checkout / "squeue.4").write_text("1\nslurm_load_jobs error: Invalid job id specified\n")
    result, calls = start_over(checkout)
    asked = "squeue -h -j 77 with 1 agent"
    expect(calls[1:7], ["scancel 77 with 1 agent", asked, "sleep 5 with 1 agent", asked, "sleep 5 with 1 agent", asked],
           "calls before anything was deleted")
    assert not (checkout / "dataset").exists() or not list((checkout / "dataset").iterdir()), result.stdout


# `start --local` was typed in the interactive job 77. `stop` ends the run and lets that job go on,
# and ref.sh waited until it had ended: in that very session for ever.
def test_starting_over_does_not_wait_for_the_job_it_is_typed_in(checkout):
    state = checkout / "collection_state"
    (state / "slurm_jobs").mkdir(parents=True)
    (state / "slurm_jobs/77.node-A").touch()
    (state / "coordinator.pid").write_text(str(2 ** 22 + 1))         # it has ended already
    (state / "coordinator.meta.json").write_text(json.dumps(
        {"pid": 2 ** 22 + 1, "host": os.uname().nodename, "node": "node-A", "slurm_job": "77"}))
    (checkout / "carla_official.sif").touch()
    for number in "123":
        (checkout / f"squeue.{number}").write_text("0\nR 0\n")
    result, calls = start_over(checkout)
    assert "SLURM job 77, in which it was started, goes on" in result.stdout, result.stdout + result.stderr
    expect([call.split(" with ")[0].split()[0] for call in calls], ["squeue", "sbatch"], "calls")
    expect(calls[-1].endswith("with 0 agent"), True, "results deleted before the new run")


# A plain `stop` would let it finish, and `reset` then refuses.
def test_starting_over_ends_the_evaluations_of_this_checkout(checkout, monkeypatch):
    monkeypatch.setenv("HPC_CARLA_CAMPAIGN", str((checkout / "collection_state").resolve()))
    evaluation = spawn([sys.executable, "-c", "import time; time.sleep(60)", "leaderboard_evaluator.py", "--port", "1"])
    monkeypatch.delenv("HPC_CARLA_CAMPAIGN")
    try:
        start_over(checkout)
        expect(evaluation.wait(timeout=10), -signal.SIGKILL, "exit status of the evaluation")
    finally:
        evaluation.kill()
        evaluation.wait()


# `stop` lets running evaluations finish. Their folders were deleted, and then `reset` refused.
# With another campaign selected in the shell, that one was stopped and reset, and the folders
# of this checkout were deleted under its own run.
@pytest.mark.parametrize("another_one_selected", [False, True])
def test_starting_over_deletes_nothing_under_a_running_evaluation(checkout, another_one_selected):
    from manage_continuous import ContinuousManager

    manager = ContinuousManager(checkout / "collection_state")
    manager.reset_queue(["tcp"], [0], limit=1)
    queue = json.loads(manager.queue_file.read_text())
    queue["jobs"][0].update(status="running", node="node-B", gpu=0)
    manager.queue_file.write_text(json.dumps(queue))
    other = checkout / "another campaign"
    selected = {name: str(other / name.lower()) for name in ("PROJECT_ROOT", "STATE_DIR", "LOG_DIR", "DATASET_DIR")}
    with manager._attempt_lock(queue["jobs"][0]["id"]) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result, calls = start_over(checkout, **(selected if another_one_selected else {}))
    expect(other.exists(), False, "another campaign touched")
    assert result.returncode != 0 and "Cannot reset while workers own running jobs" in result.stderr, result.stderr
    expect(calls, [], "calls of SLURM")
    assert (checkout / "dataset/tcp/results.json").exists() and (checkout / "logs").exists(), "results of the running campaign"


# ------------------------------------------------------- looking at a dataset


# It stopped at the first folder it wanted to list as "like the one above", and the folders
# inside the shown one overwrote the list of those beside it.
def test_listing_groups_folders_on_every_level(tmp_path):
    for weather in range(6):
        for town in range(5):
            folder = tmp_path / f"tcp/weather_{weather}/map_{town}/rgb"
            folder.mkdir(parents=True)
            for frame in range(12):
                (folder / f"{frame:02d}.png").touch()
    (tmp_path / "zz").mkdir()
    (tmp_path / "zz/last").touch()
    result = run("bash", ROOT / "list_limited.sh", tmp_path)
    lines = [line.strip() for line in result.stdout.splitlines()]
    expect(result.returncode, 0, "exit status")
    expect([line for line in lines if line.startswith("like: weather")],
           [f"like: weather_{n}/ (same structure)" for n in range(1, 5)], "folders like the first weather")
    expect([line for line in lines if line.startswith("like: map")],
           [f"like: map_{n}/ (same structure)" for n in range(1, 5)], "folders like the first map")
    assert "... (+1 more with same structure)" in lines and "... (+9 more files)" in lines
    expect(lines[-2:], ["zz/", "last"], "the rest of the tree")


def picture(path, size=(8, 6)):
    path.parent.mkdir(parents=True, exist_ok=True)
    pytest.importorskip("PIL.Image").new("RGB", size, "red").save(path)


def frames(video):
    return run("ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0",
               video).stdout.strip()


needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs ffmpeg")


# The search for the images was one long word to find, which refused it. The script said
# "Done" and had made nothing.
@needs_ffmpeg
@pytest.mark.parametrize("video", ["mp4", "gif"])
def test_time_lapse_of_every_folder_of_images(tmp_path, video):
    for number in range(3):
        picture(tmp_path / "run a/rgb" / f"{number:04d}.jpg")
        picture(tmp_path / "run a/odd" / f"{number}.PNG", size=(9, 7))
    picture(tmp_path / "mixed/0.jpg")
    picture(tmp_path / "mixed/1.png")
    result = run("bash", ROOT / "make_timelapses.sh", tmp_path, "--format", video, "--fps", "5")
    expect(result.returncode, 0, "exit status")
    expect(sorted(p.name for p in tmp_path.rglob(f"*.{video}")), [f"odd.{video}", f"rgb.{video}"], "videos")
    expect(frames(tmp_path / f"run a/rgb.{video}"), "3", "frames of the video")
    before = (tmp_path / f"run a/rgb.{video}").stat().st_mtime_ns
    again = run("bash", ROOT / "make_timelapses.sh", tmp_path, "--format", video)
    expect((again.stdout.count("up-to-date"), (tmp_path / f"run a/rgb.{video}").stat().st_mtime_ns), (2, before),
           "second run rebuilds nothing")


# A folder of links ended the run before the other folders had their turn. Beside real images, links were left out.
@needs_ffmpeg
def test_time_lapse_of_linked_images(tmp_path):
    for number in range(3):
        picture(tmp_path / f"images/{number}.png")
    for folder, links in (("a", 3), ("b", 2)):
        (tmp_path / "chosen" / folder).mkdir(parents=True)
        for number in range(links):
            (tmp_path / f"chosen/{folder}/{number}.png").symlink_to(tmp_path / f"images/{number}.png")
    picture(tmp_path / "chosen/b/2.png")
    (tmp_path / "link").symlink_to("chosen")
    result = run("bash", ROOT / "make_timelapses.sh", tmp_path / "link")
    expect((result.returncode, result.stderr), (0, ""), "exit status and messages")
    expect([frames(tmp_path / f"chosen/{folder}.mp4") for folder in "ab"], ["3", "3"], "frames of the videos")
    for number in range(3):
        os.utime(tmp_path / f"images/{number}.png", (time.time() + 60,) * 2)
    assert run("bash", ROOT / "make_timelapses.sh", tmp_path / "link").stdout.count("Building") == 2, "changed images"


# ------------------------------------------------------------- scenario files


# `--towns all` pooled the trigger points of all towns and gave every town all of them.
def test_dense_scenarios_stay_in_their_town(tmp_path):
    def scenario(kind, *points):
        return {"scenario_type": kind, "available_event_configurations": [
            {"transform": {"x": str(x), "y": str(y), "z": "1.5", "yaw": "90", "pitch": "0"}} for x, y in points]}

    given = tmp_path / "scenarios.json"
    given.write_text(json.dumps({"available_scenarios": [{
        "Town01": [scenario("Scenario1", (0, 0)), scenario("Scenario3", (0, 0), (500, 0))],
        "Town07": [scenario("Scenario4", (-900, -900))]}]}))

    def dense(towns):
        result = run(sys.executable, ROOT / "tools/generate_scenarios.py", "--scenarios_file", given,
                     "--save_file", tmp_path / "dense.json", "--towns", towns)
        if result.returncode:
            return result.stderr
        return {town: {scenario["scenario_type"]: {
            (event["transform"]["x"], event["transform"]["y"]) for event in scenario["available_event_configurations"]}
            for scenario in scenarios}
            for entry in json.loads((tmp_path / "dense.json").read_text())["available_scenarios"]
            for town, scenarios in entry.items()}

    def around(*points):
        return {(x + dx, y + dy) for x, y in points for d in (-10, -5, 0, 5, 10) for dx, dy in ((d, 0), (0, d))}

    kinds = ["Scenario1", "Scenario10", "Scenario3", "Scenario4", "Scenario7", "Scenario8", "Scenario9"]
    both = {"Town01": dict.fromkeys(kinds, around((0, 0), (500, 0))), "Town07": dict.fromkeys(kinds, around((-900, -900)))}
    expect(dense("all"), both, "trigger points of each town")
    expect(dense("Town07"), {"Town07": both["Town07"]}, "trigger points of the one town asked for")
    assert "has no scenarios for Town02, only for Town01, Town07" in dense("Town02")


# ------------------------------------------------------------- routes from a simulator

CARLA_WITH_TWO_JUNCTIONS = '''
from types import SimpleNamespace as NS

def light(number, group, x, y):
    at = NS(location=NS(x=x, y=y, z=0.0), rotation=NS(yaw=90.0))
    return NS(id=number, get_transform=lambda: at, get_group_traffic_lights=lambda: [NS(id=other) for other in group])

LIGHTS = [light(1, (1, 2), 0.0, 0.0), light(2, (1, 2), 5.0, 0.0), light(3, (3,), 1000.0, 50.0)]

class Client:
    def __init__(self, host, port):
        with open("asked", "a") as asked:
            print(host, port, file=asked)

    def set_timeout(self, seconds):
        pass

    def load_world(self, town):
        return NS(get_actors=lambda: NS(filter=lambda kind: LIGHTS))
'''


# The three tools loaded their maps into the server on port 2100. With the usual settings that is the server of
# a campaign's second GPU, and the evaluation that drives there would have found itself in another town.
def test_route_tools_use_only_the_server_they_are_given(tmp_path):
    pytest.importorskip("numpy")
    navigation = tmp_path / "modules/agents/navigation"
    navigation.mkdir(parents=True)
    (tmp_path / "modules/carla.py").write_text(CARLA_WITH_TWO_JUNCTIONS)
    for name, content in (("global_route_planner", "GlobalRoutePlanner"), ("local_planner", "RoadOption"),
                          ("global_route_planner_dao", "GlobalRoutePlannerDAO")):
        (navigation / f"{name}.py").write_text(f"{content} = None\n")
    asked = tmp_path / "asked"
    environment = dict(os.environ, PYTHONPATH=str(tmp_path / "modules"))

    def tool(name, *arguments):
        return run(sys.executable, ROOT / f"tools/{name}.py", *arguments, cwd=tmp_path, env=environment)

    routes = ROOT / "leaderboard/data/training_routes/routes_town02_short.xml"
    for name, arguments in (("generate_intersection_routes", ()), ("interpolate_route", ("--routes_file", routes)),
                            ("sample_junctions", ("--routes_file", routes))):
        refused = tool(name, *arguments)
        assert refused.returncode == 2 and "required: --port" in refused.stderr, f"{name}: {refused.stderr}"
        assert tool(name, "--help").returncode == 0, name
    assert not asked.exists(), "a tool without a port went to a server"

    # Each of the four routes across a junction was in the file twice.
    result = tool("generate_intersection_routes", "--port", 4321, "--town", "Town02", "--save_file", "routes.xml")
    assert result.returncode == 0, result.stderr
    expect(asked.read_text(), "localhost 4321\n", "the server asked")
    found = [tuple((float(point.get("x")), float(point.get("y"))) for point in route)
             for route in ElementTree.parse(tmp_path / "routes.xml").getroot()]
    expect(sorted(found), sorted(((x + a, y), (x, y + b)) for x, y in ((0.0, 0.0), (1000.0, 50.0))
                                 for a in (-100, 100) for b in (-100, 100)), "routes across the two junctions")
