"""The per-GPU progress watchdog (the real carla_watchdog.sh) against a job
directory this test fills and stand-in processes for the evaluations."""

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from audit_support import ROOT, expect, goes_on, spawn, wait_until

NODE = "node-A"
SLEEPER = "import time; time.sleep(120)"


class Watched:
    def __init__(self, root):
        self.root, self.state = root, root / "state"
        self.directory = root / "dataset" / "tcp" / "weather_0" / "map_07" / "routes_town07_tiny"
        self.flag = self.state / "restart" / f"{NODE}_gpu0.restart"
        self.process, self.files, self.others = None, 0, []
        self.state.mkdir()
        with socket.socket() as probe:              # one that nothing else on this machine uses
            probe.bind(("127.0.0.1", 0))
            self.port = probe.getsockname()[1]
        self.evaluation = self.evaluates(self.directory)

    def evaluates(self, directory, before="exec"):
        """An evaluation that writes to this directory, started like the scheduler does it. While
        its container starts, there are only the shells around it (`before`="sleep 120;")."""
        command = (f'{before} "{sys.executable}" -c "{SLEEPER}" leaderboard_evaluator.py '
                   f'--checkpoint "{directory}/results.json" --port "{self.port}"')
        return self.runs("bash", "-c", '"$@"; exit $?', "evaluate", "bash", "-c", command)

    def runs(self, *command):
        self.others.append(spawn(list(command)))
        return self.others[-1]

    def attempt(self, attempt_id, *others):
        """The scheduler reserved the job for a (new) attempt on this GPU."""
        job = {"id": 3, "status": "running", "node": NODE, "gpu": 0, "agent": "tcp", "weather": 0,
               "town": "07", "route": "routes_town07_tiny.xml", "attempt_id": attempt_id,
               "start_time": "2026-12-22T10:00:00.5Z"}
        scratch = self.state / "job_queue.json.new"
        scratch.write_text(json.dumps({"jobs": [dict(job, **other) for other in others] + [job]}))
        os.replace(scratch, self.state / "job_queue.json")

    def write_frames(self, count):
        self.directory.mkdir(parents=True, exist_ok=True)
        for _ in range(count):
            self.files += 1
            (self.directory / f"{self.files:06d}.png").touch()

    def archive_output(self):
        """What a retry does: the previous attempt's output is moved out of the way."""
        os.rename(self.directory, self.root / f"previous_{self.files}")

    def start(self):
        env = dict(
            os.environ, PROJECT_ROOT=str(ROOT), STATE_DIR=str(self.state),
            DATASET_DIR=str(self.root / "dataset"), LOG_DIR=str(self.root / "logs"),
            SLURMD_NODENAME=NODE, GPU_ID="0", BASE_RPC_PORT=str(self.port),
            WATCHDOG_INTERVAL="0.2", WATCHDOG_STALL="1", WATCHDOG_COOLDOWN="0",
        )
        self.process = subprocess.Popen(
            ["bash", str(ROOT / "carla_watchdog.sh")], env=env, cwd=self.root,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
        )

    def stop(self):
        if self.process is not None:
            self.end(self.process)

    def end(self, process):
        try:
            os.killpg(process.pid, signal.SIGKILL)   # this fixture's own sessions only
        except ProcessLookupError:
            pass
        process.wait()

    def has_been_left_alone(self, while_):
        expect(goes_on(self.evaluation), True, f"the evaluation left alone {while_}")
        expect(self.flag.exists(), False, "server restart requested")

    def is_ended(self):
        """The worker looks for the request for a new server as soon as the evaluation has
        ended. If it came later, the next job would begin on the old one."""
        def look():
            self.evaluation.wait()
            requested.append(self.flag.exists())

        requested = []
        looker = threading.Thread(target=look, daemon=True)
        looker.start()
        looker.join(timeout=25)
        expect(requested, [True], "a new server requested by the time the evaluation had ended")


@pytest.fixture
def watched(tmp_path):
    instance = Watched(tmp_path)
    yield instance
    instance.stop()
    for process in instance.others:
        instance.end(process)


# A retried job reuses its directory, emptied. The watchdog compared the new
# attempt's small, growing file count with the old attempt's large one, saw "no
# new data", and killed a healthy run.
def test_healthy_rerun_of_the_same_job_is_left_alone(watched):
    watched.attempt("first")
    watched.write_frames(40)
    watched.start()
    time.sleep(0.8)                      # the watchdog has seen the first attempt's 40 files
    watched.archive_output()
    watched.attempt("second")
    for _ in range(16):                  # 4 s of steady progress, far below 40 files
        watched.write_frames(1)
        time.sleep(0.25)
    watched.has_been_left_alone("that was writing frames")


# Frames reach the job directory as tar shards, through a new stager for every
# route. While each route numbered its shards from 0, a route no longer than an
# earlier one only replaced files: the count stood still, and jobs that finished
# one route after another were killed (most multi-route jobs of July 2026).
def test_routes_shorter_than_the_first_count_as_progress(watched):
    from team_code.sensor_stager import SensorStager

    watched.attempt("first")
    watched.directory.mkdir(parents=True)
    watched.start()
    for ticks in (10, *[5] * 9):         # one long route, then 4.5 s of shorter ones
        stager = SensorStager(str(watched.directory), stage_root=str(watched.root / "stage"), shard_size=1)
        for tick in range(ticks):
            (Path(stager.dir_for("rgb_front")) / f"{tick:06d}.png").touch()
            stager.after_tick()
            time.sleep(0.1)
        stager.finalize()
    watched.has_been_left_alone("while routes were being finished")


# With a full dataset disk no shard is written, but the drive goes on and its frames
# wait on the node. A drive that really stops is still noticed.
def test_frames_waiting_on_the_node_count_as_progress(watched):
    from team_code.sensor_stager import SensorStager

    watched.attempt("first")
    watched.directory.mkdir(parents=True)
    stager = SensorStager(str(watched.directory), stage_root=os.environ["HPC_CARLA_STAGE_ROOT"], shard_size=2)
    (watched.directory / "shards").rmdir()
    (watched.directory / "shards").touch()       # every shard fails
    watched.start()
    for tick in range(35):                       # 3.5 s, well past WATCHDOG_STALL=1
        (Path(stager.dir_for("rgb_front")) / f"{tick:06d}.png").touch()
        stager.after_tick()
        time.sleep(0.1)
    watched.has_been_left_alone("while the drive went on")
    watched.is_ended()


# It has to look where the stager writes, also when nobody has set the place.
def test_default_place_of_the_frames_is_the_stagers(monkeypatch):
    from team_code.sensor_stager import node_stage_root

    monkeypatch.delenv("HPC_CARLA_STAGE_ROOT")
    line = next(line for line in (ROOT / "carla_watchdog.sh").read_text().splitlines() if line.startswith("STAGE_ROOT="))
    said = subprocess.run(["bash", "-c", line + '\necho "$STAGE_ROOT"'], capture_output=True, text=True).stdout
    expect(said.strip(), node_stage_root(), "where the watchdog looks for frames")


# With the stage full as well, or a dataset directory that has become read-only and no
# shards, the agent saves nothing any more. What it still does is to note each failure.
def test_failed_writes_count_as_progress(watched, agent_type):
    agent = object.__new__(agent_type)
    agent.save_path = str(watched.directory)
    watched.attempt("first")
    watched.start()
    for _ in range(35):                          # 3.5 s, well past WATCHDOG_STALL=1
        agent._note_storage_error("saving sensor data", OSError("No space left on device"))
        time.sleep(0.1)
    watched.has_been_left_alone("while the drive went on")
    watched.is_ended()


# Every evaluation and every server with this GPU's port used to be killed. Another campaign can
# have the port by then, if this one's server has crashed. The server is the worker's to replace.
@pytest.mark.parametrize("before", ["exec", "sleep 120;"], ids=["driving", "container still starting"])
def test_a_stalled_job_is_still_recycled(watched, before):
    watched.end(watched.evaluation)
    watched.evaluation = watched.evaluates(watched.directory, before)
    elsewhere = [watched.evaluates(watched.root / "another dataset" / "tcp"),
                 watched.evaluates(f"{watched.directory}_rep01"),
                 watched.runs(sys.executable, "-c", SLEEPER, f"-carla-rpc-port={watched.port}")]
    watched.attempt("first")
    watched.write_frames(5)
    watched.start()
    watched.is_ended()
    assert watched.flag.read_text().startswith("watchdog: no new data for")
    expect([goes_on(process) for process in elsewhere], [True] * 3, "what is not this job's left alone")
    log = watched.root / "logs" / f"watchdog_{NODE}_gpu0.log"
    wait_until(lambda: "ended the evaluation, pid(s) [" in log.read_text())


# It has to name the directory as the scheduler does, or it neither sees the job's files nor
# finds its evaluation.
@pytest.mark.parametrize("row", [
    {}, {"repeat": 3}, {"weather": 14, "town": 10}, {"town": None}, {"town": "10HD", "route": "a/routes.town.xml"}])
def test_the_watched_directory_is_the_one_that_the_scheduler_uses(watched, manager, monkeypatch, row):
    monkeypatch.setenv("DATASET_DIR", str(watched.root / "dataset"))
    watched.attempt("first")
    (job,) = json.loads((watched.state / "job_queue.json").read_text())["jobs"]
    job.update(row)
    (watched.state / "job_queue.json").write_text(json.dumps({"jobs": [job]}))
    script = (ROOT / "carla_watchdog.sh").read_text()
    function = script[script.index("_current_job() {"):script.index("STAGE_ROOT=")]
    said = subprocess.run(
        ["bash", "-c", function + "\n_current_job"], capture_output=True, text=True,
        env=dict(os.environ, QUEUE_FILE=str(watched.state / "job_queue.json"), NODE_NAME=NODE, GPU_ID="0")).stdout
    expect(said, f"{manager._output_dir(job)}\tfirst\n", "directory and attempt")


def test_progress_resets_the_clock(watched):
    watched.attempt("first")
    watched.write_frames(1)
    watched.start()
    for _ in range(14):                  # 3.5 s, well past WATCHDOG_STALL=1
        watched.write_frames(1)
        time.sleep(0.25)
    watched.has_been_left_alone("while frames kept arriving")


# A job whose worker died can still be marked as running on this GPU. It was the
# first one in the queue, so its directory was watched, which does not change any
# more, and the job that really ran was killed.
def test_the_job_that_started_last_is_the_one_watched(watched):
    watched.attempt("current", {"id": 2, "weather": 14, "attempt_id": "left over", "start_time": "2026-12-22T09:00:00Z"})
    watched.start()
    for _ in range(12):
        watched.write_frames(1)
        time.sleep(0.25)
    watched.has_been_left_alone("that was writing frames")
