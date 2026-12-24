"""The per-GPU progress watchdog (the real carla_watchdog.sh) against a job
directory this test fills, with `pkill` replaced by a recorder on PATH."""

import json
import os
import signal
import subprocess
import time
from pathlib import Path

import pytest
from audit_support import ROOT, expect

NODE = "node-A"


class Watched:
    def __init__(self, root):
        self.root, self.state = root, root / "state"
        self.directory = root / "dataset" / "tcp" / "weather_0" / "map_07" / "routes_town07_tiny"
        self.kills = root / "kills"
        self.flag = self.state / "restart" / f"{NODE}_gpu0.restart"
        self.process, self.files = None, 0
        self.state.mkdir()
        fake = root / "bin" / "pkill"
        fake.parent.mkdir()
        fake.write_text(f'#!/bin/bash\nprintf "%s\\n" "$*" >> {self.kills}\n')
        fake.chmod(0o755)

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
            os.environ, PROJECT_ROOT=str(self.root), STATE_DIR=str(self.state),
            DATASET_DIR=str(self.root / "dataset"), LOG_DIR=str(self.root / "logs"),
            SLURMD_NODENAME=NODE, GPU_ID="0", PATH=f"{self.root / 'bin'}{os.pathsep}{os.environ['PATH']}",
            WATCHDOG_INTERVAL="0.2", WATCHDOG_STALL="1", WATCHDOG_COOLDOWN="0",
        )
        self.process = subprocess.Popen(
            ["bash", str(ROOT / "carla_watchdog.sh")], env=env, cwd=self.root,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
        )

    def stop(self):
        if self.process is not None:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)   # this fixture's own session only
            except ProcessLookupError:
                pass
            self.process.wait()


@pytest.fixture
def watched(tmp_path):
    instance = Watched(tmp_path)
    yield instance
    instance.stop()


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
    watched.stop()
    expect(watched.kills.exists(), False, "kill issued against a run that was writing frames")
    expect(watched.flag.exists(), False, "server restart requested")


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
    watched.stop()
    expect(watched.kills.exists(), False, "kill issued while routes were being finished")
    expect(watched.flag.exists(), False, "server restart requested")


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
    expect(watched.kills.exists(), False, "kill issued while the drive went on")
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline and not watched.flag.exists():
        time.sleep(0.05)
    expect(watched.flag.exists(), True, "server restart requested once the drive stood still")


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
    expect(watched.kills.exists(), False, "kill issued while the drive went on")
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline and not watched.flag.exists():
        time.sleep(0.05)
    expect(watched.flag.exists(), True, "server restart requested once the drive stood still")


def test_a_stalled_job_is_still_recycled(watched):
    watched.attempt("first")
    watched.write_frames(5)
    watched.start()
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline and not watched.flag.exists():
        time.sleep(0.05)
    expect(watched.flag.exists(), True, "server restart requested for a job that stopped writing")
    assert watched.flag.read_text().startswith("watchdog: no new data for")
    targets = watched.kills.read_text().splitlines()
    expect(len(targets), 2, "kills issued (evaluator, then server)")
    assert "leaderboard_evaluator" in targets[0] and "2000" in targets[0]
    assert "carla-rpc-port=2000" in targets[1]


def test_progress_resets_the_clock(watched):
    watched.attempt("first")
    watched.write_frames(1)
    watched.start()
    for _ in range(14):                  # 3.5 s, well past WATCHDOG_STALL=1
        watched.write_frames(1)
        time.sleep(0.25)
    watched.stop()
    expect(watched.kills.exists(), False, "kill issued while frames kept arriving")


# A job whose worker died can still be marked as running on this GPU. It was the
# first one in the queue, so its directory was watched, which does not change any
# more, and the job that really ran was killed.
def test_the_job_that_started_last_is_the_one_watched(watched):
    watched.attempt("current", {"id": 2, "weather": 14, "attempt_id": "left over", "start_time": "2026-12-22T09:00:00Z"})
    watched.start()
    for _ in range(12):
        watched.write_frames(1)
        time.sleep(0.25)
    expect(watched.kills.exists(), False, "kill issued against a run that was writing frames")
