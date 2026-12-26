"""Dataset writes that fail with an I/O error: the agent keeps driving and leaves
a note, and the scheduler records the job as a storage failure, not an agent crash."""

import errno
import io
import json
import os
import resource
import tarfile
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from audit_support import checkpoint, evaluate, expect, fork_and_join, read_jobs, write_jobs

FULL = OSError(errno.ENOSPC, "No space left on device")


def save_dir(tmp_path):
    """Where the fixture campaign's only job writes (see manage_continuous.run_next_job)."""
    return tmp_path / "dataset" / "tcp" / "weather_0" / "map_07" / "routes_town07_tiny"


def node_local_note(directory):
    from team_code.sensor_stager import storage_error_note

    return Path(storage_error_note(str(directory)))


def completes_with_note(note, *, durable=True, local=False):
    """Evaluator that drives every route and reports failed writes the way the agent does."""
    from leaderboard.utils.checkpoint_tools import save_dict

    def run(checkpoint_path):
        directory = Path(checkpoint_path).parent
        save_dict(checkpoint_path, checkpoint(1, 1))
        if durable:
            (directory / "storage_errors.json").write_text(json.dumps(note))
        if local:
            target = node_local_note(directory)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(note))
        return 0

    return run


# ---------------------------------------------------------------- scheduler


def test_completed_drive_with_failed_writes_is_a_storage_failure(manager, tmp_path):
    assert evaluate(manager, completes_with_note({"errors": 7})) == 1
    (job,) = read_jobs(manager.queue_file)
    expect(
        (job["status"], job.get("failure_kind"), job.get("storage_errors"), job["exit_code"]),
        ("failed", "storage", 7, 1),
        "job whose routes all completed while sensor writes failed",
    )
    expect(job["route_statuses"], ["Completed"], "route records of the drive itself")
    expect(
        (manager.state_dir / "restart" / "node-A_gpu0.restart").exists(),
        False,
        "server restart requested for a storage failure",
    )


# The dataset filesystem is the one failing, so the note beside the data may
# not exist. The node-local copy must be enough, and must not outlive the job.
def test_node_local_note_is_enough(manager, tmp_path):
    assert evaluate(manager, completes_with_note({"errors": 2}, durable=False, local=True)) == 1
    (job,) = read_jobs(manager.queue_file)
    expect((job["status"], job.get("failure_kind")), ("failed", "storage"), "job with a node-local note only")
    directory = save_dir(tmp_path)
    expect(
        json.loads((directory / "storage_errors.json").read_text())["errors"],
        2,
        "note kept beside the data",
    )
    expect(node_local_note(directory).exists(), False, "node-local note after the job ended")


def test_storage_failure_is_not_retried_by_itself(manager, monkeypatch):
    monkeypatch.setenv("LAUNCH_FAIL_SEC", "0")
    from leaderboard.utils.checkpoint_tools import save_dict

    def killed_after_failed_writes(checkpoint_path):
        save_dict(checkpoint_path, checkpoint(1, 2))
        (Path(checkpoint_path).parent / "storage_errors.json").write_text('{"errors": 1}')
        return 255   # the evaluator's own crash exit, e.g. after a failed final flush

    assert evaluate(manager, killed_after_failed_writes) == 255
    (job,) = read_jobs(manager.queue_file)
    expect(
        (job["status"], job.get("failure_kind")),
        ("failed", "storage"),
        "job that crashed out with failed writes on record",
    )


# A plain local `stop` ends the workers and lets running evaluations finish. The
# next start settles their jobs from the files, and took one whose sensor writes
# had failed for completed.
@pytest.mark.parametrize("where", [{"durable": True}, {"durable": False, "local": True}], ids=["beside-data", "on-node"])
def test_job_that_outlived_its_worker_keeps_its_storage_failure(manager, where):
    drive = completes_with_note({"errors": 7}, **where)

    def worker():
        evaluate(manager, lambda path: drive(path) or None, after_save=lambda: os._exit(75))

    fork_and_join(worker, expected_exit=75)
    expect(manager.reclaim_stale(0), (0, 0), "jobs reclaimed as completed and as pending")
    (job,) = read_jobs(manager.queue_file)
    expect(
        (job["status"], job.get("failure_kind"), job.get("storage_errors"), job["route_statuses"]),
        ("failed", "storage", 7, ["Completed"]),
        "job settled by the next start",
    )
    expect([row["failure_kind"] for row in read_jobs(manager.completed_file)], ["storage"], "attempt history")


def killed_after_shards(monkeypatch, outcomes):
    """Evaluator whose agent stages frames through the real stager and is then killed.

    One entry of `outcomes` per shard: an error to fail it with, or None.
    """
    from team_code.sensor_stager import SensorStager

    write_shard = tarfile.open

    def run(checkpoint_path):
        stager = SensorStager(os.path.dirname(checkpoint_path), stage_root=os.environ["HPC_CARLA_STAGE_ROOT"], shard_size=1)
        for number, error in enumerate(outcomes):
            (Path(stager.dir_for("rgb_front")) / f"{number:06d}.png").write_text("frame")
            with monkeypatch.context() as disk:
                disk.setattr(tarfile, "open", Mock(side_effect=error) if error else write_shard)
                try:
                    stager.after_tick()
                except KeyboardInterrupt:        # the kill came in the middle of this shard
                    break
        return -9

    return run


def kept_frames(tmp_path):
    return sorted(path.name for path in (tmp_path / "stage").glob("*.recovery-*/rgb_front/*"))


# A shard that cannot be written is tried again with the next one, so the agent
# does not report it. When the disk stays full no new file appears, the watchdog
# kills the drive, and the job was driven three times over and ended as `killed`
# or `no_result`, with no sign of the reason.
def test_drive_killed_while_the_dataset_disk_is_full(manager, tmp_path, monkeypatch, capsys):
    quota = OSError(errno.EDQUOT, "Disk quota exceeded")
    assert evaluate(manager, killed_after_shards(monkeypatch, [None, quota, FULL])) == -9
    (job,) = read_jobs(manager.queue_file)
    expect(
        (job["status"], job.get("failure_kind"), job.get("storage_errors"), job["attempts"]),
        ("failed", "storage", 1, 1),
        "job killed while no shard could be written",
    )
    note = json.loads((save_dir(tmp_path) / "storage_errors.json").read_text())
    assert note["errors"] == 1 and "Disk quota exceeded" in note["first_error"]["message"]
    expect(kept_frames(tmp_path), ["000001.png", "000002.png"], "frames kept on the node")
    assert "they are kept on node-A in" in capsys.readouterr().err
    expect((manager.state_dir / "restart" / "node-A_gpu0.restart").exists(), False, "server restart requested")


# The last shard of a route is written when the agent is shut down. The stage had been
# renamed for it: if the evaluator was killed then, its frames stayed in the node's
# memory for good, and no log said so.
def test_drive_killed_while_it_writes_the_last_shard(manager, tmp_path, monkeypatch, capsys):
    from team_code.sensor_stager import SensorStager

    def run(checkpoint_path):
        stager = SensorStager(os.path.dirname(checkpoint_path), stage_root=os.environ["HPC_CARLA_STAGE_ROOT"])
        (Path(stager.dir_for("rgb_front")) / "000000.png").write_text("frame")
        with monkeypatch.context() as disk:
            disk.setattr(tarfile, "open", Mock(side_effect=KeyboardInterrupt))
            with pytest.raises(KeyboardInterrupt):
                stager.finalize()
        return -9

    evaluate(manager, run)
    expect(kept_frames(tmp_path), ["000000.png"], "frames kept on the node")
    assert "they are kept on node-A in" in capsys.readouterr().err
    expect([path.name for path in (tmp_path / "stage").iterdir() if ".recovery-" not in path.name], [], "other stages")


# A shard that failed for a moment loses nothing: the next one takes its frames. If
# the evaluator is killed before that one, a single failure does not explain it, and
# a kill in the middle of a shard is not the storage's fault either.
@pytest.mark.parametrize("outcomes,kept", [
    ([FULL, None], []), ([FULL, None, FULL], ["000002.png"]), ([None, KeyboardInterrupt], ["000001.png"]),
], ids=["storage-came-back", "failed-once-before-the-kill", "killed-while-writing"])
def test_other_kills_are_still_retried(manager, tmp_path, monkeypatch, capsys, outcomes, kept):
    monkeypatch.setenv("LAUNCH_FAIL_SEC", "0")
    assert evaluate(manager, killed_after_shards(monkeypatch, outcomes)) == -9
    (job,) = read_jobs(manager.queue_file)
    expect((job["status"], job.get("failure_kind"), job.get("storage_errors")), ("pending", "no_result", None), "job")
    expect((save_dir(tmp_path) / "storage_errors.json").exists(), False, "note beside the data")
    expect(kept_frames(tmp_path), kept, "frames kept on the node")
    expect("they are kept on node-A in" in capsys.readouterr().err, bool(kept), "log names the kept frames")


# The server hangs or dies while the disk is full. The job is a storage failure, but
# without a restart the next job would run into the same server.
def test_dead_server_is_replaced_although_the_storage_failed_too(manager, monkeypatch):
    monkeypatch.setenv("LAUNCH_FAIL_SEC", "0")
    assert evaluate(manager, lambda path: killed_after_shards(monkeypatch, [FULL, FULL])(path) and 1) == 1
    (job,) = read_jobs(manager.queue_file)
    expect((job["status"], job.get("failure_kind")), ("failed", "storage"), "job without a route result")
    expect((manager.state_dir / "restart" / "node-A_gpu0.restart").exists(), True, "server restart requested")


# The route was over when its last sensor data did not fit on the disk. The server is sound.
def test_a_full_disk_does_not_replace_the_server(manager, monkeypatch):
    monkeypatch.setenv("LAUNCH_FAIL_SEC", "0")
    expect(evaluate(manager, checkpoint(1, 2), rc=74), 74, "exit status")
    (job,) = read_jobs(manager.queue_file)
    expect((job["status"], job["attempts"], job.get("failure_kind")), ("failed", 1, "storage"), "job")
    expect((manager.state_dir / "restart" / "node-A_gpu0.restart").exists(), False, "server restart requested")


# A note left on the node by an attempt whose scheduler process died must not
# be charged to the next attempt of the same job.
def test_stale_node_local_note_is_dropped_before_a_new_attempt(manager, tmp_path):
    stale = node_local_note(save_dir(tmp_path))
    stale.parent.mkdir(parents=True)
    stale.write_text('{"errors": 99}')
    assert evaluate(manager, checkpoint(1, 1)) == 0
    (job,) = read_jobs(manager.queue_file)
    expect((job["status"], job.get("storage_errors")), ("completed", None), "clean attempt after a stale note")
    expect((save_dir(tmp_path) / "storage_errors.json").exists(), False, "stale note copied into the new attempt")


# The same for frames whose shard could not be written. The next attempt's agent
# clears them away, but an attempt that ends before its agent is built was blamed.
def test_frames_of_an_earlier_attempt_are_not_charged_to_the_next_one(manager, tmp_path, monkeypatch, capsys):
    fork_and_join(evaluate, manager, die_with_a_full_disk(monkeypatch), expected_exit=75)
    expect(manager.reclaim_stale(3), (0, 0), "jobs reclaimed")
    jobs = read_jobs(manager.queue_file)
    jobs[0]["status"] = "pending"
    write_jobs(manager.queue_file, jobs)
    assert evaluate(manager, None, rc=1) == 5       # the container does not start
    (job,) = read_jobs(manager.queue_file)
    expect((job["status"], job["failure_kind"], job.get("storage_errors")), ("pending", "launch", None), "next attempt")
    expect(kept_frames(tmp_path), ["000000.png", "000001.png"], "frames kept on the node")
    assert "they are kept on node-A in" in capsys.readouterr().err


def die_with_a_full_disk(monkeypatch):
    """Evaluator that cannot write its shards; then its worker is gone as well."""
    drive = killed_after_shards(monkeypatch, [FULL, FULL])
    return lambda path: drive(path) and os._exit(75)


# Worker and evaluation both ended with the allocation. The job was cut off, so it
# runs again, but its history has to say that the disk was full.
def test_job_cut_off_with_a_full_disk_runs_again_with_the_reason_on_record(manager, tmp_path, monkeypatch, capsys):
    fork_and_join(evaluate, manager, die_with_a_full_disk(monkeypatch), expected_exit=75)
    expect(manager.reclaim_stale(0), (0, 1), "jobs reclaimed as completed and as pending")
    (job,), (attempt,) = read_jobs(manager.queue_file), read_jobs(manager.completed_file)
    expect((job["status"], job.get("failure_kind")), ("pending", None), "job in the queue")
    expect((attempt["failure_kind"], attempt["storage_errors"]), ("storage", 1), "attempt in the history")
    expect(kept_frames(tmp_path), ["000000.png", "000001.png"], "frames kept on the node")
    assert "they are kept on node-A in" in capsys.readouterr().err


# The coordinator that settles a job can be on another node than the one that ran
# it, and may still have the note of an attempt of its own.
def test_note_of_this_node_says_nothing_about_a_drive_on_another(manager, tmp_path, monkeypatch):
    def drive_on_node_b():
        monkeypatch.setattr(manager, "node_name", "node-B")
        evaluate(manager, checkpoint(1, 1), after_save=lambda: os._exit(75))

    fork_and_join(drive_on_node_b, expected_exit=75)
    note = node_local_note(save_dir(tmp_path))
    note.parent.mkdir(parents=True)
    note.write_text('{"errors": 99}')
    expect(manager.reclaim_stale(0), (1, 0), "jobs reclaimed as completed and as pending")
    (job,) = read_jobs(manager.queue_file)
    expect((job["node"], job["status"], job.get("storage_errors")), ("node-B", "completed", None), "job of node B")


@pytest.mark.parametrize(
    "durable,local,expected",
    [(None, None, 0), ({"errors": 3}, None, 3), ({"errors": 3}, {"errors": 5}, 5), ("garbage", None, 1),
     ({"errors": "many"}, None, 1), (None, "", 1), ("", "", 1), ("", {"errors": 5}, 5)],
)
def test_note_counting(tmp_path, durable, local, expected):
    from manage_continuous import _collect_storage_errors

    directory = tmp_path / "job"
    directory.mkdir()
    for content, path in ((durable, directory / "storage_errors.json"), (local, node_local_note(directory))):
        if content is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content if isinstance(content, str) else json.dumps(content))
    expect(_collect_storage_errors(str(directory)), expected, "failed writes reported for the directory")
    if local is not None:
        record = json.loads((directory / "storage_errors.json").read_text())
        expect(record["errors"], 3 if durable == {"errors": 3} else expected, "record beside the data")


# With the dataset disk and the stage both full, no note could be written, and the job
# counted as complete. An empty file still fits on most full disks.
def test_note_on_a_disk_that_takes_no_more_data(agent_type, tmp_path):
    from manage_continuous import _collect_storage_errors

    directory = tmp_path / "job"

    def drive():
        cut_files_at(0)
        with redirect_stdout(io.StringIO()):
            driving_agent(agent_type, directory, SimpleNamespace(after_tick=Mock(side_effect=FULL))).run_step({}, 0.0)
        os._exit(0)

    fork_and_join(drive)
    expect({path.name for path in tmp_path.rglob("*") if path.is_file()},
           {node_local_note(directory).name, "storage_errors.json"}, "files left behind")
    expect(_collect_storage_errors(str(directory)), 1, "failed writes reported for the directory")


# -------------------------------------------------------------------- agent


def cut_files_at(size):
    """This process can write no file beyond `size` bytes: what fits is written, the
    rest fails, as on a full disk."""
    resource.setrlimit(resource.RLIMIT_FSIZE, (size, resource.getrlimit(resource.RLIMIT_FSIZE)[1]))


def driving_agent(agent_type, directory, stager=None):
    """An agent mid-route: configuration and model loading are behind it."""
    agent = object.__new__(agent_type)
    agent._global_step, agent._data_collection_started_at = 0, None
    agent.collect_data, agent.save_path = True, str(directory)
    agent.sensor_data_paths, agent._frames_saved_by_sensor = {}, {}
    agent._extensions, agent._pipeline, agent._stager = [], None, stager
    agent._inner_agent = SimpleNamespace(run_step=lambda data, timestamp: "steer")
    agent._config, agent.external_config = {}, None
    for done in ("_ensure_config_loaded", "_ensure_extensions_loaded",
                 "_ensure_pipeline_or_inner_loaded", "_initialize_data_collection"):
        setattr(agent, done, lambda *args, **kwargs: None)
    agent._coerce_control = agent._postprocess_control = lambda control: control
    return agent


def notes(directory):
    paths = (Path(directory) / "storage_errors.json", node_local_note(directory))
    return [json.loads(path.read_text()) if path.exists() else None for path in paths]


# A failed write used to propagate out of run_step, and the leaderboard recorded
# the route as "Agent crashed": a full filesystem read as a driving failure.
def test_failed_write_does_not_stop_the_drive(agent_type, tmp_path):
    directory = tmp_path / "job"
    stager = SimpleNamespace(after_tick=Mock(side_effect=FULL), finalize=Mock())
    agent = driving_agent(agent_type, directory, stager)
    for _ in range(3):
        expect(agent.run_step({}, 0.0), "steer", "control returned while writes fail")
    expect(agent._storage_errors, 3, "failed writes counted")
    durable, local = notes(directory)
    expect((durable["errors"], local["errors"]), (1, 1), "note written at the first failure")
    assert "No space left" in durable["first_error"]["message"]

    agent.destroy()
    durable, local = notes(directory)
    expect((durable["errors"], local["errors"]), (3, 3), "final count in both notes")
    summary = json.loads((directory / "run_summary.json").read_text())
    expect(summary["storage_errors"], 3, "run summary")


# OpenCV says that an image did not fit by returning False, or not at all if only its
# end is missing, and so does numpy with an array: "completed" jobs lacked frames or
# had unreadable ones.
def test_frame_cut_short_by_a_full_disk_is_noticed(agent_type, tmp_path):
    import numpy as np

    from team_code import consolidated_agent

    directory = tmp_path / "job"
    points = np.ones((255, 4), dtype=np.float32)          # 4,080 bytes, and 128 of header

    def drive():
        cut_files_at(4096)
        consolidated_agent.cv2.imwrite = Mock(return_value=False)
        consolidated_agent.cv2.imencode = Mock(return_value=(True, np.zeros((5000, 1), dtype=np.uint8)))
        agent = driving_agent(agent_type, directory)
        agent._sensor_type_by_id, agent._get_sensor_folder_name = {}, lambda kind, name: name
        for sensor, frame in (("rgb_front", np.zeros((2, 2, 4), dtype=np.uint8)), ("lidar", points),
                              ("speed", {"speed": 1.0})):
            agent.run_step({sensor: (7, frame)}, 0.35)
        agent.destroy()
        os._exit(0)

    fork_and_join(drive)
    durable, _local = notes(directory)
    expect((durable or {}).get("errors"), 2, "failed writes counted")
    summary = json.loads((directory / "run_summary.json").read_text())
    expect(summary["frames_saved_by_sensor"], {"speed": 1}, "frames that were saved")


# What the disk had taken of such a frame stayed and went into the dataset like a whole
# one. The tick's other sensors were not saved at all, although a speed still fitted.
def test_a_full_disk_costs_only_what_does_not_fit(agent_type, tmp_path):
    import numpy as np

    from team_code import consolidated_agent

    directory = tmp_path / "job"

    def drive():
        cut_files_at(4096)
        consolidated_agent.cv2.imencode = Mock(return_value=(True, np.zeros((5000, 1), dtype=np.uint8)))
        agent = driving_agent(agent_type, directory)
        agent._sensor_type_by_id, agent._get_sensor_folder_name = {}, lambda kind, name: name
        agent.run_step({"rgb_front": (7, np.zeros((2, 2, 4), dtype=np.uint8)), "imu": (7, {"compass": "x" * 5000}),
                        "lidar": (7, np.ones((255, 4), dtype=np.float32)), "speed": (7, {"speed": 1.0})}, 0.35)
        agent.destroy()
        os._exit(0)

    fork_and_join(drive)
    expect(sorted(str(path.relative_to(directory)) for path in directory.glob("*/*")), ["speed/000007.json"], "frames")
    expect(json.loads((directory / "speed/000007.json").read_text()), {"speed": 1.0, "_timestamp": 0.35}, "saved speed")
    expect((notes(directory)[0] or {}).get("errors"), 1, "ticks with a failed write")


# With a full dataset disk the frames pile up in the stage. Once it was full too, no
# tick got as far as the next shard: the stage stayed full after the disk had space
# again, also for the drives on the node's other GPUs.
def test_full_stage_is_emptied_when_the_dataset_disk_has_space_again(agent_type, tmp_path, monkeypatch):
    from team_code.sensor_stager import SensorStager

    directory = tmp_path / "job"
    stager = SensorStager(str(directory), stage_root=os.environ["HPC_CARLA_STAGE_ROOT"], shard_size=2)
    agent = driving_agent(agent_type, directory, stager)
    agent.sensor_data_paths["rgb_front"] = stager.dir_for("rgb_front")
    saved = []

    def save(_sensor, folder, frame, _raw, _timestamp):
        if len(os.listdir(folder)) == 3:
            raise FULL
        (Path(folder) / f"{frame:06d}.png").touch()
        saved.append(frame)

    monkeypatch.setattr(agent, "_save_single_sensor", save)
    write_shard = tarfile.open
    monkeypatch.setattr(tarfile, "open", Mock(side_effect=FULL))
    for frame in range(12):
        if frame == 8:
            monkeypatch.setattr(tarfile, "open", write_shard)
        agent.run_step({"rgb_front": (frame, None)}, 0.0)
    expect(saved, [0, 1, 2, 10, 11], "frames saved")
    expect(len(list(directory.glob("shards/*.tar"))), 2, "shards in the dataset")


def test_errors_that_are_not_io_still_fail_the_agent(agent_type, tmp_path):
    stager = SimpleNamespace(after_tick=Mock(side_effect=ValueError("bad frame")), finalize=Mock())
    agent = driving_agent(agent_type, tmp_path / "job", stager)
    with pytest.raises(ValueError):
        agent.run_step({}, 0.0)


# The final flush still ends the job (later routes would otherwise strand their
# frames on the node), but it is on record as a storage failure first.
def test_failed_final_flush_is_noted_then_raised(agent_type, tmp_path):
    directory = tmp_path / "job"
    stager = SimpleNamespace(after_tick=Mock(), finalize=Mock(side_effect=FULL))
    agent = driving_agent(agent_type, directory, stager)
    inner = agent._inner_agent
    inner.destroy = Mock()
    with pytest.raises(OSError):
        agent.destroy()
    durable, local = notes(directory)
    expect((durable["errors"], local["errors"]), (1, 1), "note for the failed flush")
    assert "final sensor flush" in durable["first_error"]["message"]
    inner.destroy.assert_called_once()


# One job directory serves every route of a route file, each with its own agent.
def test_count_continues_across_the_routes_of_a_job(agent_type, tmp_path):
    directory = tmp_path / "job"
    for failures in (2, 3):
        stager = SimpleNamespace(after_tick=Mock(side_effect=FULL), finalize=Mock())
        agent = driving_agent(agent_type, directory, stager)
        for _ in range(failures):
            agent.run_step({}, 0.0)
        agent.destroy()
    durable, local = notes(directory)
    expect((durable["errors"], local["errors"]), (5, 5), "failed writes over two routes")


def test_unusable_dataset_directory_is_not_a_setup_failure(agent_type, tmp_path, monkeypatch):
    blocker = tmp_path / "dataset"
    blocker.write_text("a file where the dataset directory should be")
    target = blocker / "tcp" / "job"
    monkeypatch.setenv("SAVE_PATH", str(target))
    agent = object.__new__(agent_type)
    agent.save_path, agent._data_collection_started_at = None, None
    agent._config, agent._global_step = {"collect_data": True}, 0
    agent._initialize_data_collection()   # used to raise NotADirectoryError
    expect(agent.collect_data, False, "data collection after the directory could not be made")
    expect(agent._storage_errors, 1, "failed writes counted")
    expect(json.loads(node_local_note(target).read_text())["errors"], 1, "node-local note")


def test_clean_route_leaves_no_note(agent_type, tmp_path):
    directory = tmp_path / "job"
    directory.mkdir()
    agent = driving_agent(agent_type, directory, SimpleNamespace(after_tick=Mock(), finalize=Mock()))
    agent.run_step({}, 0.0)
    agent.destroy()
    expect(notes(directory), [None, None], "notes after a route without failed writes")
    expect(os.path.isdir(os.path.dirname(str(node_local_note(directory)))), False, "note directory created")
