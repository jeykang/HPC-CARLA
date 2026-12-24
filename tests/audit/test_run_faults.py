"""`manage_continuous.py run` when something around the evaluation fails: a job
that is still held, an evaluator that dies after its last route, a dataset disk
or a log disk that is full, a setting that is no number."""

import errno
import fcntl
import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from audit_support import ROOT, ROUTE, checkpoint, evaluate, expect, read_jobs

SIM_CRASH = "Failed - Simulation crashed"
AGENT_CRASH = "Failed - Agent crashed"


def history(manager):
    return read_jobs(manager.completed_file)


def restart_requested(manager):
    return (manager.state_dir / "restart" / "node-A_gpu0.restart").exists()


def cut_off(statuses, total):
    """Checkpoint of an evaluation that the simulator ended early."""
    data = checkpoint(len(statuses), total)
    for record, status in zip(data["_checkpoint"]["records"], statuses):
        record["status"] = status
    data["entry_status"] = "Crashed"
    return data


def save_dir(tmp_path):
    return tmp_path / "dataset" / "tcp" / "weather_0" / "map_07" / Path(ROUTE).stem


# ----------------------------------------------------- a job that is still held


# An evaluator that outlives its attempt (stuck in I/O) keeps the lock of its job.
# When that job came first in the queue, every worker ended with a traceback, over
# and over, and the jobs behind it were never reached.
def test_a_held_job_does_not_stand_in_the_way_of_the_others(tmp_path, capsys):
    from manage_continuous import ContinuousManager

    manager = ContinuousManager(tmp_path / "state")
    assert manager.reset_queue(["tcp"], [0, 1], [ROUTE]) == 2
    first = min(read_jobs(manager.queue_file), key=lambda job: -job["weather"])      # the harder one
    with manager._attempt_lock(first["id"]) as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        expect(evaluate(manager, checkpoint(1, 1)), 0, "exit status while the first job is held")
        assert f"passing over job(s) {first['id']}:" in capsys.readouterr().out
        by_id = {job["id"]: job["status"] for job in read_jobs(manager.queue_file)}
        expect(by_id, {first["id"]: "pending", 1 - first["id"]: "completed"}, "jobs")
        expect(evaluate(manager, checkpoint(1, 1)), 2, "exit status when only the held job is left")
    expect(evaluate(manager, checkpoint(1, 1)), 0, "exit status once the lock is free")
    expect({job["status"] for job in read_jobs(manager.queue_file)}, {"completed"}, "jobs")


# ------------------------------------------ an end that comes after the results


def wait_forever(timeout):
    raise subprocess.TimeoutExpired("evaluator", timeout)


# The evaluator writes its last record before it lets go of CARLA and of the GPU.
# When it crashed or hung in doing so, the whole file was driven again, three times,
# and the job then ended as failed.
@pytest.mark.parametrize("evaluator, suspect", [
    (dict(rc=-11), False), (dict(rc=137), False), (dict(rc=1), False), (dict(rc=255), True),
    (dict(process=SimpleNamespace(wait=wait_forever)), True),
], ids=["segfault", "killed", "exception", "crash-exit", "hang"])
def test_an_evaluator_that_dies_after_its_last_route_has_finished(manager, monkeypatch, capsys, evaluator, suspect):
    monkeypatch.setenv("LAUNCH_FAIL_SEC", "0")
    expect(evaluate(manager, checkpoint(2, 2), **evaluator), 0, "exit status")
    (job,), (attempt,) = read_jobs(manager.queue_file), history(manager)
    expect((job["status"], job["attempts"], job.get("failure_kind"), attempt["status"], attempt["exit_code"]),
           ("completed", 1, None, "completed", 0), "job")
    assert "after it had recorded every route; its results count" in capsys.readouterr().err
    expect(restart_requested(manager), suspect, "server restart requested")


def test_results_of_a_failed_agent_stay_a_failure_of_the_agent(manager, monkeypatch):
    monkeypatch.setenv("LAUNCH_FAIL_SEC", "0")
    data = checkpoint(2, 2)
    data["entry_status"] = "Finished with agent errors"
    data["_checkpoint"]["records"][1]["status"] = AGENT_CRASH
    expect(evaluate(manager, data, process=SimpleNamespace(wait=wait_forever)), 1, "exit status")
    (job,) = read_jobs(manager.queue_file)
    expect((job["status"], job["attempts"], job["failure_kind"]), ("failed", 1, "agent"), "job")


# -------------------------------------------- an evaluator that was never launched


# The previous output is moved aside before the new attempt's directory is made. When
# the disk is too full for that, the directory stayed behind without a manifest, and
# the harvest, which follows the manifests back, no longer found the earlier results.
def test_previous_output_goes_back_when_the_evaluator_cannot_be_launched(manager, tmp_path, monkeypatch):
    monkeypatch.setenv("LAUNCH_FAIL_SEC", "0")
    evaluate(manager, cut_off(["Completed", SIM_CRASH], 3), rc=255)
    before = {path.name: path.read_bytes() for path in save_dir(tmp_path).iterdir()}
    assert "manifest.json" in before and "results.json" in before

    def disk_full(*_args, **_kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as fault:
        fault.setattr(manager, "_write_manifest", disk_full)
        code = evaluate(manager, checkpoint(3, 3))
    expect({path.name: path.read_bytes() for path in save_dir(tmp_path).iterdir()}, before, "previous output")
    expect(list((tmp_path / "dataset" / ".previous_attempts").iterdir()), [], "directories left behind")
    (job,) = read_jobs(manager.queue_file)
    expect((code, job["status"], job["attempts"], job["failure_kind"]), (5, "pending", 1, "launch"), "job")

    # The next attempt finds the results where its predecessor had left them.
    expect(evaluate(manager, checkpoint(3, 3)), 0, "exit status after the repair")
    attempt = read_jobs(manager.queue_file)[0]["attempt_id"]
    aside = tmp_path / "dataset" / ".previous_attempts" / attempt / "tcp" / "weather_0" / "map_07" / Path(ROUTE).stem
    expect({path.name: path.read_bytes() for path in aside.iterdir()}, before, "output moved aside")


def test_first_attempt_that_cannot_be_launched_leaves_no_directory(manager, tmp_path, monkeypatch):
    with monkeypatch.context() as fault:
        fault.setattr(manager, "_write_manifest", lambda *_a, **_k: (_ for _ in ()).throw(OSError(errno.EDQUOT, "quota")))
        code = evaluate(manager, checkpoint(1, 1))
    expect(save_dir(tmp_path).exists(), False, "directory of an attempt that never ran")
    expect(code, 5, "exit status")


# The rename itself can fail. Then nothing was moved, and nothing may be removed.
def test_output_that_cannot_be_moved_aside_is_left_alone(manager, tmp_path, monkeypatch):
    monkeypatch.setenv("LAUNCH_FAIL_SEC", "0")
    evaluate(manager, cut_off(["Completed", SIM_CRASH], 3), rc=255)
    before = {path.name: path.read_bytes() for path in save_dir(tmp_path).iterdir()}
    (tmp_path / "dataset" / ".previous_attempts").write_text("not a directory")
    code = evaluate(manager, checkpoint(3, 3))
    expect({path.name: path.read_bytes() for path in save_dir(tmp_path).iterdir()}, before, "previous output")
    expect(code, 5, "exit status")


# A slow filesystem can take minutes to refuse. That is no fault of the server.
def test_a_slow_refusal_is_still_a_launch_failure(manager, monkeypatch):
    monkeypatch.setenv("LAUNCH_FAIL_SEC", "0")
    monkeypatch.setattr(manager, "_write_manifest", lambda *_a, **_k: (_ for _ in ()).throw(OSError(errno.EIO, "I/O")))
    code = evaluate(manager, checkpoint(1, 1))
    expect(restart_requested(manager), False, "server restart requested")
    expect(code, 5, "exit status")


# The agent's own files were named as the cause; a route or scenario file was not.
@pytest.mark.parametrize("field, value, kind", [
    ("agent", "missing_agent", "agent"), ("route", "routes_town07_missing.xml", "launch"),
])
def test_missing_input_files_are_named_as_the_cause(manager, field, value, kind):
    queue = json.loads(manager.queue_file.read_text())
    queue["jobs"][0][field] = value
    queue["route_difficulty"][value] = 1.0
    manager.queue_file.write_text(json.dumps(queue))
    code = evaluate(manager, checkpoint(1, 1))
    (job,) = read_jobs(manager.queue_file)
    expect((job["status"], job.get("failure_kind"), code), ("failed", kind, 5), "job and exit status")


# ----------------------------------------------------- state and log that fail


# Nothing but the monitor reads the heartbeat.
def test_a_heartbeat_that_cannot_be_written_does_not_cost_the_job(manager, capsys):
    (manager.state_dir / "health").write_text("not a directory")
    expect(evaluate(manager, checkpoint(1, 1)), 0, "exit status")
    expect(read_jobs(manager.queue_file)[0]["status"], "completed", "job")
    assert "could not write the heartbeat" in capsys.readouterr().err


def run_with(tmp_path, evaluator, log, **environment):
    """The real command, with a listening port in place of CARLA."""
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        port = server.getsockname()[1]
        env = dict(os.environ, EVAL_CMD_TEMPLATE=evaluator, BASE_RPC_PORT=str(port), HPC_CARLA_GPUCOMP_LIB="",
                   **environment)
        with open(log, "w") as out:
            return subprocess.run([sys.executable, str(ROOT / "manage_continuous.py"), "run", "--port", str(port)],
                                  env=env, cwd=tmp_path, stdout=out, stderr=out, timeout=60).returncode


# A log disk that is full while the state directory is not. The message about the
# failure came before the update of the queue: the outcome was lost, the job stayed
# `running`, and Python's exit status 120 told the worker nothing.
@pytest.mark.parametrize("window, status, attempts, kind", [("120", "pending", 0, "launch"), ("0", "pending", 1, None)])
def test_a_full_log_disk_loses_no_outcome(manager, tmp_path, window, status, attempts, kind):
    code = run_with(tmp_path, "exit 1", "/dev/full", LAUNCH_FAIL_SEC=window)
    (job,) = read_jobs(manager.queue_file)
    expect((job["status"], job["attempts"], job.get("launch_failures")), (status, attempts, 1 if kind else None), "job")
    expect([row["failure_kind"] for row in history(manager)], [] if kind else ["no_result"], "attempt history")
    expect(code, 5 if kind else 1, "exit status")


# The heading of a job reached the log only at the end, behind everything the evaluator had said:
# `continuous_cli.py logs --job` then showed the job after it.
def test_the_heading_of_a_job_comes_first_in_the_log(manager, tmp_path):
    run_with(tmp_path, f"cat {tmp_path}/log > {tmp_path}/seen; echo 'the evaluator speaks'; exit 1", tmp_path / "log")
    assert "Starting Job #0" in (tmp_path / "seen").read_text()
    log = (tmp_path / "log").read_text()
    assert log.index("Starting Job #0") < log.index("the evaluator speaks"), log


# A shared filesystem can show a truncated queue for a moment.
def test_reclaim_reads_the_queue_again_after_a_bad_read(manager, monkeypatch):
    import manage_continuous

    real, reads = manage_continuous.json.load, []

    def load(handle):
        reads.append(handle.name)
        if len(reads) == 1:
            raise ValueError("truncated")
        return real(handle)

    monkeypatch.setattr(manage_continuous.json, "load", load)
    monkeypatch.setattr(manage_continuous.time, "sleep", lambda _seconds: None)
    expect(manager.reclaim_stale(0), (0, 0), "jobs reclaimed")
    expect(reads[:2], [str(manager.queue_file)] * 2, "files read")


# ------------------------------------------------------------------- settings


NUMBERS = ("JOB_MAX_LAUNCH_FAILURES", "JOB_MAX_ATTEMPTS", "JOB_TIMEOUT_SEC", "RUN_SEED", "DEAD_SERVER_BACKOFF_SEC",
           "LAUNCH_FAIL_SEC", "AGENT_REST_SEC", "COVERAGE_QUOTA", "BASE_RPC_PORT", "PORT_SPACING", "LOCAL_GPUS")


# `export JOB_MAX_LAUNCH_FAILURES=` ended every job with a traceback after its
# evaluation, before the outcome was recorded.
@pytest.mark.parametrize("value", ["", "three", "inf"])
def test_a_setting_that_is_no_number_falls_back_to_its_default(tmp_path, monkeypatch, capsys, value):
    from manage_continuous import ContinuousManager

    for name in NUMBERS:
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("GPU_ID")
    manager = ContinuousManager(tmp_path / "state")
    assert manager.reset_queue(["tcp"], [0], [ROUTE]) == 1
    expect(evaluate(manager, checkpoint(1, 1)), 0, "exit status")
    (job,) = read_jobs(manager.queue_file)
    expect((job["status"], job["effective_seed"], job["timeout_sec"], manager.local_gpus), ("completed", 2000, 3600, 1),
           "job")
    said = capsys.readouterr().err
    expect(said.count("JOB_TIMEOUT_SEC=" + value + " is not a number; using 3600"), 1 if value else 0, "reports")


def test_a_whole_number_may_be_written_as_a_decimal(monkeypatch):
    from manage_continuous import _setting

    for text, default, expected in (("7200.0", 3600, 7200), ("-3", 20.0, 0.0), ("2.5", 20.0, 2.5), ("12", 3, 12)):
        monkeypatch.setenv("A_SETTING", text)
        expect(_setting("A_SETTING", default, least=0), expected, f"A_SETTING={text}")


# --------------------------------------------------- a restart that was asked for


# The worker leaves a restart request alone while an earlier evaluation drives on the
# server. When that ended just then, the next job went to the server to be replaced.
def test_no_job_is_started_on_a_server_that_is_to_be_replaced(manager, tmp_path, monkeypatch):
    flag = tmp_path / "gpu0.restart"
    monkeypatch.setenv("RESTART_FLAG", str(flag))
    monkeypatch.setenv("DEAD_SERVER_BACKOFF_SEC", "0")
    flag.write_text("operator restart-gpu\n")
    expect(evaluate(manager, checkpoint(1, 1)), 3, "exit status while the request stands")
    expect((read_jobs(manager.queue_file)[0]["status"], flag.exists()), ("pending", True), "job and request")
    flag.unlink()
    expect(evaluate(manager, checkpoint(1, 1)), 0, "exit status afterwards")


# ------------------------------------------------------------------- averages


# Attempts that `reclaim` recovered have no duration. They were averaged in as 0 s.
def test_average_time_of_an_agent_leaves_out_unknown_durations(manager, tmp_path):
    row = {"agent": "tcp", "town": "07", "route": ROUTE, "node": "node-A", "gpu": 0}
    manager.completed_file.write_text(json.dumps({"jobs": [
        dict(row, id=0, status="completed", duration=600), dict(row, id=1, status="failed", duration=None),
        dict(row, id=2, status="completed", duration=1000)]}))
    out = tmp_path / "export.json"
    manager.export_results(str(out))
    expect(json.loads(out.read_text())["by_agent"], {"tcp": {"count": 3, "total_time": 1600, "avg_time": 800.0}},
           "time of the agent")
