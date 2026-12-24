"""A queue `reset` starts a new campaign in a dataset tree that still holds the
previous one. Job ids restart at 0, so results must be told apart by campaign."""

import csv
import json
import os
import sys
from calendar import timegm
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from audit_support import ROUTE, checkpoint, evaluate, expect, read_jobs
from hpc_metrics import utc_now


def harvest(manager, dataset, **options):
    from tools import harvest_results as hr

    return hr.harvest(hr.load_finished_jobs(manager.queue_file), dataset, **options)


def queue(manager):
    return json.loads(manager.queue_file.read_text())


def manifest(tmp_path):
    directory = tmp_path / "dataset" / "tcp" / "weather_0" / "map_07" / "routes_town07_tiny"
    return json.loads((directory / "manifest.json").read_text())


def test_every_reset_starts_a_campaign_of_its_own(manager, tmp_path):
    first = queue(manager)
    assert first["campaign_id"] and first["created_at"]
    expect({job["campaign_id"] for job in first["jobs"]}, {first["campaign_id"]}, "campaign of the queued jobs")
    assert evaluate(manager, checkpoint(1, 1)) == 0
    expect(manifest(tmp_path)["campaign_id"], first["campaign_id"], "campaign recorded with the run")

    assert manager.reset_queue(["tcp"], [0], [ROUTE]) == 1
    second = queue(manager)
    expect(second["campaign_id"] != first["campaign_id"], True, "a reset changes the campaign")
    expect(read_jobs(manager.queue_file)[0]["id"], 0, "job ids restart at 0")


def test_jobs_added_later_belong_to_the_campaign(manager):
    manager.add_jobs("tcp", [1], [ROUTE])
    data = queue(manager)
    expect(len(data["jobs"]), 2, "jobs after an add")
    expect({job["campaign_id"] for job in data["jobs"]}, {data["campaign_id"]}, "campaign of every job")


# Campaign 1 finished both routes. After a reset, campaign 2's job 0 for the same
# condition archived that output under its own attempt and then failed after one
# route. The harvest followed the archive (same job id) and reported campaign
# 1's two routes as campaign 2's.
def test_harvest_leaves_out_what_the_previous_campaign_wrote(manager, tmp_path, monkeypatch):
    monkeypatch.setenv("LAUNCH_FAIL_SEC", "0")
    assert evaluate(manager, checkpoint(2, 2)) == 0
    earlier = manifest(tmp_path)["attempt_id"]
    assert manager.reset_queue(["tcp"], [0], [ROUTE]) == 1
    assert evaluate(manager, checkpoint(1, 2), rc=1) == 1
    current = read_jobs(manager.queue_file)[0]["attempt_id"]

    rows, counters = harvest(manager, tmp_path / "dataset")
    expect(
        [(row["route_id"], row["attempt_id"] == current) for row in rows],
        [("RouteScenario_0", True)],
        "routes credited to the new campaign",
    )
    expect(earlier in {row["attempt_id"] for row in rows}, False, "rows taken from the earlier campaign")
    expect(counters.other_campaign, 1, "archived outputs recognised as another campaign's")


def test_retries_within_a_campaign_are_still_followed(manager, tmp_path, monkeypatch):
    monkeypatch.setenv("LAUNCH_FAIL_SEC", "0")
    assert evaluate(manager, checkpoint(2, 3), rc=255) == 255       # simulator failure, requeued
    assert evaluate(manager, checkpoint(1, 3), rc=1) == 1           # the retry got less far
    rows, counters = harvest(manager, tmp_path / "dataset")
    expect(sorted(row["route_id"] for row in rows), ["RouteScenario_0", "RouteScenario_1"], "routes of both attempts")
    expect(counters.other_campaign, 0, "archived outputs left out")


def without_campaign_id(manager):
    """Leave the queue as `reset` wrote it before campaign ids existed."""
    data = queue(manager)
    data.pop("campaign_id")
    data.pop("created_at")
    for job in data["jobs"]:
        job.pop("campaign_id")
    manager.queue_file.write_text(json.dumps(data))


# Queues built before the campaign id existed carry none: their own retries are
# followed as before.
def test_queue_without_a_campaign_id_is_read_as_before(manager, tmp_path, monkeypatch):
    monkeypatch.setenv("LAUNCH_FAIL_SEC", "0")
    without_campaign_id(manager)
    assert evaluate(manager, checkpoint(2, 3), rc=255) == 255
    assert evaluate(manager, checkpoint(1, 3), rc=1) == 1
    rows, counters = harvest(manager, tmp_path / "dataset")
    expect(len(rows), 2, "routes harvested from a queue without campaign ids")
    expect((counters.other_campaign, counters.older_sources), (0, 0), "archived outputs left out")


def move_back_in_time(run_directory, seconds):
    """Make a run directory look as if its attempt had run that much earlier."""
    described = json.loads((run_directory / "manifest.json").read_text())
    started = datetime.fromisoformat(described["created_at"].rstrip("Z"))
    described["created_at"] = (started - timedelta(seconds=seconds)).isoformat() + "Z"
    (run_directory / "manifest.json").write_text(json.dumps(described))
    for path in run_directory.iterdir():
        age = path.stat().st_mtime - seconds
        os.utime(str(path), (age, age))


@pytest.fixture
def earlier_queue_then_this_one(manager, tmp_path, monkeypatch):
    """An earlier queue finished both routes. This one, built without a campaign
    id, archived that output under its own first attempt and failed after one route."""
    monkeypatch.setenv("LAUNCH_FAIL_SEC", "0")

    def build(seconds_between):
        assert evaluate(manager, checkpoint(2, 2)) == 0
        move_back_in_time(tmp_path / "dataset" / "tcp" / "weather_0" / "map_07" / "routes_town07_tiny",
                          seconds_between)
        assert manager.reset_queue(["tcp"], [0], [ROUTE]) == 1
        without_campaign_id(manager)
        assert evaluate(manager, checkpoint(1, 2), rc=1) == 1
        return read_jobs(manager.queue_file)[0]["attempt_id"]

    return build


# Without a campaign id only time separates the two queues: the earlier output
# was written before this queue's first attempt, by an attempt it has no record of.
def test_queue_without_a_campaign_id_leaves_out_what_was_written_before_it(earlier_queue_then_this_one, manager, tmp_path):
    current = earlier_queue_then_this_one(86400)
    rows, counters = harvest(manager, tmp_path / "dataset")
    expect([(row["route_id"], row["attempt_id"]) for row in rows], [("RouteScenario_0", current)],
           "routes credited to this queue")
    expect((counters.older_sources, counters.older_records), (1, 2), "result files and records from before the queue")

    rows, counters = harvest(manager, tmp_path / "dataset", all_campaigns=True)
    expect([(row["route_id"], row["attempt_id"] == current) for row in rows],
           [("RouteScenario_0", True), ("RouteScenario_1", False)],
           "routes with --all-campaigns, taken from this queue's attempt where it got to them")
    expect((counters.older_sources, counters.older_records), (1, 2), "what --all-campaigns reports having kept")


# Clocks differ between nodes: output from the last five minutes before the
# first attempt is not taken for an earlier queue's.
def test_output_from_just_before_the_first_attempt_is_kept(earlier_queue_then_this_one, manager, tmp_path):
    earlier_queue_then_this_one(120)
    rows, counters = harvest(manager, tmp_path / "dataset")
    expect((len(rows), counters.older_sources), (2, 0), "routes harvested, result files left out")


# An attempt that the queue has on record is its own whatever the clocks say.
def test_an_attempt_on_record_is_never_taken_for_older_output(manager, tmp_path, monkeypatch):
    monkeypatch.setenv("LAUNCH_FAIL_SEC", "0")
    without_campaign_id(manager)
    assert evaluate(manager, checkpoint(2, 3), rc=255) == 255
    move_back_in_time(tmp_path / "dataset" / "tcp" / "weather_0" / "map_07" / "routes_town07_tiny", 86400)
    assert evaluate(manager, checkpoint(1, 3), rc=1) == 1
    rows, counters = harvest(manager, tmp_path / "dataset")
    expect((len(rows), counters.older_sources), (2, 0), "routes harvested, result files left out")


def stamp(text):
    return timegm(datetime.fromisoformat(text).timetuple())


FIRST_ATTEMPT = "2026-07-16T08:00:00"


def campaign_without_attempt_ids(tmp_path):
    """State and output as the code wrote them before attempts had ids: a first
    attempt reused the directory it found, rewrote the manifest at once, and
    the checkpoint only when the evaluator got as far as starting its routes.

    Every checkpoint holds two routes of five minutes each.

    weather 0  died after 20 s: the checkpoint is what an earlier queue left
    weather 1  wrote its own checkpoint
    weather 2  wrote its own; the file was modified after the attempt had ended
    weather 4  on record as dying after 30 s; the file was written the next day
               (a later attempt that left no record, or a file copied since)
    weather 5  never run by this queue: the whole directory is an earlier one's
    """
    state, dataset = tmp_path / "state", tmp_path / "dataset"
    state.mkdir(exist_ok=True)

    def job(number, weather, status, start, end):
        return {"id": number, "agent": "tcp", "weather": weather, "route": ROUTE, "town": "07",
                "status": status, "attempts": 1, "gpu": 0, "start_time": start + "Z", "end_time": end + "Z",
                "duration": stamp(end) - stamp(start)}

    def output(weather, job_id, attempt_started, checkpoint_written):
        directory = dataset / "tcp" / f"weather_{weather}" / "map_07" / "routes_town07_tiny"
        directory.mkdir(parents=True)
        (directory / "manifest.json").write_text(json.dumps(
            {"job_id": job_id, "attempt": 1, "seed": 2000, "created_at": attempt_started + "Z"}))
        saved = checkpoint(2, 2)
        for route in saved["_checkpoint"]["records"]:
            route["meta"] = {"duration_system": 300.0, "duration_game": 250.0, "route_length": 120.0}
        (directory / "results.json").write_text(json.dumps(saved))
        os.utime(str(directory / "results.json"), (stamp(checkpoint_written), stamp(checkpoint_written)))

    failed = job(0, 0, "failed", "2026-07-16T09:00:00", "2026-07-16T09:00:20")
    jobs = [dict(failed, status="pending", start_time=None, end_time=None, duration=None),
            job(1, 1, "completed", "2026-07-16T08:10:00", "2026-07-16T10:00:00"),
            job(2, 2, "completed", "2026-07-16T08:20:00", "2026-07-16T10:00:00"),
            job(4, 4, "failed", "2026-07-16T08:30:00", "2026-07-16T08:30:30")]
    earliest = job(3, 3, "failed", FIRST_ATTEMPT, "2026-07-16T08:00:05")     # on record in the history only
    (state / "job_queue.json").write_text(json.dumps({"jobs": jobs, "total": 5, "completed": 2}))
    (state / "completed_jobs.json").write_text(json.dumps({"jobs": [earliest, failed]}))
    output(0, 0, "2026-07-16T09:00:01", "2026-07-06T12:00:00")
    output(1, 1, "2026-07-16T08:10:01", "2026-07-16T09:59:00")
    output(2, 2, "2026-07-16T08:20:01", "2026-08-01T00:00:00")
    output(4, 4, "2026-07-16T08:30:01", "2026-07-17T08:00:00")
    output(5, 7, "2026-07-05T00:00:00", "2026-07-05T03:00:00")
    return state / "job_queue.json", dataset


# The harvest reads whatever results.json is at a finished job's path. A job
# that died at launch was credited with the routes of the file it found there.
def test_checkpoint_older_than_the_queue_is_not_this_queues_result(tmp_path):
    from tools import harvest_results as hr

    queue_file, dataset = campaign_without_attempt_ids(tmp_path)
    rows, counters = hr.harvest(hr.load_finished_jobs(queue_file), dataset)
    expect(sorted({row["weather"] for row in rows}), [1, 2, 4], "conditions with harvested routes")
    expect((counters.older_sources, counters.older_records), (1, 2), "result files and records from before the queue")
    expect(counters.older_span, (stamp("2026-07-06T12:00:00"),) * 2, "when the left-out file was written")
    expect(counters.queue_first_start, stamp(FIRST_ATTEMPT), "first attempt on record (from the history)")
    expect(counters.after_record, 2, "result files newer than the attempt on record for them")
    report = "\n".join(hr.earlier_output_lines(counters))
    for expected in (FIRST_ATTEMPT + "Z", "1 with 2 route records (left out)", "written 2026-07-06T12:00:00Z",
                     "--all-campaigns", "newer than their attempt on record : 2"):
        assert expected in report, report

    rows, counters = hr.harvest(hr.load_finished_jobs(queue_file), dataset, all_campaigns=True)
    expect(sorted({row["weather"] for row in rows}), [0, 1, 2, 4], "conditions with --all-campaigns")
    assert "(kept: --all-campaigns)" in "\n".join(hr.earlier_output_lines(counters))


# File times do not survive every copy. The routes' own durations do: ten
# minutes of driving cannot be the work of an attempt that lasted 20 or 30 s.
def test_checkpoint_with_more_driving_than_its_attempt_lasted_is_reported(tmp_path):
    from tools import harvest_results as hr

    queue_file, dataset = campaign_without_attempt_ids(tmp_path)
    _rows, counters = hr.harvest(hr.load_finished_jobs(queue_file), dataset)
    expect((counters.outlasting, counters.outlasting_records, counters.outlasting_older), (2, 4, 1),
           "result files with more driving than their attempt, their records, those also older than the queue")
    assert "more driving than their attempt lasted : 2 with 4 route records" in "\n".join(hr.earlier_output_lines(counters))
    listed = {Path(row["result_file"]).parts[-4]: row for row in counters.in_doubt}
    expect(sorted(listed), ["weather_0", "weather_4"], "result files listed (one that is only newer is not)")
    expect({key: listed["weather_0"][key] for key in ("job_id", "records", "harvested", "attempt_sec", "driving_sec")},
           {"job_id": 0, "records": 2, "harvested": "no", "attempt_sec": 20, "driving_sec": 600}, "the file left out")
    expect(listed["weather_0"]["why"],
           "written before the queue's first attempt; more driving than the attempt on record lasted", "why")
    expect((listed["weather_4"]["harvested"], listed["weather_4"]["why"], listed["weather_4"]["file_written"]),
           ("yes", "newer than the attempt on record; more driving than the attempt on record lasted",
            "2026-07-17T08:00:00Z"), "the file that is only reported")


def said(counters):
    """What a harvest says about result files in doubt, wherever it read them."""
    listed = sorted((row["job_id"], Path(row["result_file"]).parts[-4], row["records"], row["harvested"], row["why"],
                     row["file_written"], row["attempt_started"], row["attempt_ended"], row["attempt_sec"],
                     row["driving_sec"]) for row in counters.in_doubt)
    return (listed, counters.older_sources, counters.older_records, counters.after_record, counters.outlasting,
            counters.outlasting_records, counters.outlasting_older)


def archive_every_finished_attempt(queue_file, failed=()):
    """The scheduler of that time archived every finished attempt; the fixture
    keeps some in the queue only. `failed` turns completed jobs into failures."""
    history_file = queue_file.with_name("completed_jobs.json")
    queue, history = json.loads(queue_file.read_text()), json.loads(history_file.read_text())
    archived = {job["id"] for job in history["jobs"]}
    for job in queue["jobs"]:
        if job["id"] in failed:
            job["status"] = "failed"
        if job["status"] in ("completed", "failed") and job["id"] not in archived:
            history["jobs"].append(dict(job))
    queue_file.write_text(json.dumps(queue))
    history_file.write_text(json.dumps(history))


# A job of that time that is run again gets a record of its new attempt, and the
# new attempt moves the old directory aside. What the harvest says about the old
# file must still come from the attempt of its own time: the new one says nothing
# about how long the old one had to drive.
def test_file_from_before_attempt_ids_is_held_against_the_attempt_of_its_time(tmp_path):
    from manage_continuous import ContinuousManager
    from tools import harvest_results as hr

    queue_file, dataset = campaign_without_attempt_ids(tmp_path)
    archive_every_finished_attempt(queue_file, failed=(1,))        # a failure after 110 minutes

    before = said(hr.harvest(hr.load_finished_jobs(queue_file), dataset)[1])
    expect([(row[0], row[8]) for row in before[0]], [(0, 20), (4, 30)], "jobs listed and how long their attempts lasted")

    manager = ContinuousManager(queue_file.parent)
    expect(manager.retry_failed(), 2, "failed jobs of that time set to run again")
    ran = [evaluate(manager, checkpoint(2, 2)) for _ in range(4)]
    expect(ran, [0, 0, 0, 2], "three jobs run again with the current scheduler, then none left")
    again = {job["id"]: job for job in read_jobs(queue_file)}
    expect([bool(again[number].get("attempt_id")) for number in (0, 1, 2, 4)], [True, True, False, True],
           "jobs whose record is now of a new attempt")
    moved = sorted(path.parts[-3] for path in (dataset / ".previous_attempts").glob("*/tcp/*/map_07/routes_town07_tiny"))
    expect(moved, ["weather_0", "weather_1", "weather_4"], "directories of that time moved aside by the new attempts")

    rows, counters = hr.harvest(hr.load_finished_jobs(queue_file), dataset)
    expect(said(counters), before, "what the harvest says about the files of that time, after as before")
    expect(sorted({row["weather"] for row in rows}), [0, 1, 2, 4], "conditions harvested")
    expect(sum(row["weather"] == 0 for row in rows), 2, "routes of the job whose old file was another queue's: the new attempt's")


# The attempt that wrote a file can have left no record at all: a job that was
# still running when its allocation ended, and that `reclaim` put back in the queue.
def test_file_of_an_attempt_without_a_record_is_not_held_against_a_later_one(tmp_path):
    from manage_continuous import ContinuousManager
    from tools import harvest_results as hr

    queue_file, dataset = campaign_without_attempt_ids(tmp_path)
    queue = json.loads(queue_file.read_text())
    for job in queue["jobs"]:
        if job["id"] in (1, 2):               # interrupted: ten minutes of driving on disk, no attempt on record
            job.update(status="pending", end_time=None, duration=None)
    queue_file.write_text(json.dumps(queue))
    # Job 2 was interrupted before its routes began: the file at its path is an earlier queue's.
    earlier = dataset / "tcp" / "weather_2" / "map_07" / "routes_town07_tiny" / "results.json"
    os.utime(str(earlier), (stamp("2026-07-06T12:00:00"),) * 2)

    manager = ContinuousManager(queue_file.parent)
    ran = [evaluate(manager, checkpoint(1, 2), rc=1) for _ in range(4)]       # jobs 0, 1 and 2: short attempts that fail
    expect(ran, [1, 1, 1, 2], "three jobs run with the current scheduler, then none left")
    rows, counters = hr.harvest(hr.load_finished_jobs(queue_file), dataset)
    listed = {Path(row["result_file"]).parts[-4]: row for row in counters.in_doubt}
    expect(sorted(listed), ["weather_0", "weather_2", "weather_4"],
           "result files listed: not the sound one whose attempt left no record")
    older = listed["weather_2"]
    expect((older["harvested"], older["why"], older["attempt_started"], older["attempt_ended"], older["attempt_sec"]),
           ("no", "written before the queue's first attempt", "", "", ""),
           "the earlier queue's file at the path of a job without an attempt on record")
    expect(sorted((row["weather"], row["route_id"]) for row in rows if row["weather"] in (1, 2)),
           [(1, "RouteScenario_0"), (1, "RouteScenario_1"), (2, "RouteScenario_0")],
           "routes harvested for the two jobs: the interrupted attempt's own two, and the new attempt's one")


# A reservation gives a job an attempt id, and only an attempt that starts moves
# the old directory aside. A job of that time whose server was down kept its
# output at its path under a manifest without an id, and the harvest dropped it
# as another attempt's.
def test_job_reserved_again_but_not_started_keeps_its_output_from_before_attempt_ids(tmp_path, monkeypatch):
    from unittest.mock import patch

    from manage_continuous import ContinuousManager
    from tools import harvest_results as hr

    monkeypatch.setenv("DEAD_SERVER_BACKOFF_SEC", "0")
    queue_file, dataset = campaign_without_attempt_ids(tmp_path)
    archive_every_finished_attempt(queue_file, failed=(1, 2))
    rows_before, counters_before = hr.harvest(hr.load_finished_jobs(queue_file), dataset)

    manager = ContinuousManager(queue_file.parent)
    expect(manager.retry_failed(), 3, "failed jobs of that time set to run again")
    reserved = set()
    with patch("manage_continuous.socket.create_connection", side_effect=OSError("refused")), \
            patch.object(manager, "_git_provenance", return_value=("fixture", False)):
        for _ in range(4):                    # each run takes one job, finds no server and hands it back
            expect(manager.run_next_job(), 6, "exit status of a run that found the CARLA server down")
            queue = json.loads(queue_file.read_text())
            reserved |= {job["id"] for job in queue["jobs"] if job.get("attempt_id")}
            for job in queue["jobs"]:         # let the next run take another job
                if job["id"] in reserved and job["status"] == "pending":
                    job["status"] = "cancelled"
            queue_file.write_text(json.dumps(queue))
    expect(sorted(reserved), [0, 1, 2, 4], "jobs of that time that now have an attempt id")
    expect(list((dataset / ".previous_attempts").glob("*")), [], "directories moved aside")

    rows, counters = hr.harvest(hr.load_finished_jobs(queue_file), dataset)
    expect(rows, rows_before, "routes harvested, after as before")
    expect(said(counters), said(counters_before), "what the harvest says about the files of that time")
    expect((counters.attempt_mismatches, counters.paths_taken), (0, 0), "paths read as another attempt's")


# `reset` replaces the queue and the history. They are the only record of when the
# campaign's attempts ran, so they are kept.
def test_reset_keeps_the_queue_it_replaces_and_its_attempt_records(manager, tmp_path, capsys):
    state = tmp_path / "state"
    expect(evaluate(manager, checkpoint(2, 2)), 0, "job of the first queue")
    names = ("job_queue.json", "completed_jobs.json")
    before = {name: (state / name).read_bytes() for name in names}
    written = {name: os.stat(str(state / name)).st_mtime_ns for name in names}
    capsys.readouterr()

    expect(manager.reset_queue(["tcp"], [0], [ROUTE]), 1, "jobs in the second queue")
    kept = sorted((state / "previous_queues").iterdir())
    expect(len(kept), 1, "kept queues")
    expect({name: (kept[0] / name).read_bytes() for name in names}, before, "the kept files")
    expect({name: os.stat(str(kept[0] / name)).st_mtime_ns for name in names}, written, "when the kept files were written")
    told = capsys.readouterr().out
    assert f"are kept in {kept[0]}" in told, told
    assert "has no campaign id" not in told, told           # the replaced queue had one

    # Nothing was started in the second queue: there is no record to lose.
    expect(manager.reset_queue(["tcp"], [0], [ROUTE]), 1, "jobs in the third queue")
    expect(len(list((state / "previous_queues").iterdir())), 1, "kept queues after replacing a queue that never ran")
    assert "are kept in" not in capsys.readouterr().out


def test_two_resets_in_the_same_second_keep_both_queues(manager, tmp_path):
    kept_queues = tmp_path / "state" / "previous_queues"
    expect(evaluate(manager, checkpoint(2, 2)), 0, "job of the queue")
    now = utc_now()
    taken = [kept_queues / (now + timedelta(seconds=later)).strftime("%Y%m%dT%H%M%SZ") for later in range(4)]
    for directory in taken:                                  # as if a reset had just kept a queue
        directory.mkdir(parents=True)
    expect(manager.reset_queue(["tcp"], [0], [ROUTE]), 1, "jobs in the next queue")
    added = [path for path in kept_queues.iterdir() if path not in taken]
    expect([(path.name[:-2] in {t.name for t in taken}, path.name[-2:]) for path in added], [(True, "-2")],
           "the directory of the second queue kept in that second")
    expect(sorted(path.name for path in added[0].iterdir()), ["completed_jobs.json", "job_queue.json"], "its files")


def test_reset_that_cannot_keep_the_records_changes_nothing(manager, tmp_path, monkeypatch):
    import manage_continuous

    state = tmp_path / "state"
    expect(evaluate(manager, checkpoint(2, 2)), 0, "job of the queue")
    names = ("job_queue.json", "completed_jobs.json", "runtime_estimates.json")
    before = {name: (state / name).read_bytes() for name in names}

    copy, copied = manage_continuous._copy_to_storage, []

    def second_copy_fails(source, target):
        copied.append(Path(target).name)
        if len(copied) == 2:
            raise OSError(28, "No space left on device")
        copy(source, target)

    monkeypatch.setattr(manage_continuous, "_copy_to_storage", second_copy_fails)
    with pytest.raises(RuntimeError, match="Cannot keep the records.*No space left"):
        manager.reset_queue(["tcp"], [0], [ROUTE])
    expect(copied, ["job_queue.json", "completed_jobs.json"], "files the reset tried to keep")
    expect({name: (state / name).read_bytes() for name in names}, before, "state files after the refused reset")
    expect(list((state / "previous_queues").iterdir()), [], "half-written copies left behind")
    monkeypatch.setattr(manage_continuous, "_copy_to_storage", copy)

    (state / "previous_queues").rmdir()
    (state / "previous_queues").write_text("not a directory")
    with pytest.raises(RuntimeError, match="Cannot keep the records"):
        manager.reset_queue(["tcp"], [0], [ROUTE])
    expect({name: (state / name).read_bytes() for name in names}, before, "state files after the second refused reset")


# The queue the final campaign of that time left behind is replaced by the next
# `reset`, and the next campaign's jobs move its directories aside. The check of
# its results must give the same answer at each of those points.
def test_queue_from_before_campaign_ids_can_be_checked_after_it_was_replaced(tmp_path, capsys):
    from manage_continuous import ContinuousManager
    from tools import harvest_results as hr

    queue_file, dataset = campaign_without_attempt_ids(tmp_path)
    rows_before, counters_before = hr.harvest(hr.load_finished_jobs(queue_file), dataset)
    expect(len(counters_before.in_doubt), 2, "result files in doubt before the reset")

    manager = ContinuousManager(queue_file.parent)
    capsys.readouterr()
    expect(manager.reset_queue(["tcp"], [0, 1, 2, 3, 4], [ROUTE]), 5, "jobs of the next queue, at the same paths")
    told = capsys.readouterr().out
    kept = next((queue_file.parent / "previous_queues").iterdir()) / "job_queue.json"
    assert "that queue has no campaign id" in told, told
    assert f"--queue {kept} --dataset-dir {dataset} --out-dir harvest_check" in told, told

    rows, counters = hr.harvest(hr.load_finished_jobs(kept), dataset)
    expect((rows, said(counters)), (rows_before, said(counters_before)), "the check of the kept queue, right after the reset")
    expect(counters.paths_taken, 0, "paths of the kept queue that hold another queue's output")

    ran = [evaluate(manager, checkpoint(1, 2), rc=1) for _ in range(6)]
    expect(ran, [1, 1, 1, 1, 1, 2], "the next queue's five jobs, then none left")
    rows, counters = hr.harvest(hr.load_finished_jobs(kept), dataset)
    expect((rows, said(counters)), (rows_before, said(counters_before)), "the check of the kept queue, after the next queue ran")
    # weather 3: the kept queue's job died before it had a directory, so nothing was there to move
    expect((counters.paths_taken, counters.paths_taken_found), (5, 4), "paths now holding the next queue's output; found moved aside")

    # Retries of the next queue move its own directories aside in turn: the chain gets longer.
    expect(manager.retry_failed(), 5, "jobs of the next queue set to run again")
    expect([evaluate(manager, checkpoint(2, 2)) for _ in range(6)], [0, 0, 0, 0, 0, 2], "their second attempts")
    rows, counters = hr.harvest(hr.load_finished_jobs(kept), dataset)
    expect((rows, said(counters)), (rows_before, said(counters_before)), "the check of the kept queue, after the retries")
    expect((counters.paths_taken, counters.paths_taken_found), (5, 4), "paths taken and found, after the retries")

    capsys.readouterr()
    expect(hr.main(["--queue", str(kept), "--dataset-dir", str(dataset), "--out-dir", str(tmp_path / "harvest_check")]),
           0, "exit status of the check as a command")
    summary = capsys.readouterr().out
    for expected in ("Result paths now holding another queue's output : 5", "read from where it was moved : 4",
                     "this queue's output not found                     : 1",
                     "result files written before it            : 1 with 2 route records (left out)"):
        assert expected in summary, summary

    # the next queue's own harvest is not given the kept queue's routes
    rows, counters = hr.harvest(hr.load_finished_jobs(queue_file), dataset)
    expect(sorted((row["weather"], row["route_id"]) for row in rows),
           [(weather, f"RouteScenario_{route}") for weather in range(5) for route in range(2)], "routes of the next queue")
    expect({row["job_status"] for row in rows}, {"completed"}, "status of the next queue's jobs")
    expect(counters.paths_taken, 0, "paths of the next queue that hold another queue's output")


# The same for a queue that has attempt ids and no campaign id.
def test_replaced_queue_with_attempt_ids_is_followed_too(manager, tmp_path, monkeypatch):
    from tools import harvest_results as hr

    monkeypatch.setenv("LAUNCH_FAIL_SEC", "0")
    dataset = tmp_path / "dataset"
    without_campaign_id(manager)
    assert evaluate(manager, checkpoint(1, 3), rc=255) == 255
    assert evaluate(manager, checkpoint(2, 3), rc=1) == 1         # the directory that the next queue will move
    rows_before, _ = harvest(manager, dataset)
    expect(len(rows_before), 2, "routes of the queue before it is replaced")

    expect(manager.reset_queue(["tcp"], [0], [ROUTE]), 1, "jobs of the next queue")
    assert evaluate(manager, checkpoint(3, 3)) == 0
    kept = next((tmp_path / "state" / "previous_queues").iterdir()) / "job_queue.json"
    rows, counters = hr.harvest(hr.load_finished_jobs(kept), dataset)
    expect(rows, rows_before, "routes of the kept queue")
    expect((counters.paths_taken, counters.paths_taken_found), (1, 1), "its path taken by the next queue; found moved aside")
    expect(len(harvest(manager, dataset)[0]), 3, "routes of the next queue")


def test_status_says_how_to_check_a_queue_without_a_campaign_id(tmp_path, monkeypatch, capsys):
    import manage_continuous

    def status():
        monkeypatch.setattr(sys, "argv", ["manage_continuous.py", "status"])
        monkeypatch.setattr(manage_continuous.time, "sleep", lambda _seconds: None)
        capsys.readouterr()
        manage_continuous.main()
        return capsys.readouterr().out

    queue_file, dataset = campaign_without_attempt_ids(tmp_path)
    told = status()
    assert "this queue has no campaign id" in told, told
    assert f"--queue {queue_file} --dataset-dir {dataset} --out-dir harvest_check" in told, told
    assert "before that directory is cleared" in told, told

    # Nothing to say about a queue of which no job was started, or one with an id.
    untouched = json.loads(queue_file.read_text())
    queue_file.write_text(json.dumps({"jobs": [dict(job, status="pending", attempts=0) for job in untouched["jobs"]]}))
    assert "campaign id" not in status()
    manage_continuous.ContinuousManager(queue_file.parent).reset_queue(["tcp"], [0], [ROUTE])
    assert "campaign id" not in status()


def test_harvest_says_when_it_has_nothing_to_tell_older_output_by(tmp_path):
    from tools import harvest_results as hr

    queue_file, dataset = campaign_without_attempt_ids(tmp_path)
    for name in ("job_queue.json", "completed_jobs.json"):
        state = json.loads((queue_file.parent / name).read_text())
        for job in state["jobs"]:
            job["start_time"] = None
        (queue_file.parent / name).write_text(json.dumps(state))
    rows, counters = hr.harvest(hr.load_finished_jobs(queue_file), dataset)
    expect((len(rows), counters.older_sources), (8, 0), "routes harvested, result files left out")
    report = "\n".join(hr.earlier_output_lines(counters))
    assert "cannot be told" in report and "first attempt on record" not in report, report
    # What does not need a start time is still reported.
    expect(counters.outlasting, 2, "result files with more driving than their attempt lasted")
    assert "more driving than their attempt lasted : 2" in report, report


def test_harvest_summary_is_silent_about_time_for_a_queue_with_a_campaign_id(manager, tmp_path):
    from tools import harvest_results as hr

    assert evaluate(manager, checkpoint(1, 1)) == 0
    _rows, counters = harvest(manager, tmp_path / "dataset")
    expect(hr.earlier_output_lines(counters), [], "lines about time")


def test_harvest_command_takes_all_campaigns(tmp_path, capsys):
    from tools import harvest_results as hr

    queue_file, dataset = campaign_without_attempt_ids(tmp_path)
    arguments = ["--queue", str(queue_file), "--dataset-dir", str(dataset), "--out-dir", str(tmp_path / "out")]
    assert hr.main(arguments) == 0
    assert "TOTAL ROUTE-EVALS HARVESTED                 : 6" in capsys.readouterr().out
    listing = tmp_path / "out" / "result_files_in_doubt.csv"
    with listing.open(newline="") as source:
        expect([(row["job_id"], row["harvested"]) for row in csv.DictReader(source)], [("0", "no"), ("4", "yes")],
               "result files listed beside the harvest")
    assert hr.main(arguments + ["--all-campaigns"]) == 0
    assert "TOTAL ROUTE-EVALS HARVESTED                 : 8" in capsys.readouterr().out
    with listing.open(newline="") as source:
        expect([row["harvested"] for row in csv.DictReader(source)], ["yes", "yes"], "the same files once kept")


def test_a_list_from_an_earlier_harvest_does_not_outlive_a_clean_one(tmp_path):
    from tools import harvest_results as hr

    stale = tmp_path / "result_files_in_doubt.csv"
    stale.write_text("left by an earlier harvest\n")
    expect(hr.write_doubts(hr.Counters(), str(tmp_path)), None, "listing written for a harvest with nothing in doubt")
    expect(stale.exists(), False, "the earlier listing is still there")


@pytest.fixture
def two_campaigns(manager, tmp_path):
    """Campaign 1 ran weather 0; the current campaign runs weather 1 in the same tree."""
    assert evaluate(manager, checkpoint(1, 1)) == 0
    assert manager.reset_queue(["tcp"], [1], [ROUTE]) == 1
    assert evaluate(manager, checkpoint(1, 1)) == 0
    return tmp_path / "dataset"


# The outcome and report tools scan the whole dataset tree: the previous
# campaign's runs were counted into the current one's totals.
def test_outcome_report_counts_the_current_campaign(two_campaigns):
    from tools import classify_outcomes

    expect(classify_outcomes.aggregate(two_campaigns)["tcp"]["runs"], 1, "runs counted for the current campaign")
    note = classify_outcomes.campaign_note()
    assert "1 run directory" in note and "--all-campaigns" in note
    expect(
        classify_outcomes.aggregate(two_campaigns, all_campaigns=True)["tcp"]["runs"],
        2,
        "runs counted with --all-campaigns",
    )
    expect(classify_outcomes.campaign_note(), "", "note when nothing was left out")


def test_verification_report_counts_the_current_campaign(two_campaigns):
    from tools import verification_report

    expect(len(verification_report.collect_rows(two_campaigns)), 1, "rows for the current campaign")
    expect(len(verification_report.collect_rows(two_campaigns, all_campaigns=True)), 2, "rows with --all-campaigns")


# --state-root chose the durations. The outcome tables took the campaign from $STATE_DIR, the
# simulation speeds came from the logs of all campaigns and the GPU load from every sample.
def test_paper_tables_are_about_the_campaign_in_the_state_root(manager, tmp_path, monkeypatch, capsys):
    from tools import paper_artifacts

    def campaign(weather, routes, speed):
        if weather:
            assert manager.reset_queue(["tcp"], [weather], [ROUTE]) == 1
        data = checkpoint(routes, routes)
        for record in data["_checkpoint"]["records"]:
            record["meta"] = {"duration_game": speed * 100, "duration_system": 100}
        assert evaluate(manager, data) == 0

    campaign(0, routes=1, speed=0.5)
    campaign(1, routes=3, speed=0.25)
    earlier, = (manager.state_dir / "previous_queues").iterdir()
    for name in ("job_queue.json", "completed_jobs.json"):
        queue = json.loads((earlier / name).read_text())
        for job in queue["jobs"]:
            job.update(start_time="2026-07-01T08:00:00Z", end_time="2026-07-01T09:00:00Z", duration=3600)
        (earlier / name).write_text(json.dumps(queue))
    completed = json.loads(manager.completed_file.read_text())
    completed["jobs"][0]["duration"] = 60
    manager.completed_file.write_text(json.dumps(completed))
    node = manager.state_dir / "metrics/node/node-A"
    node.mkdir(parents=True, exist_ok=True)
    (node / "gpu.jsonl").write_text("".join(json.dumps({"ts": ts, "index": 0, "util_sm": load}) + "\n" for ts, load in (
        ("2026-07-01T08:30:00+00:00", 10), ("2026-07-20T08:30:00+00:00", 50), (utc_now().isoformat(), 90))))

    monkeypatch.delenv("STATE_DIR")
    monkeypatch.chdir(tmp_path)
    seen = {}
    for name, state in (("current", manager.state_dir), ("earlier", earlier)):
        out = tmp_path / name
        assert paper_artifacts.main(["--dataset", "dataset", "--state-root", str(state), "--outdir", str(out)]) == 0
        def column(table, name):
            with (out / table).open() as source:
                return [float(row[name]) for row in csv.DictReader(source)]
        seen[name] = (column("agent_headline.csv", "valid"), column("sim_ratio_overall.csv", "mean"),
                      column("gpu_util_summary.csv", "mean"), column("job_duration_values.csv", "seconds"))
    expect(seen, {"current": ([3], [0.25], [90], [60]), "earlier": ([1], [0.5], [10], [3600])},
           "valid routes, simulation speed, GPU load and job durations of each campaign")

    # A campaign without durations left those of the one before it.
    completed["jobs"][0].pop("duration")
    manager.completed_file.write_text(json.dumps(completed))
    out = tmp_path / "earlier"
    assert paper_artifacts.main(["--dataset", "dataset", "--state-root", str(manager.state_dir), "--outdir", str(out)]) == 0
    expect(sorted(path.name for path in out.glob("job_duration*")), ["job_durations.csv"], "tables of the durations")

    # A mistyped --dataset gave a set of empty tables.
    capsys.readouterr()
    assert paper_artifacts.main(["--dataset", "elsewhere", "--state-root", str(earlier), "--outdir", "empty"]) == 1
    assert "No run output of this campaign under elsewhere" in capsys.readouterr().err
    assert not (tmp_path / "empty").exists()


# The same for the tools that scan the tree: weather 0 holds an earlier queue's
# checkpoint, weather 5 an earlier queue's whole run.
def test_outcome_report_of_a_queue_without_a_campaign_id(tmp_path):
    from tools import classify_outcomes, verification_report

    _queue_file, dataset = campaign_without_attempt_ids(tmp_path)
    expect(classify_outcomes.aggregate(dataset)["tcp"]["runs"], 3, "runs counted for this queue")
    note = classify_outcomes.campaign_note()
    for expected in ("2 run directories", FIRST_ATTEMPT + "Z", "no campaign id", "--all-campaigns"):
        assert expected in note, note
    expect(len(verification_report.collect_rows(dataset)), 3, "rows of the verification report")
    expect(classify_outcomes.aggregate(dataset, all_campaigns=True)["tcp"]["runs"], 5, "runs with --all-campaigns")
    expect(classify_outcomes.campaign_note(), "", "note when nothing was left out")


@pytest.mark.parametrize("text, expected", [
    ("2026-07-16T08:00:00Z", 1784188800.0),
    ("2026-07-16T08:00:00.250000Z", 1784188800.25),
    ("2026-07-16T08:00:00", 1784188800.0),
    ("2026-07-16T10:00:00+02:00", 1784188800.0),
    ("yesterday", None),
    ("", None),
    (None, None),
    (1784188800, None),
])
def test_scheduler_stamps_are_read_as_utc(text, expected):
    from tools.attempt_history import epoch, stamp as written

    expect(epoch(text), expected, f"seconds since 1970 for {text!r}")
    if expected is not None:
        expect(written(expected), "2026-07-16T08:00:00Z", "the same time written back")


def test_what_places_output_before_a_queue(tmp_path):
    from tools.attempt_history import QueueRecord, written_before_queue

    record = QueueRecord([{"attempt_id": "mine", "previous_attempt_id": "mine-too", "start_time": FIRST_ATTEMPT + "Z"},
                          {"start_time": "2026-07-17T00:00:00Z"}, {"start_time": None}, "not a row"])
    long_before, shortly_before = "2026-07-01T00:00:00Z", "2026-07-16T07:57:00Z"
    expect(record.first_start, stamp(FIRST_ATTEMPT), "first attempt on record")

    def placed(manifest, checkpoint=None, against=record):
        return written_before_queue(against, manifest, checkpoint)

    expect(placed({"attempt_id": "other", "created_at": long_before}), stamp("2026-07-01T00:00:00"), "an unknown earlier attempt")
    expect(placed({"attempt_id": "other", "created_at": shortly_before}), None, "an unknown attempt within the clock slack")
    expect(placed({"attempt_id": "other"}), None, "an unknown attempt without a time")
    expect(placed({"attempt_id": "mine", "created_at": long_before}), None, "an attempt on record")
    expect(placed({"attempt_id": "mine-too", "created_at": long_before}), None, "a predecessor on record")
    expect(placed({"attempt_id": "other", "created_at": long_before}, against=QueueRecord([{"attempt_id": "x"}])),
           None, "any output when no start time is on record")
    expect(placed({"attempt_id": "other", "created_at": long_before}, against=None), None, "any output without a record")

    checkpoint_file = tmp_path / "results.json"
    checkpoint_file.write_text("{}")
    os.utime(str(checkpoint_file), (stamp("2026-07-02T00:00:00"),) * 2)
    expect(placed({"created_at": "2026-07-16T09:00:00Z"}, checkpoint_file), stamp("2026-07-02T00:00:00"),
           "an old checkpoint under a manifest rewritten by this queue")
    os.utime(str(checkpoint_file), (stamp("2026-07-16T09:30:00"),) * 2)
    expect(placed({"created_at": long_before}, checkpoint_file), None, "a checkpoint this queue wrote")
    expect(placed({"created_at": long_before}, tmp_path / "missing.json"), stamp("2026-07-01T00:00:00"),
           "a directory without a checkpoint, by its manifest")
    expect(placed(None, tmp_path / "missing.json"), None, "a directory with nothing to go by")


def test_tree_without_a_queue_is_counted_whole(two_campaigns, manager):
    from tools import classify_outcomes

    manager.queue_file.unlink()
    expect(classify_outcomes.aggregate(two_campaigns)["tcp"]["runs"], 2, "runs counted without a queue to go by")
