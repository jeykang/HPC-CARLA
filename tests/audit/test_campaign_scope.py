"""A queue `reset` starts a new campaign in a dataset tree that still holds the
previous one. Job ids restart at 0, so results must be told apart by campaign."""

import csv
import json
import os
from calendar import timegm
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from audit_support import ROUTE, checkpoint, evaluate, expect, read_jobs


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
    expect(sorted(row["route_id"] for row in rows), ["RouteScenario_0", "RouteScenario_1"], "routes with --all-campaigns")
    expect(current in {row["attempt_id"] for row in rows}, False, "rows from this queue's shorter attempt")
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
