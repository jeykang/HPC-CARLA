"""A queue `reset` starts a new campaign in a dataset tree that still holds the
previous one. Job ids restart at 0, so results must be told apart by campaign."""

import json

import pytest
from audit_support import ROUTE, checkpoint, evaluate, expect, read_jobs


def harvest(manager, dataset):
    from tools import harvest_results as hr

    return hr.harvest(hr.load_finished_jobs(manager.queue_file), dataset)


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


# Queues built before the campaign id existed carry none; nothing is filtered.
def test_queue_without_a_campaign_id_is_read_as_before(manager, tmp_path, monkeypatch):
    monkeypatch.setenv("LAUNCH_FAIL_SEC", "0")
    data = queue(manager)
    data.pop("campaign_id")
    for job in data["jobs"]:
        job.pop("campaign_id")
    manager.queue_file.write_text(json.dumps(data))
    assert evaluate(manager, checkpoint(2, 3), rc=255) == 255
    assert evaluate(manager, checkpoint(1, 3), rc=1) == 1
    rows, counters = harvest(manager, tmp_path / "dataset")
    expect(len(rows), 2, "routes harvested from a queue without campaign ids")
    expect(counters.other_campaign, 0, "archived outputs left out")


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


def test_tree_without_a_queue_is_counted_whole(two_campaigns, manager):
    from tools import classify_outcomes

    manager.queue_file.unlink()
    expect(classify_outcomes.aggregate(two_campaigns)["tcp"]["runs"], 2, "runs counted without a queue to go by")
