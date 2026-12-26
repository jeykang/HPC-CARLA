"""Episode survival, durable terminal history and attempt accounting on local storage."""

import csv
import errno
import json
import os
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import Mock

import pytest
from audit_support import (
    ROOT,
    ROUTE,
    checkpoint,
    evaluate,
    expect,
    fork_and_join,
    read_jobs,
    write_jobs,
)


def harvest(manager, dataset):
    from tools import harvest_results as hr

    return hr.harvest(hr.load_finished_jobs(manager.queue_file), dataset)[0]


def export(manager, root):
    target = root / "export.json"
    manager.export_results(target)
    return json.loads(target.read_text())


@pytest.mark.parametrize(
    "shortens",
    [False, True],
    ids=["growing-prefixes", "shorter-retry"],
)
def test_retry_prefixes_preserve_the_union_of_issued_episodes(tmp_path, monkeypatch, shortens):
    from manage_continuous import ContinuousManager

    rng = random.Random(3180796)
    mismatches = []
    for case in range(12):
        root = tmp_path / str(case)
        dataset = root / "dataset"
        monkeypatch.setenv("DATASET_DIR", str(dataset))
        manager = ContinuousManager(root / "state")
        assert manager.reset_queue(["tcp"], [0], [ROUTE]) == 1
        longest = rng.randint(2, 5)
        sizes = sorted(rng.randint(1, longest) for _ in range(rng.randint(1, 3))) + [longest]
        if shortens:
            sizes.append(rng.randrange(1, longest))
        ledger = set()
        for attempt, size in enumerate(sizes):
            if attempt:
                assert manager.retry_failed(max_attempts=len(sizes)) == 1
            data = checkpoint(size, longest + 1)
            for record in data["_checkpoint"]["records"]:
                ledger.add((record["route_id"], record["scores"]["score_composed"]))
            assert evaluate(manager, data, rc=1) == 1
            observed = Counter((r["route_id"], r["score_composed"]) for r in harvest(manager, dataset))
            if observed != Counter(ledger):
                mismatches.append(
                    (case, sizes[: attempt + 1], sorted(ledger), sorted(observed.elements()))
                )
    expect(mismatches, [], "issued episode ledger after each attempt, seed 3180796")


def crashed(done, total):
    """The simulator crashed during route `done`: that route has a record, but does not count as processed."""
    data = checkpoint(done, total)
    data["entry_status"] = "Crashed"
    data["_checkpoint"]["records"].append(
        {"index": done, "route_id": f"RouteScenario_{done}", "status": "Failed - Simulation crashed", "scores": {}})
    return data


def setup_failed(total):
    """The agent could not be loaded, which the leaderboard finds out again for each route."""
    data = checkpoint(total, total)
    data["entry_status"] = "Finished with agent errors"
    for record in data["_checkpoint"]["records"]:
        record.update(status="Failed - Agent couldn't be set up", scores={"score_composed": 0.0})
    return data


def rejected(total):
    """The agent asked for sensors that are not allowed: the run ends at the first route."""
    data = crashed(0, total)
    data["entry_status"] = "Rejected"
    data["_checkpoint"]["records"][0]["status"] = "Failed - Agent's sensors were invalid"
    return data


def give_up(manager):
    """The job has used up its attempts."""
    jobs = read_jobs(manager.queue_file)
    for job in jobs:
        job["status"] = "failed"
    write_jobs(manager.queue_file, jobs)


# A job that crashed is repeated from its first route, and each attempt moves the
# directory of the one before aside. The outcome tables read the latest directory
# only: ten routes of which six had been finished came out as one valid route and
# nine infrastructure failures. The harvest did look at every attempt, but took
# ten failed set-ups for more progress than eight routes driven.
# (attempts_used: how many attempts the harvested rows come from.)
@pytest.mark.parametrize("attempts,outcomes,attempts_used", [
    ([crashed(6, 10), crashed(2, 10), crashed(1, 10)], {"valid_pass": 6, "infra_fail": 4}, 1),
    ([crashed(6, 10), None], {"valid_pass": 6, "infra_fail": 4}, 1),
    ([crashed(6, 10), crashed(8, 10), setup_failed(10), crashed(7, 10)], {"valid_pass": 8, "agent_error": 2}, 3),
    ([setup_failed(10), checkpoint(10, 10)], {"valid_pass": 10}, 1),
    ([crashed(6, 10), rejected(10)], {"valid_pass": 6, "infra_fail": 4}, 1),
    ([rejected(10), rejected(10)], {"agent_error": 10}, 1),
    ([checkpoint(0, 10), rejected(10)], {"agent_error": 10}, 1),
    ([checkpoint(0, 10), checkpoint(0, 10)], {"infra_fail": 10}, 0),
], ids=["crashes", "no checkpoint", "set-up failed once", "set-up repaired", "rejected later", "always rejected",
        "killed while loading, then rejected", "always killed while loading"])
def test_every_route_counts_once_over_all_attempts(manager, tmp_path, attempts, outcomes, attempts_used):
    from tools import classify_outcomes, verification_report

    dataset = tmp_path / "dataset"
    for result in attempts:
        if read_jobs(manager.queue_file)[0]["status"] == "failed":
            manager.retry_failed()
        evaluate(manager, result, rc=0 if result == checkpoint(10, 10) else 1)
    give_up(manager)
    table, (report,) = classify_outcomes.aggregate(dataset)["tcp"], verification_report.collect_rows(dataset)
    rows = harvest(manager, dataset)
    expect((dict(table["outcomes"]), table["runs"]), (outcomes, 1), "outcome table and number of runs")
    expect(dict(report["outcomes"]), outcomes, "outcomes in the verification report")
    scores = [20 * route for route in range(outcomes.get("valid_pass", 0))]
    expect((sorted(table["scores"]), sorted(report["scores"])), (scores, scores), "scores of the valid routes")
    driven = [row for row in rows if classify_outcomes.is_driving_outcome(row["status"])]
    expect(sorted(row["score_composed"] for row in driven), scores, "driven routes in the harvest")
    expect(len({row["attempt_id"] for row in rows}), attempts_used, "attempts the harvested rows come from")


# An attempt can die after it moved the previous directory and before it wrote a
# manifest of its own. The routes of the attempts before it are still there.
def test_routes_of_earlier_attempts_survive_an_attempt_without_a_manifest(manager, tmp_path):
    from tools import classify_outcomes

    dataset = tmp_path / "dataset"
    latest = dataset / "tcp" / "weather_0" / "map_07" / "routes_town07_tiny"
    evaluate(manager, crashed(6, 10), rc=1)
    evaluate(manager, None, rc=1, after_save=lambda: (latest / "manifest.json").unlink())
    evaluate(manager, crashed(1, 10), rc=1)
    give_up(manager)
    expect(dict(classify_outcomes.aggregate(dataset)["tcp"]["outcomes"]), {"valid_pass": 6, "infra_fail": 4}, "outcomes")


# The routes that a job has not reached yet counted as infrastructure failures. With 442
# routes in a file, a healthy campaign had 99 % of them for as long as it ran.
def test_routes_still_to_be_driven_are_not_failures(manager, tmp_path):
    from tools import classify_outcomes, verification_report

    dataset, seen = tmp_path / "dataset", {}

    def look(when):
        outcomes = dict(classify_outcomes.aggregate(dataset)["tcp"]["outcomes"])
        note = classify_outcomes.campaign_note()
        row, = verification_report.collect_rows(dataset)
        seen[when] = outcomes, dict(row["outcomes"]) == outcomes, "routes without a record (7) were not counted" in note

    evaluate(manager, crashed(2, 10), rc=255, after_save=lambda: look("running"))
    expect(read_jobs(manager.queue_file)[0]["status"], "pending", "the job waits for its next attempt")
    look("waiting")
    give_up(manager)
    look("given up")
    soon = {"valid_pass": 2, "infra_fail": 1}, True, True
    expect(seen, {"running": soon, "waiting": soon, "given up": ({"valid_pass": 2, "infra_fail": 8}, True, False)},
           "outcomes, the same in the report, routes named in the note")


# The attempt that got furthest spoke for the routes that several attempts had driven.
# Under the time limit that is the one with the fewest time-outs, so every table showed
# fewer of them than the agent has.
def test_first_attempt_that_drove_a_route_counts(manager, tmp_path):
    from tools import classify_outcomes

    def attempt(statuses, score):
        data = checkpoint(len(statuses), 10)
        for record, status in zip(data["_checkpoint"]["records"], statuses):
            record.update(status=status, scores={"score_composed": score})
        return data

    dataset, late = tmp_path / "dataset", "Failed - Agent timed out"
    evaluate(manager, attempt(["Completed", late, "Failed - Simulation crashed"], 1), rc=255)
    evaluate(manager, attempt(["Completed"] * 4 + ["Failed - Simulation crashed"], 2), rc=255)
    rows = {row["route_index"]: (row["status"], row["score_composed"]) for row in harvest(manager, dataset)}
    expect([rows[route] for route in range(4)],
           [("Completed", 1), (late, 1), ("Completed", 2), ("Completed", 2)], "harvested routes")
    table = classify_outcomes.aggregate(dataset)["tcp"]
    expect((dict(table["outcomes"]), sorted(table["scores"])),
           ({"valid_pass": 3, "valid_fail": 1, "infra_fail": 1}, [1, 1, 2, 2]), "outcome table")


# `add` can queue a condition a second time. The two jobs share one path, so each one's
# output ends up beneath the attempts of the other, where the harvest did not look.
def test_two_jobs_for_the_same_condition_keep_their_routes(manager, tmp_path):
    first, = read_jobs(manager.queue_file)
    queue = json.loads(manager.queue_file.read_text())
    queue["jobs"].append(dict(first, id=1))
    manager.queue_file.write_text(json.dumps(queue))
    for size in (6, 1, 2, 1):          # they take turns: 0, 1, 0, 1
        evaluate(manager, crashed(size, 10), rc=255)
    expect([job["attempts"] for job in read_jobs(manager.queue_file)], [2, 2], "attempts of each job")
    driven = [row["route_index"] for row in harvest(manager, tmp_path / "dataset") if row["status"] == "Completed"]
    expect(driven, list(range(6)), "routes driven")


# The archive also holds what an earlier campaign had left at the same path.
@pytest.mark.parametrize("scope", ["current campaign", "all campaigns", "no queue"])
def test_attempts_of_an_earlier_campaign_are_not_mixed_in(manager, tmp_path, scope):
    from tools import classify_outcomes

    dataset = tmp_path / "dataset"
    evaluate(manager, checkpoint(3, 3))
    manager.reset_queue(["tcp"], [0], [ROUTE])
    evaluate(manager, crashed(2, 3), rc=1)
    evaluate(manager, crashed(1, 3), rc=1)
    give_up(manager)
    if scope == "no queue":
        manager.queue_file.unlink()
    table = classify_outcomes.aggregate(dataset, all_campaigns=scope == "all campaigns")["tcp"]
    expect((dict(table["outcomes"]), table["runs"]), ({"valid_pass": 2, "infra_fail": 1}, 1), "outcomes and runs")
    note = classify_outcomes.campaign_note()
    expect("so the output of every campaign" in note, scope == "no queue", "says that the queue is missing")
    expect("left out" in note, False, "says that output was left out")


# Audit #1: a first-attempt checkpoint disappears across worker death and reclaim.
def test_checkpoint_visibility_across_worker_death(manager, tmp_path):
    def crash():
        evaluate(manager, checkpoint(1, 3), after_save=lambda: os._exit(73))

    fork_and_join(crash, expected_exit=73)
    dataset = tmp_path / "dataset"
    before = harvest(manager, dataset)
    assert manager.reclaim_stale(0) == (0, 1)
    after = harvest(manager, dataset)
    expect(
        [[r["route_id"] for r in rows] for rows in [before, after]],
        [["RouteScenario_0"], ["RouteScenario_0"]],
        "checkpoint before and after reclaim",
    )


# Audit #1: evaluator repetitions have distinct episode identities.
def test_indices_distinguish_repetitions(manager, tmp_path):
    assert evaluate(manager, checkpoint(2, 2, ids=[0, 0])) == 0
    scores = sorted(r["score_composed"] for r in harvest(manager, tmp_path / "dataset"))
    expect(scores, [0, 20], "scores of the two indexed repetitions")


# Audit #2: manifest-only failures count towards campaign health.
def test_manifest_only_failure_counts(manager, tmp_path):
    from tools import classify_outcomes

    assert evaluate(manager, None, rc=1) == 5
    give_up(manager)
    groups = classify_outcomes.aggregate(tmp_path / "dataset")
    expect(sum(g["outcomes"]["infra_fail"] for g in groups.values()), 1, "failed attempted runs")


# Audit #3: terminal history must recover across a failed archive replacement.
@pytest.mark.parametrize("finish_path", ["normal", "reclaim"])
def test_archive_rename_failure_is_recoverable(manager, tmp_path, monkeypatch, finish_path):
    if finish_path == "reclaim":

        def crash():
            evaluate(manager, checkpoint(1, 1), after_save=lambda: os._exit(74))

        fork_and_join(crash, expected_exit=74)

    replace = os.replace
    faults = []

    def once(src, dst):
        if Path(dst) == manager.completed_file and not faults:
            faults.append(dst)
            raise OSError(errno.ENOSPC, "one injected history rename fault")
        return replace(src, dst)

    with monkeypatch.context() as fault:
        fault.setattr(os, "replace", once)
        try:
            if finish_path == "normal":
                evaluate(manager, checkpoint(1, 1))
            else:
                manager.reclaim_stale(0)
        except OSError as exc:
            if exc.errno != errno.ENOSPC:
                raise
    assert len(faults) == 1, "history rename boundary was never reached"
    for _ in range(2):
        manager.reclaim_stale(0)
    saved = export(manager, tmp_path)["jobs"]
    (job,) = read_jobs(manager.queue_file)
    expect(
        [(j["id"], j["status"]) for j in saved],
        [(job["id"], "completed")],
        "recoverable, idempotent publication of one completed attempt",
    )


# Audit #3: terminal input-validation failures belong to attempt history.
def test_missing_input_writes_terminal_history(manager, tmp_path):
    jobs = read_jobs(manager.queue_file)
    jobs[0]["agent"] = "missing_agent_config"
    write_jobs(manager.queue_file, jobs)
    assert evaluate(manager, None, rc=1) != 0
    statuses = [(j["id"], j["status"]) for j in export(manager, tmp_path)["jobs"]]
    expect(statuses, [(jobs[0]["id"], "failed")], "failed attempt in exported history")


def test_failed_queue_publication_preserves_previous_snapshot(manager, monkeypatch):
    before = manager.queue_file.read_bytes()
    replace = os.replace

    def fail_queue(src, dst):
        if Path(dst) == manager.queue_file:
            raise OSError(errno.ENOSPC, "queue rename fault")
        return replace(src, dst)

    with monkeypatch.context() as fault:
        fault.setattr(os, "replace", fail_queue)
        with pytest.raises(OSError, match="queue rename fault"):
            manager.cancel_pending()
    expect(manager.queue_file.read_bytes(), before, "previous published queue bytes")
    assert manager.cancel_pending() == 1


def test_reclaim_twice_archives_one_completed_attempt(manager):
    result = checkpoint(1, 1)
    result["_checkpoint"]["records"][0]["scores"] = {"score_composed": 37, "score_route": 100}

    def crash():
        evaluate(manager, result, after_save=lambda: os._exit(75))

    fork_and_join(crash, expected_exit=75)
    manager.reclaim_stale(0)
    manager.reclaim_stale(0)
    (job,) = read_jobs(manager.queue_file)
    expect(
        [(r["attempt_id"], r["status"]) for r in read_jobs(manager.completed_file)],
        [(job["attempt_id"], "completed")],
        "one history entry for one recovered attempt",
    )
    (entry,) = read_jobs(manager.completed_file)
    expect(
        (entry["score_composed"], entry["score_route"]),
        (37, 100),
        "recovered driving score and completion percentage",
    )


# Audit #4: per-town and overall completion count distinct jobs.
def test_completed_job_count_after_retry(manager, tmp_path):
    assert evaluate(manager, checkpoint(1, 3), rc=1) == 1
    assert manager.retry_failed() == 1
    assert evaluate(manager, checkpoint(3, 3)) == 0
    doc = export(manager, tmp_path)
    expect(
        (doc["summary"]["total_completed"], doc["by_town"]["07"]["completed"]),
        (1, 1),
        "one completed job globally and in its town",
    )


def record_two_hours(manager, same_job):
    (base,) = read_jobs(manager.queue_file)
    attempts = [
        dict(
            base,
            id=base["id"] if same_job else i,
            status=status,
            attempt_id=f"attempt-{i}",
            attempts=i + 1,
            duration=3600,
            start_time=f"2026-01-01T0{i}:00:00Z",
            end_time=f"2026-01-01T0{i + 1}:00:00Z",
            node="n",
            gpu=0,
        )
        for i, status in enumerate(("failed", "completed"))
    ]
    write_jobs(manager.completed_file, attempts)
    write_jobs(manager.queue_file, attempts[-1:] if same_job else attempts)


def interval_seconds(manager, tmp_path):
    from tools import figure_data_export

    jobs = figure_data_export.load_terminal_jobs(manager.state_dir)
    figure_data_export.build_2b(jobs, {}, tmp_path)
    with (tmp_path / "fig2b_job_intervals.csv").open() as fp:
        return sum(int(row["duration_s"]) for row in csv.DictReader(fp))


def active_hours(manager):
    command = [
        sys.executable,
        str(ROOT / "tools/gpu_hours_audit.py"),
        "--queue",
        str(manager.queue_file),
        "--completed",
        str(manager.completed_file),
    ]
    output = subprocess.run(command, check=True, capture_output=True, text=True).stdout
    (line,) = [s for s in output.splitlines() if "ACTIVE GPU-COMPUTE =" in s]
    return float(line.split("=")[1].split()[0])


@pytest.mark.parametrize("report,expected", [("timeline", 7200), ("compute", 2.0)])
@pytest.mark.parametrize(
    "same_job",
    [False, True],
    ids=["different-jobs", "retry"],
)
def test_both_execution_intervals_contribute(manager, tmp_path, same_job, report, expected):
    record_two_hours(manager, same_job)
    actual = interval_seconds(manager, tmp_path) if report == "timeline" else active_hours(manager)
    expect(actual, expected, f"{report} total for two disjoint one-hour attempts")


# The time limit was one hour whatever the campaign's, and an attempt whose worker died left no trace.
def test_gpu_hours_follow_the_time_limit_and_name_dead_workers(manager, monkeypatch):
    record_two_hours(manager, same_job=False)
    attempts = read_jobs(manager.completed_file)
    attempts[0]["duration"] = 9000
    attempts.append(dict(attempts[1], id=2, attempt_id="attempt-2", duration=None, status="failed", end_time=None,
                         start_time="2026-01-01T04:00:00Z", reclaimed_at="2026-01-03T04:00:00Z"))
    write_jobs(manager.completed_file, attempts)
    write_jobs(manager.queue_file, attempts)
    expect(active_hours(manager), 2.0, "GPU hours with the default limit of an hour")
    monkeypatch.setenv("JOB_TIMEOUT_SEC", "7200")
    expect(active_hours(manager), 3.0, "GPU hours with a limit of two hours")
    command = [sys.executable, str(ROOT / "tools/gpu_hours_audit.py"), "--queue", str(manager.queue_file),
               "--completed", str(manager.completed_file)]
    output = subprocess.run(command, check=True, capture_output=True, text=True).stdout
    assert "at most 2.0 GPU-h more in 1 attempts whose worker died" in output

    # Attempts have their limit on record. It counts, not the one of the shell in which the tool runs.
    monkeypatch.delenv("JOB_TIMEOUT_SEC")
    attempts[0]["timeout_sec"] = 5400
    write_jobs(manager.completed_file, attempts)
    expect(active_hours(manager), 2.5, "GPU hours with the limit on record")
    output = subprocess.run(command, check=True, capture_output=True, text=True).stdout
    assert "capped at 1h or 1.5h" in output and "ceiling 4 h" in output, output


# Fig 2b took each attempt's routes from the harvest, which has every route once: the hours in which
# an attempt repeated routes, or was reclaimed later, showed no routes and no busy GPU.
def test_hourly_throughput_counts_what_each_attempt_recorded(manager, tmp_path):
    record_two_hours(manager, same_job=True)
    attempts = read_jobs(manager.completed_file)
    attempts[0].update(score_n_routes=6)
    attempts[1].update(score_n_routes=4)
    died = dict(attempts[0], attempt_id="attempt-2", attempts=3, score_n_routes=3, duration=None, end_time=None,
                start_time="2026-01-01T03:00:00Z", reclaimed_at="2026-01-05T00:00:00Z")
    write_jobs(manager.completed_file, [*attempts, died])
    harvest = tmp_path / "per_route_results.csv"
    with harvest.open("w", newline="") as target:
        rows = csv.writer(target)
        rows.writerow(["job_id", "attempt_id", "agent", "status"])
        rows.writerows([attempts[0]["id"], f"attempt-{number}", "tcp", "Completed"] for number in (0, 0, 0, 0, 0, 0, 1))
    (tmp_path / "logs").mkdir()
    result = subprocess.run([sys.executable, str(ROOT / "tools/figure_data_export.py"), "--harvest", str(harvest),
                             "--logs", str(tmp_path / "logs"), "--out", str(tmp_path / "figures")],
                            capture_output=True, text=True, env=dict(os.environ, STATE_DIR=str(manager.state_dir)))
    expect(result.returncode, 0, "exit status")
    with (tmp_path / "figures/fig2b_hourly.csv").open() as source:
        hours = [(row["hour_utc"][11:13], int(row["route_evals"]), row["active_gpu_max"]) for row in csv.DictReader(source)]
    # The end of the third attempt is not known: the longest of the others took an hour.
    expect(hours, [("00", 0, "1"), ("01", 6, "1"), ("02", 4, "0"), ("03", 0, "1"), ("04", 3, "0")],
           "recorded routes and busy GPUs in each hour")
    assert "13 recorded routes attributed (7 in the harvest)" in result.stdout
    readme = (tmp_path / "figures/README.md").read_text()
    assert "n=7 harvest" in readme and "1648" not in readme and "@" not in readme


def test_harvest_multiset_is_invariant_to_terminal_status_and_order(tmp_path):
    """24 generated manifests; oracle is the ledger BEFORE file/record permutations."""
    from manage_continuous import ContinuousManager

    rng = random.Random(20261201)
    for case in range(24):
        root = tmp_path / str(case)
        dataset = root / "dataset"
        manager = ContinuousManager(root / "state")
        ledger, jobs = Counter(), []
        for weather in range(rng.randint(2, 5)):
            status = rng.choice(["completed", "failed"])
            job = {
                "id": weather,
                "agent": "tcp",
                "town": "07",
                "weather": weather,
                "route": ROUTE,
                "status": status,
                "attempts": 1,
            }
            jobs.append(job)
            n = rng.randint(2, 6)
            data = checkpoint(n, n if status == "completed" else n + 1)
            for record in data["_checkpoint"]["records"]:
                score = rng.randint(0, 100)
                record["scores"]["score_composed"] = score
                ledger[(weather, record["route_id"], score)] += 1
            rng.shuffle(data["_checkpoint"]["records"])
            folder = dataset / "tcp" / f"weather_{weather}" / "map_07" / Path(ROUTE).stem
            folder.mkdir(parents=True)
            (folder / "results.json").write_text(json.dumps(data))
        rng.shuffle(jobs)
        write_jobs(manager.queue_file, jobs)
        write_jobs(manager.completed_file, list(reversed(jobs)))
        observed = Counter(
            (r["weather"], r["route_id"], r["score_composed"]) for r in harvest(manager, dataset)
        )
        expect(observed, ledger, f"harvest multiset, seed 20261201 example {case}")


# Audit #14: a wall-clock timeout is eligible for retry under the technical reference.
def test_timeout_requeues_work(manager, monkeypatch):
    process = Mock(pid=101)
    process.wait.side_effect = [subprocess.TimeoutExpired("evaluator", 3600), -15]
    # Never signal even a coincidentally valid local PID.
    monkeypatch.setattr(os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(os, "killpg", lambda pgid, sig: None)
    evaluate(manager, None, process=process)
    (job,) = read_jobs(manager.queue_file)
    expect(job["status"], "pending", "route eligible for retry after timeout")
