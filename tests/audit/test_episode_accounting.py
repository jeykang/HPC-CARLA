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
    finding,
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
    [False, pytest.param(True, marks=finding(1, "a shorter retry hides unique saved episodes"))],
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


@finding(1, "a first-attempt checkpoint disappears across worker death and reclaim")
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


@finding(1, "evaluator repetitions have distinct episode identities")
def test_indices_distinguish_repetitions(manager, tmp_path):
    assert evaluate(manager, checkpoint(2, 2, ids=[0, 0])) == 0
    scores = sorted(r["score_composed"] for r in harvest(manager, tmp_path / "dataset"))
    expect(scores, [0, 20], "scores of the two indexed repetitions")


@finding(2, "manifest-only failures count towards campaign health")
def test_manifest_only_failure_counts(manager, tmp_path):
    from tools import classify_outcomes

    assert evaluate(manager, None, rc=1) == 1
    groups = classify_outcomes.aggregate(tmp_path / "dataset")
    expect(sum(g["outcomes"]["infra_fail"] for g in groups.values()), 1, "failed attempted runs")


@finding(3, "terminal history must recover across a failed archive replacement")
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


@finding(3, "terminal input-validation failures belong to attempt history")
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


@finding(4, "per-town and overall completion count distinct jobs")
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
    [False, pytest.param(True, marks=finding(4, "distinct attempts each consume execution time"))],
    ids=["different-jobs", "retry"],
)
def test_both_execution_intervals_contribute(manager, tmp_path, same_job, report, expected):
    record_two_hours(manager, same_job)
    actual = interval_seconds(manager, tmp_path) if report == "timeline" else active_hours(manager)
    expect(actual, expected, f"{report} total for two disjoint one-hour attempts")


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


@finding(14, "a wall-clock timeout is eligible for retry under the technical reference")
def test_timeout_requeues_work(manager, monkeypatch):
    process = Mock(pid=101)
    process.wait.side_effect = [subprocess.TimeoutExpired("evaluator", 3600), -15]
    # Never signal even a coincidentally valid local PID.
    monkeypatch.setattr(os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(os, "killpg", lambda pgid, sig: None)
    evaluate(manager, None, process=process)
    (job,) = read_jobs(manager.queue_file)
    expect(job["status"], "pending", "route eligible for retry after timeout")
