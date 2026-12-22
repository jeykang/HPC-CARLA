"""Every node of a run takes one flock on the shared state directory. Whether the
filesystem makes that lock exclusive between nodes cannot be tested here; what can
be tested is that an overlap is noticed and stops the run, that a working lock is
never taken for one, and that the cross-node self-test tells the two apart."""

import json
import multiprocessing
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from audit_support import ROOT, checkpoint, evaluate, expect, read_jobs

SELFTEST = ROOT / "tools" / "fs_lock_selftest.py"


def wait_for(path, seconds=8):
    deadline = time.monotonic() + seconds
    while not Path(path).exists():
        assert time.monotonic() < deadline, f"{path} did not appear"
        time.sleep(0.01)


def violation(manager):
    return json.loads(manager.lock_violation_file.read_text())


# ------------------------------------------------------------ overlap noticed


def hold(state, name):
    """A scheduler process on a filesystem whose flock excludes nobody."""
    import fcntl

    import manage_continuous

    fcntl.flock = lambda *args: None
    scheduler = manage_continuous.ContinuousManager(state)

    def inside():
        (state / f"{name}.inside").write_text(str(os.getpid()))
        wait_for(state / f"{name}.leave")

    try:
        scheduler._with_lock(inside)
    except manage_continuous.SchedulerLockError:
        os._exit(7)
    os._exit(0)


def test_two_processes_inside_the_lock_are_noticed(manager):
    state = manager.state_dir
    fork = multiprocessing.get_context("fork")
    first, second = fork.Process(target=hold, args=(state, "first")), fork.Process(target=hold, args=(state, "second"))
    try:
        first.start()
        wait_for(state / "first.inside")
        second.start()                         # enters although `first` is still inside
        wait_for(state / "second.inside")
        (state / "first.leave").touch()
        first.join(8)
        (state / "second.leave").touch()
        second.join(8)
        expect(first.exitcode, 7, "exit of the holder that found another identity on the lock")
        expect(second.exitcode, 0, "exit of the holder whose identity was still on the lock")
        record = violation(manager)
        expect(
            (record["detected_by"].split(":")[:2], record["other_holder"].split(":")[:2]),
            (["node-A", str(first.pid)], ["node-A", str(second.pid)]),
            "holders named in the record",
        )
        expect(record["state_dir"], str(state), "state directory in the record")
    finally:
        for child in (first, second):
            if child.is_alive():
                child.kill()
            child.join()


def test_overlap_is_raised_after_the_critical_section(manager, monkeypatch, capsys):
    import manage_continuous

    monkeypatch.setattr(manage_continuous.fcntl, "flock", lambda *args: None)
    other = manage_continuous.ContinuousManager(manager.state_dir)
    done = []

    def inside():
        other._with_lock(lambda: done.append("other"))     # a second holder comes and goes
        done.append("first")

    with pytest.raises(manage_continuous.SchedulerLockError, match="held by two processes at once"):
        manager._with_lock(inside)
    expect(done, ["other", "first"], "critical sections that ran")
    assert "fs_lock_selftest.py" in capsys.readouterr().err
    expect(sorted(violation(manager)), ["detected_at", "detected_by", "other_holder", "state_dir"], "record fields")


def test_first_record_is_kept(manager):
    manager._record_lock_violation("node-A:1:aa", "node-B:2:bb")
    manager._record_lock_violation("node-C:3:cc", "node-D:4:dd")
    expect(violation(manager)["other_holder"], "node-B:2:bb", "other holder in the record")


# ------------------------------------------------------- no false positives


BUMP = """
import json, sys
sys.path.insert(0, sys.argv[1])
from pathlib import Path
from manage_continuous import ContinuousManager

scheduler = ContinuousManager(Path(sys.argv[2]))
counter = scheduler.state_dir / "counter.json"

def bump():
    count = json.loads(counter.read_text())["count"] if counter.exists() else 0
    counter.write_text(json.dumps({"count": count + 1}))

for _ in range(int(sys.argv[3])):
    scheduler._with_lock(bump)
"""


# Each holder writes its identity and reads it back under the same lock, so with
# a lock that does exclude, contention alone must never look like an overlap.
def test_contention_on_a_working_lock_is_not_an_overlap(manager):
    processes, rounds = 4, 40
    children = [
        subprocess.Popen([sys.executable, "-c", BUMP, str(ROOT), str(manager.state_dir), str(rounds)],
                         stderr=subprocess.PIPE, text=True)
        for _ in range(processes)
    ]
    errors = [child.communicate(timeout=120)[1] for child in children]
    expect([child.returncode for child in children], [0] * processes, f"exit of every process ({errors})")
    expect(json.loads((manager.state_dir / "counter.json").read_text())["count"], processes * rounds, "updates kept")
    expect(manager.lock_violation_file.exists(), False, "overlap recorded")


def test_lock_works_where_the_identity_cannot_be_written(manager):
    manager.lock_owner_file.unlink()
    manager.lock_owner_file.mkdir()                  # open(..., "w") fails: nothing to compare
    expect(manager._with_lock(lambda: "result"), "result", "result of the critical section")
    expect(manager.lock_violation_file.exists(), False, "overlap recorded")


def test_error_in_the_critical_section_is_not_masked(manager):
    with pytest.raises(ZeroDivisionError):
        manager._with_lock(lambda: 1 / 0)
    expect(manager._with_lock(lambda: "next"), "next", "the lock after a failed critical section")
    expect(manager.lock_violation_file.exists(), False, "overlap recorded")


# ----------------------------------------------------------- run is stopped


def test_no_job_is_taken_while_an_overlap_is_on_record(manager, capsys):
    manager.lock_violation_file.write_text("{}")
    before = manager.queue_file.read_bytes()
    expect(manager.run_next_job(), 4, "return code of the scheduler")
    expect(manager.queue_file.read_bytes() == before, True, "queue untouched")
    expect(read_jobs(manager.queue_file)[0]["status"], "pending", "status of the job")
    assert "fs_lock_selftest.py" in capsys.readouterr().err

    manager.lock_violation_file.unlink()             # what the operator does after checking
    expect(evaluate(manager, checkpoint(1, 1)), 0, "return code once the record is removed")
    expect(read_jobs(manager.queue_file)[0]["status"], "completed", "status of the job")


def test_status_says_the_scheduler_is_halted(manager, monkeypatch, capsys):
    import manage_continuous

    manager.lock_violation_file.write_text("{}")
    monkeypatch.setattr(sys, "argv", ["manage_continuous.py", "status"])
    manage_continuous.main()
    assert "WARNING: the scheduler is halted" in capsys.readouterr().out


# ------------------------------------------------- the cross-node self-test


def selftest(*arguments, **environment):
    return subprocess.run(
        [sys.executable, str(SELFTEST), *map(str, arguments)],
        capture_output=True, text=True, timeout=120, env={**os.environ, **environment},
    )


def fields(line):
    return dict(part.split("=", 1) for part in line.split() if "=" in part)


def test_selftest_passes_where_locks_work(tmp_path):
    scratch, tasks, rounds = tmp_path / "selftest", 3, 25
    children = [
        subprocess.Popen([sys.executable, str(SELFTEST), str(scratch), str(rounds)], stdout=subprocess.PIPE, text=True)
        for _ in range(tasks)
    ]
    lines = [child.communicate(timeout=120)[0].strip() for child in children]
    expect([child.returncode for child in children], [0] * tasks, "exit of every task")
    for line in lines:
        seen = fields(line)
        expect(
            {key: seen[key] for key in ("rounds", "flock_overlaps", "stale_reads", "read_errors", "ledger_went_back")},
            {"rounds": str(rounds), "flock_overlaps": "0", "stale_reads": "0", "read_errors": "0",
             "ledger_went_back": "0"},
            f"what a task reported ({line})",
        )
    verdict = selftest(scratch, "--verify", tasks, rounds)
    expect((verdict.returncode, verdict.stdout.strip().endswith("PASS")), (0, True), f"verdict ({verdict.stdout})")


def test_selftest_fails_when_updates_are_missing(tmp_path):
    scratch = tmp_path / "selftest"
    assert selftest(scratch, 5).returncode == 0
    verdict = selftest(scratch, "--verify", 2, 5)            # a second task's 5 rounds never landed
    expect(verdict.returncode, 1, "exit status of the verdict")
    assert "FAIL (lost updates: 5)" in verdict.stdout, verdict.stdout


def test_selftest_reports_a_holder_already_inside(tmp_path):
    scratch = tmp_path / "selftest"
    scratch.mkdir()
    (scratch / "ledger").write_bytes(b"000000000000 1 other-node:1".ljust(95) + b"\n")   # busy: someone is inside
    report = selftest(scratch, 1)
    expect(fields(report.stdout)["flock_overlaps"], "1", f"overlaps reported ({report.stdout})")


def test_selftest_reports_a_replaced_file_it_cannot_see(tmp_path):
    scratch = tmp_path / "selftest"
    scratch.mkdir()
    (scratch / "ledger").write_bytes(b"000000000003 0 other-node:1".ljust(95) + b"\n")   # three updates made
    (scratch / "counter.json").write_text('{"gen": 2}')                                   # the name still shows two
    report = selftest(scratch, 1)
    seen = fields(report.stdout)
    expect(seen["stale_reads"], "1", f"stale reads reported ({report.stdout})")
    expect(float(seen["longest_stale_ms"]) >= 2900, True, "how long the stale view lasted")
