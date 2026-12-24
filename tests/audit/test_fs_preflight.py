"""A multi-node job measures, before any worker starts, whether the filesystem
under the state directory keeps its nodes apart (tools/fs_preflight.py), and the
scheduler takes the pause that the check stores. What two real nodes do cannot
be shown here: a stand-in for `srun` starts every node's tasks on this host
under different host names, and the verdicts that need a misbehaving filesystem
are fed from prepared measurements."""

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from audit_support import ROOT, expect

PREFLIGHT = ROOT / "tools" / "fs_preflight.py"

SRUN = """#!/bin/bash
# Stand-in for srun: the command once for each "node", at the same time, each under its own host name.
nodes=1
command=()
for argument in "$@"; do
  case "$argument" in
    --nodes=*) nodes="${argument#--nodes=}" ;;
    --ntasks-per-node=1) ;;
    --ntasks=*) echo "${argument#--ntasks=}" > "$(dirname "$0")/step_tasks" ;;
    --*) echo "unexpected option $argument" >&2; exit 91 ;;
    *) command+=("$argument") ;;
  esac
done
for node in $(seq "$nodes"); do
  SLURM_NODEID=$((node - 1)) FS_SELFTEST_HOST="node-$node" "${command[@]}" &
done
wait
"""


@pytest.fixture
def tool():
    from tools import fs_preflight

    return fs_preflight


@pytest.fixture
def state(tmp_path):
    directory = tmp_path / "state"
    directory.mkdir()
    return directory


@pytest.fixture
def launcher(tmp_path):
    def write(body=SRUN, name="srun"):
        path = tmp_path / "bin" / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(body)
        path.chmod(0o755)
        return str(path)

    return write


def preflight(state, *arguments, **environment):
    return subprocess.run(
        [sys.executable, str(PREFLIGHT), "--state-dir", str(state), *map(str, arguments)],
        capture_output=True, text=True, timeout=180, env={**os.environ, **environment},
    )


def record(state):
    return json.loads((state / "fs_check.json").read_text())


# ------------------------------------------------- with real tasks on one host


def test_clean_filesystem_changes_nothing(state, launcher):
    result = preflight(state, "--nodes", 2, "--rounds", 60, "--launcher", launcher())
    expect(result.returncode, 0, f"exit status ({result.stdout}{result.stderr})")
    assert "OK: the lock was never held twice" in result.stdout, result.stdout
    seen = record(state)
    expect((seen["verdict"], seen["run"]["rounds"], seen["run"]["hosts"], len(seen["run"]["tasks"])),
           ("clean", 240, ["node-1", "node-2"], 4), "what was recorded")
    expect(sorted(path.name for path in state.iterdir()), ["fs_check.json"], "what the check left in the state directory")


# Negative control: tasks that skip the lock overlap and lose updates. The job
# is told, loudly, and goes on; only FS_PREFLIGHT=strict stops it. A control
# run leaves nothing behind that `status` or the scheduler would act on.
@pytest.mark.parametrize("mode, status", [("on", 0), ("strict", 78)])
def test_lock_that_does_not_exclude_is_reported(state, launcher, mode, status):
    result = preflight(state, "--nodes", 2, "--rounds", 30, "--launcher", launcher(), "--no-lock", "--mode", mode)
    expect(result.returncode, status, f"exit status ({result.stdout}{result.stderr})")
    assert "THIS FILESYSTEM DOES NOT KEEP THE NODES APART" in result.stdout, result.stdout
    assert ("stopping here" in result.stdout) == (mode == "strict"), result.stdout
    expect([path.name for path in state.iterdir()], [], "what the control run left in the state directory")


def test_mode_comes_from_the_environment_of_the_job(state, launcher):
    result = preflight(state, "--nodes", 2, "--rounds", 30, "--launcher", launcher(), "--no-lock", FS_PREFLIGHT="strict")
    expect(result.returncode, 78, f"exit status with FS_PREFLIGHT=strict ({result.stdout})")


# A setting that is not known is said, so that a mistyped "strict" is not taken
# for a strict run in silence. It never stops a job.
@pytest.mark.parametrize("mode, status, noted", [
    ("STRICT", 78, False), (" strict ", 78, False), ("strcit", 0, True), ("on", 0, False), ("off", 0, False),
])
def test_only_the_word_strict_makes_the_check_strict(state, launcher, mode, status, noted):
    result = preflight(state, "--nodes", 2, "--rounds", 30, "--launcher", launcher(), "--no-lock", "--mode", mode)
    expect(result.returncode, status, f"exit status with --mode {mode!r} ({result.stdout})")
    expect(f"NOTE: FS_PREFLIGHT={mode} is not a setting of this check" in result.stdout, noted,
           f"note about the setting ({result.stdout})")


def test_pause_reaches_the_tasks_on_every_node(tool, state, launcher):
    found = tool.measure(state / "run", nodes=2, tasks_per_node=1, rounds=2, timeout=60, launcher=launcher(), settle=0.4)
    expect((len(found["tasks"]), found["rounds"], found["timed_out"]), (2, 4, False), "tasks, rounds, timed out")
    expect(found["seconds"] >= 1.6, True, f"four rounds took four pauses ({found['seconds']} s)")


@pytest.mark.parametrize("nodes, tasks_per_node", [(2, 2), (3, 1)])
def test_one_step_task_per_node_starts_that_nodes_tasks(tool, state, launcher, nodes, tasks_per_node):
    found = tool.measure(state / "run", nodes, tasks_per_node, rounds=3, timeout=60, launcher=launcher())
    hosts = sorted(task["host"] for task in found["tasks"])
    expect(hosts, sorted(f"node-{n + 1}" for n in range(nodes) for _ in range(tasks_per_node)), "host of every task")
    total = nodes * tasks_per_node * 3
    expect(tool.read_totals(state / "run", total), (total, 0, total, 0.0), "ledger, busy, counter, ms behind")


# The settings reach the self-test on the other nodes as arguments of the step, not through
# an environment that a site may or may not hand on.
def test_settings_reach_every_task_as_arguments(tool, tmp_path):
    stub = tmp_path / "selftest_stub.py"
    stub.write_text(
        "import json, os, sys\n"
        "names = ('FS_SELFTEST_SETTLE_SEC', 'FS_SELFTEST_TIMED', 'FS_SELFTEST_NO_LOCK', 'FS_SELFTEST_MAX_SEC')\n"
        "print(json.dumps([sys.argv[1:]] + [os.environ.get(name) for name in names]))\n")
    out = subprocess.run(["bash", "-c", tool.NODE_SCRIPT, "fs-check", str(stub), "/some/dir", "2", "7", "1.5", "3", "1", "30"],
                         capture_output=True, text=True, timeout=60, check=True,
                         env={k: v for k, v in os.environ.items() if not k.startswith("FS_SELFTEST_")}).stdout
    seen = [json.loads("[[" + part) for part in out.split("[[")[1:]]     # the two reports can share a line
    expect(seen, [[["/some/dir", "7"], "1.5", "3", "1", "30"]] * 2, "arguments and settings of the two tasks of a node")


# No argument of the step is empty, whatever is switched off: the positions of the
# settings then do not depend on how a launcher hands empty arguments on.
@pytest.mark.parametrize("settings", [
    {}, {"settle": 1.5}, {"no_lock": True}, {"seconds": 30.0}, {"settle": None, "seconds": None, "timed": 0},
])
def test_no_argument_of_the_step_is_empty(tool, state, launcher, tmp_path, settings):
    recorder = launcher('#!/bin/bash\nprintf "%s\\n" "$#" "$@" > "$(dirname "$0")/arguments"\n', name="recorder")
    tool.measure(state / "run", nodes=2, tasks_per_node=2, rounds=5, timeout=60, launcher=recorder, **settings)
    count, *arguments = (tmp_path / "bin" / "arguments").read_text().split("\n")[:-1]
    script = arguments.index(tool.NODE_SCRIPT)
    expect(arguments[:script], ["--nodes=2", "--ntasks-per-node=1", "bash", "-c"], "launcher options")
    expect((int(count), len(arguments[script + 1:]), all(arguments[script + 1:])), (len(arguments), 9, True),
           f"arguments counted by the launcher, arguments after the script, none empty ({arguments[script + 1:]})")


def test_step_on_a_part_of_the_allocation_names_its_tasks(tool, state, launcher, tmp_path):
    tool.measure(state / "whole", nodes=3, tasks_per_node=1, rounds=2, timeout=60, launcher=launcher(), allocation=3)
    expect((tmp_path / "bin" / "step_tasks").exists(), False, "--ntasks given for a step on every node")
    found = tool.measure(state / "part", nodes=2, tasks_per_node=1, rounds=2, timeout=60, launcher=launcher(), allocation=3)
    expect(((tmp_path / "bin" / "step_tasks").read_text().strip(), found["hosts"]), ("2", ["node-1", "node-2"]),
           "--ntasks and hosts of a step on two of three nodes")


# A slow filesystem gives a shorter measurement, not a longer wait before the job starts.
def test_slow_rounds_end_the_measurement_early(tool, state, launcher):
    started = time.monotonic()
    found = tool.measure(state / "run", nodes=2, tasks_per_node=1, rounds=1000, timeout=60, launcher=launcher(),
                         settle=0.2, seconds=1.0)
    expect(time.monotonic() - started < 10, True, "ended long before the thousand rounds were made")
    expect((len(found["tasks"]), found["timed_out"], 2 <= found["rounds"] <= 12), (2, False, True),
           f"tasks, timed out, a few rounds made ({found['rounds']})")
    expect(tool.assess(found, tool.read_totals(state / "run", found["rounds"]), least_handoffs=1)[0], "clean",
           "verdict on the rounds that were made")


# Tasks of a node share one pipe. With unbuffered output a report and its line end
# are two writes, so two reports can arrive as one line followed by two line ends.
def test_reports_that_ran_together_are_all_read(tool, state, launcher):
    report = "%-28s rounds=3 flock_overlaps=0 stale_reads=%d longest_stale_ms=0 read_errors=0%s ledger_went_back=0 other_host_handoffs=%d"
    together = (report % ("pod09:101", 0, "", 2) + report % ("pod17:202", 1, "(OSError)", 12) + "\n\n"
                + "1: " + report % ("pod17:203", 0, "", 1) + "\n" + report % ("pod09:102", 0, "", 0) + "\n")
    printing = launcher("#!/bin/bash\ncat <<'REPORTS'\n" + together + "REPORTS\n")
    found = tool.measure(state / "run", nodes=2, tasks_per_node=2, rounds=3, timeout=60, launcher=printing)
    expect([(task["host"], task["pid"], task["stale"], task["handoffs"]) for task in found["tasks"]],
           [("pod09", "101", 0, 2), ("pod17", "202", 1, 12), ("pod17", "203", 0, 1), ("pod09", "102", 0, 0)],
           "host, pid, stale reads and handoffs of every report")
    expect((found["hosts"], found["rounds"], found["other_output"]), (["pod09", "pod17"], 12, []),
           "hosts, rounds, lines not understood")


def test_selftest_writes_its_report_in_one_piece(tmp_path):
    """Seen from outside: the report and its line end arrive in a single write."""
    selftest = ROOT / "tools" / "fs_lock_selftest.py"
    trace = subprocess.run(
        [sys.executable, "-c",
         "import json, runpy, sys\n"
         "writes = []\n"
         "class Out:\n"
         "    def write(self, text): writes.append(text); return len(text)\n"
         "    def flush(self): pass\n"
         "sys.stdout = Out()\n"
         "sys.argv = [sys.argv[1], sys.argv[2], '2']\n"
         "try:\n"
         "    runpy.run_path(sys.argv[0], run_name='__main__')\n"
         "except SystemExit:\n"
         "    pass\n"
         "sys.stderr.write(json.dumps(writes))\n", str(selftest), str(tmp_path / "run")],
        capture_output=True, text=True, timeout=60)
    writes = json.loads(trace.stderr)
    expect(len(writes), 1, f"writes to standard output ({writes})")
    assert writes[0].endswith("other_host_handoffs=0\n") and " rounds=2 " in writes[0], writes


def test_report_is_read_behind_a_label_from_the_launcher(tool, state, launcher):
    labelled = launcher(SRUN.replace('"${command[@]}" &', '"${command[@]}" | sed "s/^/$((node - 1)): /" &'))
    found = tool.measure(state / "run", nodes=2, tasks_per_node=2, rounds=3, timeout=60, launcher=labelled)
    expect((len(found["tasks"]), found["hosts"], found["rounds"], found["other_output"]),
           (4, ["node-1", "node-2"], 12, []), "tasks, hosts, rounds, lines not understood")


# ------------------------------------------------ what must never cost the job


def test_single_node_has_nothing_to_compare(state):
    result = preflight(state, "--nodes", 1)
    expect((result.returncode, (state / "fs_check.json").exists()), (0, False), "exit status, record written")
    assert "one node" in result.stdout, result.stdout


def test_missing_launcher_is_inconclusive(state):
    result = preflight(state, "--nodes", 2, "--launcher", "no-such-launcher", "--mode", "strict")
    expect(result.returncode, 0, "exit status")
    assert "inconclusive" in result.stdout and "Nothing was changed" in result.stdout, result.stdout
    expect(record(state)["verdict"], "inconclusive", "verdict on record")


def test_step_that_cannot_start_is_inconclusive(state, launcher):
    refusing = launcher("#!/bin/bash\necho 'srun: error: Unable to create step' >&2\nexit 1\n")
    result = preflight(state, "--nodes", 2, "--launcher", refusing, "--mode", "strict")
    expect(result.returncode, 0, "exit status")
    assert "inconclusive: 0 of 4 tasks reported; last output: srun: error: Unable to create step" in result.stdout, result.stdout


def test_step_that_hangs_is_given_up_on(state, launcher):
    hanging = launcher("#!/bin/bash\nsleep 300 &\nwait\n")
    started = time.monotonic()
    result = preflight(state, "--nodes", 2, "--launcher", hanging, "--timeout", 1, "--mode", "strict")
    expect(result.returncode, 0, "exit status")
    assert "inconclusive: the check did not finish in time" in result.stdout, result.stdout
    expect(time.monotonic() - started < 20, True, "the step and what it started were ended")
    expect(sorted(path.name for path in state.iterdir()), ["fs_check.json"], "what the check left in the state directory")


# scancel reaches the check as SIGTERM: the step is ended and the scratch directory removed.
def test_cancelled_check_ends_its_step_and_leaves_nothing(state, launcher, tmp_path):
    hanging = launcher('#!/bin/bash\nsleep 300 &\necho $! > "$(dirname "$0")/child"\nwait\n')
    check = subprocess.Popen([sys.executable, str(PREFLIGHT), "--state-dir", str(state), "--nodes", "2",
                              "--launcher", hanging], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    child = tmp_path / "bin" / "child"

    def running(pid):                 # a process that has ended can stay listed until it is collected
        try:
            return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
        except OSError:
            return False

    def wait_until(condition):
        deadline = time.monotonic() + 30
        while not condition() and time.monotonic() < deadline:
            time.sleep(0.05)
        return condition()

    try:
        expect(wait_until(lambda: child.exists() and child.read_text().strip() != ""), True, "the step started")
        pid = int(child.read_text())
        expect(list((state / ".fs_preflight").iterdir()) != [], True, "a scratch directory exists during the check")
        check.send_signal(signal.SIGTERM)
        out = check.communicate(timeout=60)[0]
    finally:
        if check.poll() is None:
            check.kill()
    expect(check.returncode, 143, f"exit status of the cancelled check ({out})")
    expect(wait_until(lambda: not running(pid)), True, "what the step had started was ended")
    expect([path.name for path in state.iterdir()], [], "what the cancelled check left in the state directory")


def test_fault_in_the_check_does_not_stop_the_job(tool, state, monkeypatch, capsys):
    def explode(*_arguments, **_options):
        raise RuntimeError("unforeseen")

    monkeypatch.setattr(tool, "measure", explode)
    monkeypatch.setattr(tool.shutil, "which", lambda _name: "/usr/bin/srun")
    expect(tool.main(["--state-dir", str(state), "--nodes", "2", "--mode", "strict"]), 0, "exit status")
    assert "could not run (RuntimeError: unforeseen)" in capsys.readouterr().out
    expect([path.name for path in state.iterdir()], [], "what the check left in the state directory")


def test_state_directory_that_does_not_exist(tmp_path):
    result = preflight(tmp_path / "nowhere", "--nodes", 2)
    expect(result.returncode, 0, "exit status")
    assert "is not a directory" in result.stdout, result.stdout
    expect((tmp_path / "nowhere").exists(), False, "the directory was created")


# ----------------------------------------------------- reading a measurement


def measurement(**changes):
    """Four tasks on two hosts, 100 rounds each, nothing wrong."""
    tasks = [{"host": f"node-{1 + n // 2}", "pid": str(100 + n), "rounds": 100, "overlaps": 0, "stale": 0,
              "longest": 0, "errors": 0, "back": 0, "handoffs": 50} for n in range(4)]
    found = {"tasks": tasks, "expected_tasks": 4, "timed_out": False, "exit": 0, "seconds": 5.0, "other_output": [],
             "hosts": ["node-1", "node-2"], "rounds": 400, "overlaps": 0, "stale": 0, "errors": 0, "back": 0,
             "handoffs": 200, "longest_ms": 0}
    found.update(changes)
    return found


def totals(ledger=400, counter=400, busy=0, behind_ms=0.0):
    return ledger, busy, counter, behind_ms


@pytest.mark.parametrize("changes, left, verdict, mentions", [
    ({}, totals(), "clean", ""),
    ({"handoffs": 19}, totals(), "inconclusive", "passed between hosts only 19 time(s) in 400 rounds"),
    ({"hosts": ["node-1"]}, totals(), "inconclusive", "every task ran on one host (node-1)"),
    ({"timed_out": True}, totals(), "inconclusive", "did not finish in time"),
    ({"expected_tasks": 6, "other_output": ["slurmstepd: error: x"]}, totals(), "inconclusive",
     "4 of 6 tasks reported; last output: slurmstepd: error: x"),
    # A task that died inside the lock looks like a second holder to the next one.
    ({"expected_tasks": 5, "overlaps": 1, "stale": 2}, totals(), "inconclusive",
     "4 of 5 tasks reported (those that did counted 1 overlap(s) and 2 stale read(s))"),
    ({"overlaps": 3}, totals(), "broken", "held by two tasks at once 3 time(s)"),
    ({"back": 1}, totals(), "broken", "went backwards 1 time(s)"),
    ({}, totals(371, 371), "broken", "updates were lost: 400 made, 371 on record"),
    ({}, totals(busy=1), "broken", "the reference still reads as held after every task had finished"),
    # What this host cannot count is not a lost update.
    ({}, totals(None, None), "inconclusive", "could not read the reference that the tasks wrote, so their 400 updates"),
    ({}, totals(412, 412), "inconclusive", "412 updates are on record where the tasks reported 400"),
    ({"overlaps": 2}, totals(None, None), "broken", "held by two tasks at once 2 time(s)"),
    ({"back": 1}, totals(412, 412), "broken", "went backwards 1 time(s)"),
    ({}, totals(counter=None), "stale", "after the run this host could not read the replaced file"),
    ({"stale": 23, "longest_ms": 940}, totals(), "stale", "23 of 400 lock holders read a replaced file as it was"),
    ({"stale": 2, "longest_ms": 300, "handoffs": 4}, totals(), "stale", "longest 300 ms"),
    ({"errors": 5}, totals(), "stale", "5 reads of the replaced file failed"),
    ({}, totals(counter=399, behind_ms=640.0), "stale",
     "after the run this host read the replaced file as 399 where 400 had been written (for 640 ms)"),
    ({"overlaps": 1, "stale": 9}, totals(), "broken", "held by two tasks at once"),
])
def test_verdict_of_a_measurement(tool, changes, left, verdict, mentions):
    seen, reasons = tool.assess(measurement(**changes), left)
    expect(seen, verdict, f"verdict ({reasons})")
    assert mentions in "; ".join(reasons), reasons


def test_fewer_handoffs_are_enough_for_a_short_run(tool):
    short = measurement(rounds=40, handoffs=4)
    expect(tool.assess(short, totals(40, 40), least_handoffs=3)[0], "clean", "verdict of the short run with the pause")
    expect(tool.assess(short, totals(40, 40))[0], "inconclusive", "verdict by the default of five handoffs")


@pytest.mark.parametrize("longest_ms, cache_ms, at_least, expected", [
    (0, None, 0, 1.0),          # never less than a second
    (940, None, 0, 1.41),       # half as long again as the longest stale read
    (200, 1000, 0, 1.5),        # ... and as the mount's name cache
    (3000, 1000, 0, 4.5),       # 3000: the file had not caught up when the task stopped waiting
    (9000, None, 0, 10.0),      # never more than ten seconds
    (200, None, 2.5, 2.5),      # not below a pause already stored
])
def test_pause_is_chosen_from_what_was_measured(tool, longest_ms, cache_ms, at_least, expected):
    expect(tool.choose_pause(longest_ms, cache_ms, at_least), expected, "seconds")


def leave(directory, ledger, counter):
    """What a run of the self-test leaves in its directory."""
    directory.mkdir()
    (directory / "ledger").write_text("%012d 0 node-1:1" % ledger)
    (directory / "counter.json").write_text(json.dumps({"gen": counter}))


def test_file_that_is_behind_after_the_run_is_followed(tool, tmp_path):
    leave(tmp_path / "run", ledger=12, counter=11)
    threading.Timer(0.3, (tmp_path / "run" / "counter.json").write_text, [json.dumps({"gen": 12})]).start()
    ledger, busy, first, behind_ms = tool.read_totals(tmp_path / "run", 12)
    expect((ledger, busy, first), (12, 0, 11), "ledger, busy, counter as first read")
    expect(250 <= behind_ms < 2000, True, f"ms until the file caught up ({behind_ms})")


def test_file_that_never_catches_up_is_followed_for_a_while_only(tool, tmp_path, monkeypatch):
    monkeypatch.setattr(tool, "FOLLOW_SEC", 0.2)
    leave(tmp_path / "run", ledger=12, counter=11)
    ledger, _busy, first, behind_ms = tool.read_totals(tmp_path / "run", 12)
    expect((ledger, first, 200 <= behind_ms < 1500), (12, 11, True), f"ledger, counter, followed about 200 ms ({behind_ms})")
    # Lost updates are not a file that is behind: nothing to follow.
    started = time.monotonic()
    expect(tool.read_totals(tmp_path / "run", 14)[:3], (12, 0, 11), "ledger, busy, counter when updates are missing")
    expect(time.monotonic() - started < 0.15, True, "returned at once")


def test_run_that_left_nothing(tool, tmp_path):
    expect(tool.read_totals(tmp_path / "nothing", 12), (None, 0, None, 0.0), "totals of a directory that is not there")


def test_final_read_with_a_pause_waits_as_a_lock_holder_would(tool, tmp_path, monkeypatch):
    leave(tmp_path / "run", ledger=12, counter=12)
    waits = []
    monkeypatch.setattr(tool.time, "sleep", waits.append)
    tool.read_totals(tmp_path / "run", 12, settle=1.5)
    expect(waits, [1.5], "waits before reading")


MOUNTS = """\
sysfs /sys sysfs rw,nosuid 0 0
/dev/sda1 / ext4 rw,relatime 0 0
default /scratch wekafs rw,relatime,writecache,inode_bits=auto,readahead_kb=32768,dentry_max_age_positive=1000,dentry_max_age_negative=0,container_name=client 0 0
tmpfs /scratch/tmp tmpfs rw 0 0
nfs:/export /with\\040space nfs4 rw,dentry_max_age_positive=250 0 0
overlay /scratch2 overlay rw,xdentry_max_age_positive=7 0 0
"""


@pytest.mark.parametrize("path, point, kind, cache_ms", [
    ("/scratch/project/HPC-CARLA/collection_state", "/scratch", "wekafs", 1000),
    ("/scratch", "/scratch", "wekafs", 1000),
    ("/scratch/tmp/x", "/scratch/tmp", "tmpfs", None),
    ("/scratch2/state", "/scratch2", "overlay", None),
    ("/scratchy", "/", "ext4", None),
    ("/with space/state", "/with space", "nfs4", 250),
])
def test_mount_and_name_cache_of_the_state_directory(tool, path, point, kind, cache_ms):
    mount = tool.mount_of(path, MOUNTS)
    expect(mount[:2], (point, kind), f"mount that holds {path}")
    expect(tool.name_cache_ms(mount), cache_ms, "name cache of that mount in ms")


def test_mount_lookup_without_a_table(tool):
    expect(tool.mount_of("/anything", ""), None, "mount found in an empty table")
    expect(tool.name_cache_ms(None), None, "name cache without a mount")


# ------------------------------------------ acting on stale reads (fed in)


@pytest.fixture
def staged(tool, state, monkeypatch, capsys):
    """Run the check on prepared measurements: the first run's, then the paused run's."""
    monkeypatch.setattr(tool.shutil, "which", lambda _name: "/usr/bin/srun")
    monkeypatch.setattr(tool, "mount_of", lambda _path: ("/scratch", "wekafs", "rw,dentry_max_age_positive=1000"))
    monkeypatch.delenv("STATE_FS_SETTLE_SEC", raising=False)
    calls = []

    def run(*runs, mode="on", nodes=2):
        queue = list(runs)

        def measure(directory, nodes, tasks_per_node, rounds, timeout, launcher="srun", settle=None, timed=5,
                    no_lock=False, seconds=None, allocation=None):
            calls.append({"nodes": nodes, "rounds": rounds, "settle": settle, "timeout": timeout, "timed": timed})
            return queue[0][0]

        def read_totals(directory, expected, settle=0.0):
            calls[-1]["final_read_after"] = settle
            return queue.pop(0)[1]

        monkeypatch.setattr(tool, "measure", measure)
        monkeypatch.setattr(tool, "read_totals", read_totals)
        status = tool.main(["--state-dir", str(state), "--nodes", str(nodes), "--mode", mode])
        return SimpleNamespace(status=status, out=capsys.readouterr().out, calls=calls)

    return run


STALE = (measurement(stale=23, longest_ms=940), totals())
CLEAN_SHORT = (measurement(rounds=40, handoffs=17), totals(40, 40))
STILL_STALE = (measurement(rounds=40, handoffs=17, stale=2, longest_ms=3000), totals(40, 40))


def test_stale_reads_store_a_pause_that_a_second_run_confirms(staged, state):
    done = staged(STALE, CLEAN_SHORT, mode="strict")
    expect(done.status, 0, f"exit status ({done.out})")
    expect(done.calls,
           [{"nodes": 2, "rounds": 100, "settle": None, "timeout": 180.0, "timed": 5, "final_read_after": 0.0},
            {"nodes": 2, "rounds": 10, "settle": 1.5, "timeout": 180.0, "timed": 5, "final_read_after": 1.5}],
           "the two runs")
    stored = json.loads((state / "fs_settle.json").read_text())
    expect((stored["settle_sec"], stored["confirmed"], stored["stale_reads"], stored["longest_stale_ms"]),
           (1.5, True, 23, 940), "what was stored")
    for expected in ("STALE READS: 23 of 400 lock holders", "trying a pause of 1.5 s", "stale reads: 0",
                     "every scheduler process now waits 1.5 s", "the pause removed the stale reads"):
        assert expected in done.out, done.out
    seen = record(state)
    expect((seen["verdict"], seen["run_with_pause"]["verdict"], seen["run_with_pause"]["pause_sec"]),
           ("stale", "clean", 1.5), "what was recorded")
    assert "a pause of 1.5 s removed them" in seen["reasons"], seen["reasons"]


def test_recorded_lock_failure_is_kept_for_status(staged, state):
    done = staged((measurement(overlaps=2), totals(398, 398)))
    expect(done.status, 0, f"exit status ({done.out})")
    seen = record(state)
    expect((seen["verdict"], len(seen["reasons"])), ("broken", 2), "verdict and number of reasons on record")
    expect((state / "fs_settle.json").exists(), False, "a pause was stored for a lock that does not exclude")


@pytest.mark.parametrize("mode, status", [("on", 0), ("strict", 78)])
def test_pause_that_does_not_help_is_said_and_stops_only_a_strict_job(staged, state, mode, status):
    done = staged(STALE, STILL_STALE, mode=mode)
    expect(done.status, status, f"exit status ({done.out})")
    expect(json.loads((state / "fs_settle.json").read_text())["confirmed"], False, "pause stored as confirmed")
    assert "WARNING: the second run does not show that the pause is enough (stale:" in done.out, done.out
    assert "do not answer name lookups from a cache" in done.out, done.out


def test_second_run_that_says_nothing_leaves_the_pause_unconfirmed(staged, state):
    done = staged(STALE, (measurement(rounds=40, handoffs=1), totals(40, 40)), mode="strict")
    expect(done.status, 0, f"exit status ({done.out})")
    expect(json.loads((state / "fs_settle.json").read_text())["confirmed"], False, "pause stored as confirmed")
    assert "does not show that the pause is enough (inconclusive:" in done.out, done.out


def test_stale_read_seen_only_after_the_run_counts(staged, state):
    done = staged((measurement(), totals(counter=399, behind_ms=820.0)), CLEAN_SHORT)
    stored = json.loads((state / "fs_settle.json").read_text())
    expect((stored["settle_sec"], stored["longest_stale_ms"], stored["confirmed"]), (1.5, 820, True), "what was stored")
    assert "after the run this host read the replaced file as 399" in done.out, done.out


def test_longer_pause_from_an_earlier_check_is_not_shortened(staged, state):
    (state / "fs_settle.json").write_text(json.dumps({"settle_sec": 4.0}))
    done = staged(STALE, CLEAN_SHORT)
    expect(done.calls[1]["settle"], 4.0, "pause tried")
    expect(json.loads((state / "fs_settle.json").read_text())["settle_sec"], 4.0, "pause stored")


def test_clean_run_keeps_a_pause_stored_earlier(staged, state):
    (state / "fs_settle.json").write_text(json.dumps({"settle_sec": 1.5}))
    done = staged((measurement(), totals()))
    expect(done.status, 0, "exit status")
    assert "the pause of 1.5 s" in done.out and "stays in force" in done.out, done.out
    expect(json.loads((state / "fs_settle.json").read_text()), {"settle_sec": 1.5}, "stored pause")


def test_setting_that_overrides_the_stored_pause_is_pointed_out(staged, monkeypatch):
    monkeypatch.setenv("STATE_FS_SETTLE_SEC", "0")
    done = staged(STALE, CLEAN_SHORT)
    assert "STATE_FS_SETTLE_SEC=0 is set and takes precedence" in done.out, done.out


# A strict job that found stale reads started all the same when STATE_FS_SETTLE_SEC=0
# turned the stored pause off: nothing protected its queue.
@pytest.mark.parametrize("mode, setting, status, warned", [
    ("strict", "0", 78, True), ("strict", "1", 78, True), ("strict", "1.5", 0, False), ("strict", "4", 0, False),
    ("strict", "", 0, False), ("strict", "fast", 0, False), ("on", "0", 0, True),
])
def test_the_pause_in_force_decides_for_a_strict_job(staged, state, monkeypatch, mode, setting, status, warned):
    monkeypatch.setenv("STATE_FS_SETTLE_SEC", setting)
    done = staged(STALE, CLEAN_SHORT, mode=mode)
    expect(done.status, status, f"exit status ({done.out})")
    expect(("WARNING: STATE_FS_SETTLE_SEC=" in done.out, "pause_in_force_sec" in record(state)), (warned, warned),
           f"warning and record ({done.out})")
    expect(json.loads((state / "fs_settle.json").read_text())["settle_sec"], 1.5, "pause stored for later jobs")


@pytest.mark.parametrize("mode, status", [("on", 0), ("strict", 78)])
def test_pause_that_cannot_be_stored_is_said(staged, state, mode, status):
    (state / "fs_settle.json").mkdir()            # nothing can be renamed onto a directory
    done = staged(STALE, CLEAN_SHORT, mode=mode)
    expect(done.status, status, "exit status")
    assert "could not be stored" in done.out and "STATE_FS_SETTLE_SEC=1.5" in done.out, done.out


def test_second_run_is_given_the_time_its_pauses_take(staged):
    slow = (measurement(stale=5, longest_ms=3000), totals())
    done = staged(slow, CLEAN_SHORT)
    # 4.5 s in each of 4 tasks: four rounds each take 72 s, and three times that is allowed.
    expect((done.calls[1]["rounds"], done.calls[1]["settle"], done.calls[1]["timeout"]), (4, 4.5, 216.0),
           "rounds, pause and time limit of the second run")
    done = staged((measurement(stale=5, longest_ms=9000), totals()), CLEAN_SHORT)
    expect((done.calls[-1]["rounds"], done.calls[-1]["settle"], done.calls[-1]["timeout"]), (3, 10.0, 360.0),
           "rounds, pause and time limit of the second run with the longest pause")


# A large allocation must not turn the check into a long wait: every task may
# follow fewer stale reads, and the run with the pause uses a few nodes only.
def test_large_allocation_is_measured_whole_and_the_pause_tried_on_a_few_nodes(staged):
    done = staged(STALE, CLEAN_SHORT, nodes=16)
    first, second = done.calls
    expect((first["nodes"], first["timed"], first["timeout"]), (16, 1, 188.0), "nodes, timed stale reads, time limit")
    expect((second["nodes"], second["rounds"], second["settle"], second["timed"]), (4, 5, 1.5, 2),
           "nodes, rounds, pause and timed stale reads of the second run")
    assert "trying a pause of 1.5 s after taking the lock (8 tasks on 4 nodes, 5 rounds each, about 60 s)" in done.out


# --------------------------------------- the scheduler takes the stored pause


@pytest.fixture
def pauses(manager, monkeypatch):
    """The pauses the scheduler takes between its lock and its critical section."""
    import manage_continuous

    monkeypatch.delenv("STATE_FS_SETTLE_SEC", raising=False)

    def take():
        order = []
        with monkeypatch.context() as patch:
            patch.setattr(manage_continuous.time, "sleep", order.append)
            manager._with_lock(lambda: order.append("critical section"))
        expect(order[-1], "critical section", "last step")
        return order[:-1]

    return take


def store(manager, content):
    (manager.state_dir / "fs_settle.json").write_text(content if isinstance(content, str) else json.dumps(content))


def test_scheduler_takes_the_pause_the_check_stored(manager, pauses):
    expect(pauses(), [], "pauses before anything is stored")
    store(manager, {"settle_sec": 1.5, "confirmed": True})     # stored while this process is running
    expect(pauses(), [1.5], "pauses once a pause is stored")
    (manager.state_dir / "fs_settle.json").unlink()
    expect(pauses(), [], "pauses after the file is removed")


@pytest.mark.parametrize("stored, setting, expected", [
    ({"settle_sec": 1.5}, "0", []),              # the setting turns a stored pause off
    ({"settle_sec": 1.5}, "4", [4.0]),           # ... or replaces it
    ({"settle_sec": 1.5}, "soon", [1.5]),        # a setting that is no number is no setting
    ({"settle_sec": 1.5}, "", [1.5]),
    ({"settle_sec": 0}, None, []),
    ({"settle_sec": -2}, None, []),
    ({"settle_sec": "1.5"}, None, [1.5]),
    ({"settle_sec": "soon"}, None, []),
    ({"settle_sec": None}, None, []),
    ({"settle_sec": 1500}, None, [30.0]),        # a value meant as milliseconds
    ({"other": 1}, None, []),
    ("[1.5]", None, []),
    ("not json", None, []),
    ("", None, []),
])
def test_stored_pause_and_the_setting(manager, pauses, monkeypatch, stored, setting, expected):
    store(manager, stored)
    if setting is not None:
        monkeypatch.setenv("STATE_FS_SETTLE_SEC", setting)
    expect(pauses(), expected, f"pauses with {stored!r} stored and STATE_FS_SETTLE_SEC={setting!r}")


def status_output(manager, monkeypatch, capsys):
    import manage_continuous

    monkeypatch.setattr(sys, "argv", ["manage_continuous.py", "status"])
    monkeypatch.setattr(manage_continuous.time, "sleep", lambda _seconds: None)
    manage_continuous.main()
    return capsys.readouterr().out


def test_status_says_what_the_last_check_found(manager, monkeypatch, capsys):
    monkeypatch.delenv("STATE_FS_SETTLE_SEC", raising=False)
    plain = status_output(manager, monkeypatch, capsys)
    assert "shared-filesystem check" not in plain, plain
    check = {"verdict": "clean", "reasons": [], "checked_at": "2026-12-22T10:00:00Z", "slurm_job": "170001", "nodes": 2}
    (manager.state_dir / "fs_check.json").write_text(json.dumps(check))
    expect(status_output(manager, monkeypatch, capsys),
           plain + "\nThe shared-filesystem check of 2026-12-22T10:00:00Z (SLURM job 170001, 2 nodes) found the "
                   "lock exclusive and no stale read.\n", "status after a clean check")
    check.update(verdict="inconclusive", reasons=["0 of 4 tasks reported"])
    (manager.state_dir / "fs_check.json").write_text(json.dumps(check))
    out = status_output(manager, monkeypatch, capsys)
    assert "was inconclusive (0 of 4 tasks reported): whether the filesystem keeps the nodes apart is not known." in out, out
    assert "WARNING" not in out, out
    for unreadable in ("not json", "[]", json.dumps({"verdict": "something else"})):
        (manager.state_dir / "fs_check.json").write_text(unreadable)
        expect(status_output(manager, monkeypatch, capsys), plain, f"status with the record {unreadable!r}")


def test_status_reports_a_lock_that_does_not_exclude(manager, monkeypatch, capsys):
    (manager.state_dir / "fs_check.json").write_text(json.dumps({
        "verdict": "broken", "checked_at": "2026-12-22T10:00:00Z", "slurm_job": "170001",
        "reasons": ["the lock was held by two tasks at once 3 time(s)"]}))
    out = status_output(manager, monkeypatch, capsys)
    assert ("WARNING: The shared-filesystem check of 2026-12-22T10:00:00Z (SLURM job 170001, ? nodes) found that "
            "the filesystem under") in out, out
    assert "does not keep the nodes apart: the lock was held by two tasks at once 3 time(s)." in out, out


@pytest.mark.parametrize("second, warned", [("clean", False), ("stale", True), ("inconclusive", True), (None, True)])
def test_status_reports_stale_reads_and_the_pause_in_force(manager, monkeypatch, capsys, second, warned):
    monkeypatch.delenv("STATE_FS_SETTLE_SEC", raising=False)
    check = {"verdict": "stale", "checked_at": "2026-12-22T10:00:00Z", "slurm_job": "170001",
             "reasons": ["23 of 400 lock holders read a replaced file as it was before the update (longest 940 ms)"]}
    if second:
        check["run_with_pause"] = {"verdict": second}
    (manager.state_dir / "fs_check.json").write_text(json.dumps(check))
    store(manager, {"settle_sec": 1.5})
    out = status_output(manager, monkeypatch, capsys)
    assert "found that a node can read the queue as it was before another node's update: 23 of 400" in out, out
    expect("WARNING: The shared-filesystem check" in out, warned, f"warning in status ({out})")
    assert f"Pause after taking the scheduler lock: 1.5 s ({manager.state_dir / 'fs_settle.json'})." in out, out


def test_status_warns_when_stale_reads_were_found_and_no_pause_is_in_force(manager, monkeypatch, capsys):
    (manager.state_dir / "fs_check.json").write_text(json.dumps({
        "verdict": "stale", "reasons": ["23 of 400 lock holders read a replaced file as it was before the update"],
        "run_with_pause": {"verdict": "clean"}}))
    store(manager, {"settle_sec": 1.5})
    monkeypatch.setenv("STATE_FS_SETTLE_SEC", "0")           # the setting turns the stored pause off
    out = status_output(manager, monkeypatch, capsys)
    assert "WARNING: The shared-filesystem check of an earlier job" in out, out
    assert "No pause is in force after taking the scheduler lock, so queue updates can be lost." in out, out
    monkeypatch.delenv("STATE_FS_SETTLE_SEC")
    (manager.state_dir / "fs_settle.json").unlink()          # ... and so does removing the file
    assert "No pause is in force" in status_output(manager, monkeypatch, capsys)


# `status` runs in another shell than the job, which does not know the job's setting.
def test_status_warns_when_the_job_did_not_wait_long_enough(manager, monkeypatch, capsys):
    monkeypatch.delenv("STATE_FS_SETTLE_SEC", raising=False)
    (manager.state_dir / "fs_check.json").write_text(json.dumps({
        "verdict": "stale", "reasons": ["STATE_FS_SETTLE_SEC=0 overrides the pause of 1.5 s"],
        "run_with_pause": {"verdict": "clean"}, "pause_in_force_sec": 0.0}))
    store(manager, {"settle_sec": 1.5})
    out = status_output(manager, monkeypatch, capsys)
    assert "That job did not wait as long as was found necessary, so queue updates can be lost." in out, out


def test_status_names_the_setting_when_it_decides_the_pause(manager, monkeypatch, capsys):
    store(manager, {"settle_sec": 1.5})
    monkeypatch.setenv("STATE_FS_SETTLE_SEC", "2")
    assert "Pause after taking the scheduler lock: 2 s (STATE_FS_SETTLE_SEC)." in status_output(manager, monkeypatch, capsys)
    monkeypatch.setenv("STATE_FS_SETTLE_SEC", "0")
    assert "Pause after taking" not in status_output(manager, monkeypatch, capsys)


# ------------------------------------------------- the generated job script


@pytest.fixture
def job(tmp_path, monkeypatch, launcher):
    """A generated job script, run with stand-ins: (nodes, check, **environment) -> result."""
    from continuous_cli import ContinuousCLI, SLURMConfig

    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))
    monkeypatch.delenv("FS_PREFLIGHT", raising=False)
    launcher()

    def run(nodes="2", check=None, granted="2", **environment):
        for name, value in environment.items():          # as exported where `start` is typed
            monkeypatch.setenv(name, value)
        cli = ContinuousCLI(tmp_path)
        cli.state_dir.mkdir(exist_ok=True)
        cli.coordinator_script.write_text('echo "${SLURM_NODEID:-0}" >> "$PROJECT_ROOT/started"\n')
        (tmp_path / "tools").mkdir(exist_ok=True)
        if check is None:                                # the real check
            for name in ("fs_preflight.py", "fs_lock_selftest.py"):
                shutil.copy(str(ROOT / "tools" / name), str(tmp_path / "tools" / name))
        else:                                            # a stand-in that only leaves its arguments and a status
            (tmp_path / "tools" / "fs_preflight.py").write_text(
                "import sys\nopen(sys.argv[0] + '.called', 'a').write(' '.join(sys.argv[1:]) + '\\n')\n" + check + "\n")
        configuration = SLURMConfig()
        configuration.nodes, configuration.gpus_per_node = nodes, 1
        script = cli.generate_slurm_script(configuration)
        marker = cli.state_dir / "slurm_jobs" / "101.submitted"
        marker.parent.mkdir(exist_ok=True)
        marker.write_text("")
        # The job's own environment does not carry the setting: only the script can.
        inherited = {name: value for name, value in os.environ.items() if name not in environment}
        result = subprocess.run(
            ["bash", str(script)], capture_output=True, text=True, timeout=120,
            env=dict(inherited, SLURM_NNODES=granted, SLURM_JOB_ID="101", SLURM_GPUS_PER_NODE="1",
                     PATH=str(tmp_path / "bin") + ":" + os.environ["PATH"]),
        )
        called = tmp_path / "tools" / "fs_preflight.py.called"
        started = tmp_path / "started"
        return SimpleNamespace(
            status=result.returncode, out=result.stdout + result.stderr, state=cli.state_dir, marker=marker,
            checks=called.read_text().splitlines() if called.exists() else [],
            coordinators=sorted(started.read_text().split()) if started.exists() else [],
        )

    return run


def test_job_checks_the_filesystem_before_it_starts_the_coordinators(job):
    done = job()
    expect(done.status, 0, f"exit status of the job script ({done.out})")
    assert "[fs-check] OK: the lock was never held twice" in done.out, done.out
    assert done.out.index("[fs-check] OK") < done.out.index("Launching per-node coordinators"), done.out
    expect(done.coordinators, ["0", "1"], "coordinators started")
    expect(json.loads((done.state / "fs_check.json").read_text())["slurm_job"], "101", "job on record")


@pytest.mark.parametrize("setting, mode", [("strict", "strict"), ("STRICT", "strict"), ("Strict", "strict"),
                                           (None, "on"), ("on", "on"), ("sometimes", "sometimes")])
def test_job_hands_the_check_its_state_directory_nodes_and_mode(job, setting, mode):
    done = job(check="sys.exit(0)", **({"FS_PREFLIGHT": setting} if setting else {}))
    expect(done.checks, [f"--state-dir {done.state} --nodes 2 --mode {mode}"], "arguments of the check")
    expect(done.coordinators, ["0", "1"], "coordinators started")


@pytest.mark.parametrize("check, word", [
    ("sys.exit(1)", "a failure of the check"),
    ("raise SystemExit('boom')", "an error message"),
    ("import no_such_module", "a check that cannot be loaded"),
    ("import os, signal; os.kill(os.getpid(), signal.SIGKILL)", "a check that is killed"),
])
def test_only_one_exit_status_of_the_check_stops_the_job(job, check, word):
    done = job(check=check, FS_PREFLIGHT="strict")
    expect((done.status, done.coordinators), (0, ["0", "1"]), f"job status and coordinators started after {word}")


def test_strict_job_stops_before_any_coordinator(job):
    done = job(check="sys.exit(78)", FS_PREFLIGHT="strict")
    expect((done.status, done.coordinators), (78, []), f"job status and coordinators started ({done.out})")
    assert "not starting the coordinators" in done.out, done.out
    expect(done.marker.exists(), False, "the job is still on record as submitted")


@pytest.mark.parametrize("setting", ["off", "0", "no", "false", "OFF", "False"])
def test_check_can_be_switched_off(job, setting):
    done = job(check="sys.exit(78)", FS_PREFLIGHT=setting)
    expect((done.status, done.checks, done.coordinators), (0, [], ["0", "1"]), "job status, checks run, coordinators")
    assert f"Shared-filesystem check skipped (FS_PREFLIGHT={setting})" in done.out, done.out


def test_single_node_job_has_no_check(job):
    done = job(nodes="1", granted="1", check="sys.exit(78)")
    expect((done.status, done.checks), (0, []), f"job status and checks run ({done.out})")


def test_job_granted_one_node_of_a_range_skips_the_comparison(job):
    done = job(nodes="1-2", granted="1")
    expect(done.status, 0, f"exit status of the job script ({done.out})")
    assert "[fs-check] one node: nothing to compare" in done.out, done.out
    expect(done.coordinators, ["0"], "coordinators started")
