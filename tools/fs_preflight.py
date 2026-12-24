#!/usr/bin/env python3
"""Shared-filesystem check at the start of a multi-node job.

Every node of a run takes one flock in the state directory, reads the queue by
name and replaces it by rename (manage_continuous.py: _with_lock). Whether the
filesystem keeps the NODES apart that way can only be measured from two of them
at once, and a multi-node allocation is the one place that always has two. The
generated job script runs this before it starts the coordinators:

    python3 tools/fs_preflight.py --state-dir "$STATE_DIR" --nodes "$NUM_NODES"

It starts tools/fs_lock_selftest.py on every node (one srun step shaped like the
coordinators' own), in a scratch directory inside the state directory so that
the same filesystem is measured, and acts on what the tasks report:

  clean         the lock passed between the hosts often enough, was never held
                twice, and every holder read the file the one before it had put
                in place. Nothing changes.
  stale         a node read a replaced file as it was before another node's
                update. A pause after taking the lock is chosen from how long
                that lasted, tried in a second short run, and stored in
                <state>/fs_settle.json. Every scheduler process reads that file
                when it takes the lock (unless STATE_FS_SETTLE_SEC is set), on
                every node and on the login node.
  broken        the lock was held by two tasks at once, the in-place reference
                went backwards, or updates were lost: a lock held on one node
                does not exclude the others here, or a node does not read what
                another has just written. Reported; the job goes on, and the
                scheduler stops itself if it sees two holders of its lock.
  inconclusive  the check could not run, did not finish, or the lock hardly
                passed between hosts. Nothing changes.

Exit status 0, whatever happened, so that a fault in this check cannot cost an
allocation. Only --mode strict (FS_PREFLIGHT=strict) returns 78: for 'broken',
for stale reads that the pause did not remove, and for a pause that could not
be stored or is not in force because STATE_FS_SETTLE_SEC asks for a shorter one.
FS_PREFLIGHT=off skips the check. The result is kept in <state>/fs_check.json
and shown by `status`.

By hand, inside any allocation of two or more nodes (salloc, or a job step):

    python3 tools/fs_preflight.py --state-dir collection_state --nodes 2

--no-lock is the negative control: the tasks skip the lock, the verdict must be
'broken', and nothing is stored. Standard library only, Python 3.6+.
"""
import argparse
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

try:
    from . import fs_lock_selftest as selftest
except ImportError:  # direct script invocation
    import fs_lock_selftest as selftest

STRICT_FAILURE = 78
# Values of --mode / FS_PREFLIGHT. The job script handles the ones that skip the
# check; here everything but "strict" reports and lets the job go on.
KNOWN_MODES = ("on", "strict", "off", "no", "false", "0", "yes", "true", "1", "warn")
FOLLOW_SEC = 3.0     # how long this host follows a replaced file that it reads out of date
CONFIRM_NODES = 4    # the second run, with the pause, uses at most this many nodes
# A task's report. Not tied to a line of its own: srun can put a label before
# it, and reports that share a pipe can arrive on one line.
TASK_LINE = re.compile(
    r"(?P<host>[A-Za-z0-9._-]+):(?P<pid>\d+)\s+rounds=(?P<rounds>\d+) flock_overlaps=(?P<overlaps>\d+) "
    r"stale_reads=(?P<stale>\d+) longest_stale_ms=(?P<longest>\d+) read_errors=(?P<errors>\d+)(?:\(\w+\))? "
    r"ledger_went_back=(?P<back>\d+) other_host_handoffs=(?P<handoffs>\d+)")
# One step task per node, as the coordinators are started; the tasks of a node
# are its children. The settings travel as arguments, which reach the other
# nodes whatever the site does with the environment: $1 self-test, $2 directory,
# $3 tasks on this node, $4 rounds, $5 pause, $6 stale reads to time, $7 "1" to skip the lock,
# $8 seconds after which a task starts no new round. "0" stands for "none":
# no argument is empty, so nothing depends on how a launcher hands those on.
NODE_SCRIPT = ('for i in $(seq "$3"); do FS_SELFTEST_SETTLE_SEC="$5" FS_SELFTEST_TIMED="$6" '
               'FS_SELFTEST_NO_LOCK="$7" FS_SELFTEST_MAX_SEC="$8" python3 "$1" "$2" "$4" & done; wait')


def say(message):
    print("[fs-check] " + message, flush=True)


def mount_of(path, mounts_text=None):
    """(mount point, filesystem type, options) of the mount that holds path, or None."""
    if mounts_text is None:
        try:
            mounts_text = Path("/proc/mounts").read_text()
        except OSError:
            return None
    real, best = os.path.realpath(str(path)), None
    for line in mounts_text.splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        point = re.sub(r"\\([0-7]{3})", lambda found: chr(int(found.group(1), 8)), parts[1])
        if real == point or real.startswith(point.rstrip("/") + "/"):
            if best is None or len(point) >= len(best[0]):      # the last mount on a point is the visible one
                best = (point, parts[2], parts[3])
    return best


def name_cache_ms(mount):
    """How long the mount lets a client answer a name lookup from its cache, if it says."""
    found = re.search(r"(?:^|,)dentry_max_age_positive=(\d+)(?:,|$)", mount[2]) if mount else None
    return int(found.group(1)) if found else None


def stop(step):
    """End the launcher and what it started on this host. Returns the output read on the way."""
    for signum, patience in ((signal.SIGTERM, 15), (signal.SIGKILL, 15)):
        try:
            os.killpg(step.pid, signum)
        except OSError:
            pass
        try:
            return step.communicate(timeout=patience)[0] or ""
        except subprocess.TimeoutExpired:
            pass
    return ""


def measure(directory, nodes, tasks_per_node, rounds, timeout, launcher="srun", settle=None, timed=5,
            no_lock=False, seconds=None, allocation=None):
    """Run the self-test in `directory` on `nodes` nodes. Returns what the tasks reported.

    `timed`: how many of a task's stale reads are followed until the file
    catches up (the task holds the lock meanwhile; none in a control run).
    `seconds`: a task starts no new round after that long, so a slow filesystem
    gives a shorter measurement and not a longer wait. `timeout` ends the step.
    `allocation`: how many nodes the job has, when that can be more than `nodes`.
    """
    directory = os.path.abspath(str(directory))
    os.makedirs(directory)            # here, before any node looks the name up
    # The step that starts the coordinators has this shape. On a part of the
    # allocation the number of step tasks is said too, in case the job carries one.
    step_shape = ["--nodes=%d" % nodes, "--ntasks-per-node=1"]
    if allocation and nodes < allocation:
        step_shape.insert(1, "--ntasks=%d" % nodes)
    command = [launcher] + step_shape + [
        "bash", "-c", NODE_SCRIPT, "fs-check",
        os.path.abspath(selftest.__file__), directory, str(tasks_per_node), str(rounds),
        "%g" % settle if settle else "0", str(0 if no_lock else timed), "1" if no_lock else "0",
        "%g" % seconds if seconds else "0"]
    started = time.time()
    # A session of its own, so that the whole group can be ended after a time-out.
    step = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            universal_newlines=True, errors="replace", start_new_session=True)
    timed_out, output = False, ""
    try:
        try:
            output = step.communicate(timeout=timeout)[0] or ""
        except subprocess.TimeoutExpired:
            timed_out, output = True, stop(step)
    finally:
        if step.poll() is None:       # interrupted: leave nothing running
            stop(step)
    tasks = [found.groupdict() for found in TASK_LINE.finditer(output)]
    for task in tasks:
        for key in ("rounds", "overlaps", "stale", "longest", "errors", "back", "handoffs"):
            task[key] = int(task[key])
    other = [line.strip() for line in output.splitlines() if line.strip() and not TASK_LINE.search(line)]
    return {
        "tasks": tasks, "expected_tasks": nodes * tasks_per_node, "timed_out": timed_out,
        "exit": step.returncode, "seconds": round(time.time() - started, 1), "other_output": other[-10:],
        "hosts": sorted({task["host"] for task in tasks}),
        "rounds": sum(task["rounds"] for task in tasks),
        "overlaps": sum(task["overlaps"] for task in tasks),
        "stale": sum(task["stale"] for task in tasks),
        "errors": sum(task["errors"] for task in tasks),
        "back": sum(task["back"] for task in tasks),
        "handoffs": sum(task["handoffs"] for task in tasks),
        "longest_ms": max([task["longest"] for task in tasks] or [0]),
    }


def read_totals(directory, expected, settle=0.0):
    """What a run left behind, as this host reads it.

    Returns (ledger count, busy flag, counter.json count as first read, ms that
    file stayed behind). The ledger is rewritten in place and is the reference;
    counter.json is replaced by rename and opened by name, as the queue is.
    `settle`: wait that long first, as a lock holder with the pause would.
    """
    if settle:
        time.sleep(settle)
    directory = str(directory)
    try:
        descriptor = os.open(os.path.join(directory, "ledger"), os.O_RDONLY)
        try:
            ledger, busy, _ = selftest.read_ledger(descriptor)
        finally:
            os.close(descriptor)
    except (OSError, ValueError):
        return None, 0, None, 0.0
    path = os.path.join(directory, "counter.json")
    first = seen = selftest.read_counter(path)[0]
    started = time.time()
    if ledger == expected:            # every update is on record: see how long the name stays behind
        while seen != expected and time.time() - started < FOLLOW_SEC:
            time.sleep(0.05)
            seen = selftest.read_counter(path)[0]
    return ledger, busy, first, ((time.time() - started) * 1000.0 if first != expected else 0.0)


def assess(found, totals, least_handoffs=None):
    """(verdict, reasons) for one run: 'broken', 'stale', 'inconclusive' or 'clean'."""
    ledger, busy, counter, behind_ms = totals
    if least_handoffs is None:
        least_handoffs = max(5, found["rounds"] // 20)
    # A task that died inside the lock leaves the next one a false overlap, so
    # nothing is concluded from a run in which not every task reported.
    if found["timed_out"] or len(found["tasks"]) != found["expected_tasks"]:
        reason = ("the check did not finish in time (%s s)" % found["seconds"] if found["timed_out"]
                  else "%d of %d tasks reported" % (len(found["tasks"]), found["expected_tasks"]))
        if found["overlaps"] or found["stale"]:
            reason += " (those that did counted %d overlap(s) and %d stale read(s))" % (found["overlaps"], found["stale"])
        if found["other_output"]:
            reason += "; last output: " + " | ".join(found["other_output"][-3:])
        return "inconclusive", [reason]
    problems, unknown = [], None
    if found["overlaps"]:
        problems.append("the lock was held by two tasks at once %d time(s)" % found["overlaps"])
    if found["back"]:
        problems.append("the reference that is rewritten in place went backwards %d time(s)" % found["back"])
    if ledger is None:
        unknown = ("this host could not read the reference that the tasks wrote, so their %d updates "
                   "could not be counted" % found["rounds"])
    elif ledger < found["rounds"]:
        problems.append("updates were lost: %d made, %d on record" % (found["rounds"], ledger))
    elif ledger > found["rounds"]:        # lost updates lower the count: this is a measurement that does not add up
        unknown = "%d updates are on record where the tasks reported %d" % (ledger, found["rounds"])
    elif busy:
        problems.append("the reference still reads as held after every task had finished")
    if problems:
        return "broken", problems
    if unknown:
        return "inconclusive", [unknown]
    reasons = []
    if found["stale"]:
        reasons.append("%d of %d lock holders read a replaced file as it was before the update (longest %d ms)"
                       % (found["stale"], found["rounds"], found["longest_ms"]))
    if found["errors"]:
        reasons.append("%d reads of the replaced file failed" % found["errors"])
    if counter is None:
        reasons.append("after the run this host could not read the replaced file")
    elif counter != found["rounds"]:
        reasons.append("after the run this host read the replaced file as %d where %d had been written (for %d ms)"
                       % (counter, found["rounds"], behind_ms))
    if reasons:
        return "stale", reasons
    if len(found["hosts"]) < 2:
        return "inconclusive", ["every task ran on one host (%s)" % ", ".join(found["hosts"])]
    if found["handoffs"] < least_handoffs:
        return "inconclusive", ["the lock passed between hosts only %d time(s) in %d rounds"
                                % (found["handoffs"], found["rounds"])]
    return "clean", []


def choose_pause(longest_ms, cache_ms, at_least=0.0):
    """Seconds to wait after taking the lock: half as long again as the longest
    stale read seen and as the mount's name cache, between 1 and 10 s."""
    wanted = max(1.0, 1.5 * (longest_ms or 0) / 1000.0, 1.5 * (cache_ms or 0) / 1000.0, at_least or 0.0)
    return round(min(10.0, wanted), 2)


def stored_pause(state_dir):
    try:
        value = float(json.loads((Path(state_dir) / "fs_settle.json").read_text())["settle_sec"])
    except (OSError, ValueError, TypeError, KeyError):
        return 0.0
    return value if value > 0 else 0.0


def pause_set_by_hand():
    """Seconds that STATE_FS_SETTLE_SEC asks for, None if it holds no number.

    The scheduler reads it the same way (manage_continuous.py: _settle_setting).
    """
    try:
        return max(0.0, float(os.environ.get("STATE_FS_SETTLE_SEC", "")))
    except ValueError:
        return None


def write_json(path, data):
    temporary = "%s.%d.tmp" % (path, os.getpid())
    with open(temporary, "w") as handle:
        json.dump(data, handle, indent=2)
        handle.flush()
        try:
            os.fsync(handle.fileno())
        except OSError:
            pass
    os.replace(temporary, str(path))


def describe(found):
    return ("%d tasks on %d host(s) took the lock %d times in %s s; it passed between hosts %d times"
            % (len(found["tasks"]), len(found["hosts"]), found["rounds"], found["seconds"], found["handoffs"]))


def check(args):
    state = Path(os.path.abspath(args.state_dir))
    mode = (args.mode or "on").strip().lower()
    strict = mode == "strict"
    job = os.environ.get("SLURM_JOB_ID") or "nojob"
    record = {"checked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "slurm_job": job,
              "nodes": args.nodes, "verdict": "inconclusive", "reasons": []}

    def conclude(verdict, reasons, status=0):
        record.update(verdict=verdict, reasons=reasons)
        if not args.no_lock:
            try:
                write_json(state / "fs_check.json", record)
            except OSError as problem:
                say("could not write %s: %s" % (state / "fs_check.json", problem))
        return status

    if args.nodes < 2:
        say("one node: nothing to compare. The check needs an allocation of two or more nodes.")
        return 0
    if not state.is_dir():
        say("inconclusive: %s is not a directory. Nothing was changed." % state)
        return 0
    if shutil.which(args.launcher) is None:
        say("inconclusive: %s was not found, so no task could be started on the other nodes. "
            "Nothing was changed." % args.launcher)
        return conclude("inconclusive", ["%s not found" % args.launcher])

    if mode not in KNOWN_MODES:
        say("NOTE: FS_PREFLIGHT=%s is not a setting of this check (on, strict, off): it runs and only reports."
            % args.mode)
    mount = mount_of(state)
    cache_ms = name_cache_ms(mount)
    record["mount"] = {"point": mount[0], "type": mount[1], "options": mount[2]} if mount else None
    say("checking from %d nodes that the filesystem under %s keeps them apart, before any worker starts "
        "(FS_PREFLIGHT=off skips this)" % (args.nodes, state))
    if mount:
        say("it is on %s (%s)" % (mount[0], mount[1])
            + ("; its clients may answer a name lookup from a cache for %d ms (dentry_max_age_positive)" % cache_ms
               if cache_ms else ""))
    if args.no_lock:
        say("NEGATIVE CONTROL (--no-lock): the tasks skip the lock, the verdict must be 'broken', nothing is stored.")

    scratch = state / ".fs_preflight" / ("%s-%d-%d" % (job, int(time.time()), os.getpid()))
    try:
        scratch.mkdir(parents=True)
        # A task that follows a stale read holds the lock for up to 3 s: about twenty of those in
        # all, however many tasks there are, and a time limit that leaves room for them.
        tasks = args.nodes * args.tasks_per_node
        timed = max(1, 20 // tasks)
        found = measure(scratch / "plain", args.nodes, args.tasks_per_node, args.rounds,
                        args.timeout or max(180.0, args.seconds + 4.0 * tasks + 30.0), args.launcher,
                        timed=timed, no_lock=args.no_lock, seconds=args.seconds)
        totals = read_totals(scratch / "plain", found["rounds"])
        verdict, reasons = assess(found, totals)
        record["run"] = found
        say(describe(found))

        if verdict == "inconclusive":
            say("inconclusive: %s. Nothing was changed." % "; ".join(reasons))
            return conclude(verdict, reasons)
        if verdict == "broken":
            say("WARNING: THIS FILESYSTEM DOES NOT KEEP THE NODES APART.")
            for reason in reasons:
                say("  " + reason)
            say("  Either a lock held on one node does not exclude the others, or a node does not read "
                "what another has just written. Queue updates can be lost and jobs can run twice. Put "
                "the state directory on a filesystem that passes this check, or run on one node.")
            if strict:
                say("  FS_PREFLIGHT=strict: stopping here.")
                return conclude(verdict, reasons, STRICT_FAILURE)
            say("  The run goes on (FS_PREFLIGHT=strict would stop it here). The scheduler stops "
                "itself if it sees two holders of its lock (lock_violation.json).")
            return conclude(verdict, reasons)
        if args.no_lock:
            say("the negative control did not fail (%s): on this filesystem the check cannot tell a "
                "working lock from none." % verdict)
            return 0
        if verdict == "clean":
            say("OK: the lock was never held twice, and every holder read the file that the one before "
                "it had put in place.")
            kept = stored_pause(state)
            if kept:
                say("the pause of %g s after taking the lock, stored by an earlier check in %s, stays in "
                    "force: one clean run does not show that it is not needed. Delete that file to drop it."
                    % (kept, state / "fs_settle.json"))
            return conclude(verdict, reasons)

        # Stale reads: choose a pause, try it, store it.
        say("STALE READS: " + "; ".join(reasons))
        longest_ms = int(max(found["longest_ms"], totals[3]))
        pause = choose_pause(longest_ms, cache_ms, at_least=stored_pause(state))
        nodes = min(args.nodes, CONFIRM_NODES)
        tasks = nodes * args.tasks_per_node
        rounds = max(3, min(10, int(math.ceil(args.confirm_seconds / (tasks * pause)))))
        say("trying a pause of %g s after taking the lock (%d tasks on %d nodes, %d rounds each, about %d s)..."
            % (pause, tasks, nodes, rounds, int(tasks * rounds * pause)))
        again = measure(scratch / "paused", nodes, args.tasks_per_node, rounds,
                        max(args.timeout or 180.0, 3 * tasks * rounds * pause), args.launcher, settle=pause,
                        timed=max(1, 20 // tasks), allocation=args.nodes)
        second, second_reasons = assess(again, read_totals(scratch / "paused", again["rounds"], settle=pause),
                                        least_handoffs=3)
        record["run_with_pause"] = dict(again, pause_sec=pause, verdict=second, reasons=second_reasons)
        say("with the pause: " + describe(again) + "; stale reads: %d" % again["stale"])
        confirmed = second == "clean"
        try:
            write_json(state / "fs_settle.json", {
                "settle_sec": pause, "confirmed": confirmed, "stored_at": record["checked_at"],
                "slurm_job": job, "stale_reads": found["stale"], "rounds": found["rounds"],
                "longest_stale_ms": longest_ms, "mount_name_cache_ms": cache_ms,
                "note": "written by tools/fs_preflight.py; read by manage_continuous.py each time it takes the "
                        "scheduler lock, unless STATE_FS_SETTLE_SEC is set (0 turns the pause off)",
            })
        except OSError as problem:
            say("WARNING: the pause could not be stored in %s (%s): this run is not protected against "
                "the stale reads. Export STATE_FS_SETTLE_SEC=%g before the next start."
                % (state / "fs_settle.json", problem, pause))
            return conclude("stale", reasons + ["pause not stored"], STRICT_FAILURE if strict else 0)
        say("stored in %s: every scheduler process now waits %g s after taking the lock, on every node "
            "and for commands on the login node." % (state / "fs_settle.json", pause))
        by_hand = pause_set_by_hand()
        if by_hand is not None:
            say("%s: STATE_FS_SETTLE_SEC=%g is set and takes precedence over the stored pause wherever "
                "it is set." % ("NOTE" if by_hand >= pause else "WARNING", by_hand))
            if by_hand < pause:
                record["pause_in_force_sec"] = by_hand
                reasons = reasons + ["STATE_FS_SETTLE_SEC=%g overrides the pause of %g s" % (by_hand, pause)]
                say("  This job waits %g s instead of %g s, so queue updates can still be lost between "
                    "nodes. Unset it before the next start." % (by_hand, pause))
                if strict:
                    say("  FS_PREFLIGHT=strict: stopping here.")
                    return conclude("stale", reasons, STRICT_FAILURE)
        if confirmed:
            say("the pause removed the stale reads in the second run.")
            return conclude("stale", reasons + ["a pause of %g s removed them" % pause])
        say("WARNING: the second run does not show that the pause is enough (%s: %s)."
            % (second, "; ".join(second_reasons) or "no further detail"))
        if second in ("stale", "broken"):
            say("  Queue updates can still be lost between nodes. Ask the site whether the filesystem can "
                "be mounted so that its clients do not answer name lookups from a cache, or run on one node.")
            if strict:
                say("  FS_PREFLIGHT=strict: stopping here.")
                return conclude("stale", reasons + ["a pause of %g s did not remove them" % pause], STRICT_FAILURE)
        return conclude("stale", reasons + ["a pause of %g s is stored but was not confirmed (%s)" % (pause, second)])
    finally:
        shutil.rmtree(str(scratch), ignore_errors=True)
        try:
            scratch.parent.rmdir()
        except OSError:
            pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--state-dir", default=os.environ.get("STATE_DIR", "collection_state"))
    parser.add_argument("--nodes", type=int, default=int(os.environ.get("SLURM_NNODES") or 1))
    parser.add_argument("--mode", default=os.environ.get("FS_PREFLIGHT") or "on",
                        help="'strict' stops the job (exit 78) on a lock that does not exclude and on stale "
                             "reads that the pause does not remove; anything else only reports")
    parser.add_argument("--tasks-per-node", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=100, help="lock rounds per task in the first run")
    parser.add_argument("--seconds", type=float, default=30.0,
                        help="a task of the first run starts no new round after this long")
    parser.add_argument("--timeout", type=float, default=None,
                        help="seconds after which a run is ended (default: 180, more with many tasks)")
    parser.add_argument("--confirm-seconds", type=float, default=60.0,
                        help="about how long the second run, with the pause, may take")
    parser.add_argument("--launcher", default="srun", help="program that starts one task per node")
    parser.add_argument("--no-lock", action="store_true",
                        help="negative control: the tasks skip the lock, so the verdict must be 'broken'. "
                             "Shows on a given cluster that the check can fail. Stores nothing")
    args = parser.parse_args(argv)
    try:
        return check(args)
    except KeyboardInterrupt:
        say("interrupted. Nothing was decided.")
        return 130
    except Exception as problem:      # a fault in the check must not cost the allocation
        say("could not run (%s: %s). Nothing was decided; the job goes on." % (type(problem).__name__, problem))
        return 0


def cancelled(signum, frame):
    """The job is being cancelled: leave through the `finally` blocks, which end
    the step and remove the scratch directory."""
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, cancelled)
    sys.exit(main())
