#!/usr/bin/env python3
"""Cross-node check of what the HPC-CARLA scheduler assumes of the filesystem
that holds collection_state (manage_continuous.py: flock on .scheduler.lock,
then read job_queue.json by name, then replace it with tmp + os.replace).

It checks, from several nodes at once:
  1. flock() on a shared file excludes processes on OTHER nodes;
  2. a file replaced with os.replace() on one node is what another node reads
     as soon as it holds the lock (no stale name lookup);
  3. no update is lost.

Run it on the SAME filesystem as STATE_DIR, on at least two nodes. It needs
no GPU and no CARLA:

    srun -N2 --ntasks-per-node=4 python3 tools/fs_lock_selftest.py DIR 500
    python3 tools/fs_lock_selftest.py DIR --verify 8 500     # 8 tasks x 500 rounds

DIR must be new or empty (a scratch directory next to collection_state, not
collection_state itself). Every task prints one line; the run is good when
flock_overlaps, stale_reads, read_errors and ledger_went_back are all 0 on
every line and --verify prints PASS. Standard library only, Python 3.6+.
Set FS_SELFTEST_NO_LOCK=1 to skip flock (negative control: must FAIL).
"""
import fcntl
import json
import os
import random
import socket
import sys
import time

REC = 96  # fixed-width ledger record, rewritten in place (same inode forever)


def read_ledger(fd):
    raw = os.pread(fd, REC, 0).decode("ascii", "replace").split()
    if len(raw) < 2:
        return 0, 0, "-"
    return int(raw[0]), int(raw[1]), (raw[2] if len(raw) > 2 else "-")


def write_ledger(fd, gen, busy, who):
    os.pwrite(fd, ("%012d %d %s" % (gen, busy, who)).ljust(REC - 1).encode("ascii") + b"\n", 0)
    os.fsync(fd)


def read_counter(path):
    """Open BY NAME every time, exactly as the scheduler opens job_queue.json."""
    try:
        with open(path) as f:
            return json.load(f)["gen"], None
    except FileNotFoundError:
        return 0, None
    except (OSError, ValueError) as exc:
        return None, type(exc).__name__


def worker(d, rounds):
    who = "%s:%d" % (socket.gethostname(), os.getpid())
    lock_path, counter = os.path.join(d, "lock"), os.path.join(d, "counter.json")
    ledger = os.open(os.path.join(d, "ledger"), os.O_RDWR | os.O_CREAT, 0o644)
    use_lock = os.environ.get("FS_SELFTEST_NO_LOCK") != "1"
    overlap = stale = errors = ledger_back = 0
    longest_ms, last_seen, first_error = 0.0, 0, None
    for _ in range(rounds):
        with open(lock_path, "w") as lk:
            if use_lock:
                fcntl.flock(lk, fcntl.LOCK_EX)
            gen, busy, holder = read_ledger(ledger)
            if busy:                      # someone else is inside the critical section
                overlap += 1
            if gen < last_seen:           # the in-place reference itself went backwards
                ledger_back += 1
            write_ledger(ledger, gen, 1, who)
            seen, err = read_counter(counter)
            if err:
                errors += 1
                first_error = first_error or err
            if seen != gen:               # replaced file not visible under the lock
                stale += 1
                t0 = time.time()
                while time.time() - t0 < 3.0:
                    time.sleep(0.05)
                    seen, _ = read_counter(counter)
                    if seen == gen:
                        break
                longest_ms = max(longest_ms, (time.time() - t0) * 1000.0)
            tmp = "%s.%s.tmp" % (counter, who.replace(":", "."))
            with open(tmp, "w") as f:     # written like _atomic_write_json
                json.dump({"gen": gen + 1, "by": who}, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, counter)
            write_ledger(ledger, gen + 1, 0, who)
            last_seen = gen + 1
            if use_lock:
                fcntl.flock(lk, fcntl.LOCK_UN)
        time.sleep(random.uniform(0.0, 0.03))
    os.close(ledger)
    print("%-28s rounds=%d flock_overlaps=%d stale_reads=%d longest_stale_ms=%.0f "
          "read_errors=%d%s ledger_went_back=%d"
          % (who, rounds, overlap, stale, longest_ms, errors,
             "(%s)" % first_error if first_error else "", ledger_back), flush=True)
    return 0


def verify(d, tasks, rounds):
    fd = os.open(os.path.join(d, "ledger"), os.O_RDONLY)
    gen, busy, _ = read_ledger(fd)
    os.close(fd)
    seen, err = read_counter(os.path.join(d, "counter.json"))
    want = tasks * rounds
    ok = gen == want and seen == want and not busy and not err
    print("expected=%d ledger=%d counter.json=%s busy=%d -> %s"
          % (want, gen, seen if not err else err, busy,
             "PASS" if ok else "FAIL (lost updates: %d)" % (want - min(gen, seen or 0))))
    return 0 if ok else 1


def main(argv):
    if len(argv) == 5 and argv[2] == "--verify":
        return verify(argv[1], int(argv[3]), int(argv[4]))
    if len(argv) != 3:
        print(__doc__)
        return 2
    os.makedirs(argv[1], exist_ok=True)
    return worker(argv[1], int(argv[2]))


if __name__ == "__main__":
    sys.exit(main(sys.argv))
