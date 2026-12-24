#!/usr/bin/env python3
"""
unpack_shards.py — reconstruct the per-frame sensor layout from tar shards.

The collector now writes sensor frames as tar shards (see
leaderboard/team_code/sensor_stager.py) to spare WekaFS the small-file storm:

    <route_dir>/shards/shard_00000.tar   # holds <sensor>/<frame>.<ext>
    <route_dir>/shard_manifest.json

This tool expands those shards back to the classic layout expected by
downstream training/preprocessing:

    <route_dir>/<sensor>/<frame>.<ext>

Stdlib only. Safe to re-run (idempotent). Does NOT delete shards unless --purge.

A job directory holds the frames of every route of its route file, and a frame is
named after the simulator's frame number only. If two shards, or a shard and a file
that is already there, have different frames of the same name, nothing is unpacked
from that directory and its shards are kept: one frame would replace the other.
Unpack such shards one by one into directories of their own (tar -xf).

Usage:
  # one route
  python3 tools/unpack_shards.py dataset/tcp/weather_0/map_01/routes_town01_tiny
  # whole dataset (every dir that has a shards/ subdir)
  python3 tools/unpack_shards.py --recursive dataset
  # expand and then remove the tar shards to reclaim inodes
  python3 tools/unpack_shards.py --recursive --purge dataset
"""
import argparse
import os
import sys
import tarfile


def _is_within(base, target):
    """Guard against path traversal in tar members."""
    base = os.path.realpath(base)
    target = os.path.realpath(target)
    return target == base or target.startswith(base + os.sep)


def _members(tar, route_dir, verbose=False):
    """(member, destination) of every file in a shard."""
    for member in tar.getmembers():
        if not member.isfile():
            continue
        dest = os.path.join(route_dir, member.name)
        if _is_within(route_dir, dest):
            yield member, dest
        elif verbose:
            print("  ! skipping unsafe member: %s" % member.name)


def _clash(route_dir, paths):
    """Name of a frame that exists with two different contents, or None."""
    def content(path, name):
        with tarfile.open(path) as tar:
            return tar.extractfile(name).read()

    source = {}
    for path in paths:
        with tarfile.open(path) as tar:
            for member, dest in _members(tar, route_dir):
                if dest in source:
                    if content(source[dest], member.name) != tar.extractfile(member).read():
                        return member.name
                    continue
                source[dest] = path
                if os.path.exists(dest):
                    with open(dest, "rb") as f:
                        if f.read() != tar.extractfile(member).read():
                            return member.name
    return None


def unpack_route(route_dir, purge=False, verbose=True):
    """Number of frames unpacked, or None if two different ones have the same name."""
    shard_dir = os.path.join(route_dir, "shards")
    if not os.path.isdir(shard_dir):
        return 0
    shards = sorted(f for f in os.listdir(shard_dir)
                    if f.startswith("shard_") and (f.endswith(".tar") or f.endswith(".tar.gz")))
    if not shards:
        return 0
    paths = [os.path.join(shard_dir, name) for name in shards]
    clash = _clash(route_dir, paths)
    if clash:
        print("NOT unpacked: %s has different frames named %s" % (route_dir, clash))
        return None
    n_files = 0
    for path in paths:
        with tarfile.open(path) as tar:
            for member, dest in _members(tar, route_dir, verbose):
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                part = dest + ".part"       # an interrupted run leaves no half frame under its name
                with tar.extractfile(member) as src, open(part, "wb") as out:
                    out.write(src.read())
                os.replace(part, dest)
                n_files += 1
    if verbose:
        print("unpacked %-55s %5d files from %2d shards" % (route_dir, n_files, len(shards)))
    if purge:
        for name in shards:
            try:
                os.unlink(os.path.join(shard_dir, name))
            except OSError:
                pass
        try:
            os.rmdir(shard_dir)
        except OSError:
            pass
    return n_files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", help="route dir, or a root to search with --recursive")
    ap.add_argument("--recursive", action="store_true",
                    help="unpack every dir under PATH that contains a shards/ subdir")
    ap.add_argument("--purge", action="store_true",
                    help="delete the tar shards after successful expansion")
    a = ap.parse_args()

    if not os.path.isdir(a.path):
        ap.error("there is no directory %s" % a.path)
    routes, unpacked_before = [], False
    for root, dirs, files in os.walk(a.path):
        if ".previous_attempts" in dirs:
            dirs.remove(".previous_attempts")
        if "shards" in dirs:
            routes.append(root)
        unpacked_before |= "shard_manifest.json" in files       # --purge leaves it
        if not a.recursive:
            break

    total_files, total_routes, refused = 0, 0, 0
    for r in routes:
        n = unpack_route(r, purge=a.purge)
        if n is None:
            refused += 1
        elif n:
            total_files += n
            total_routes += 1
    print("---\nunpacked %d routes, %d files total%s"
          % (total_routes, total_files, " (shards purged)" if a.purge else ""))
    if refused:
        print("%d not unpacked, their shards are kept (see --help)" % refused)
    elif not total_routes and not unpacked_before:
        where = "below %s" if a.recursive else "in %s; --recursive searches below it"
        print("error: no shards " + where % a.path, file=sys.stderr)
        return 1
    return 1 if refused else 0


if __name__ == "__main__":
    sys.exit(main())
