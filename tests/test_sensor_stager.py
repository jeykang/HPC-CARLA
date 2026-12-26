"""Tier-1 SensorStager tests — stdlib only, no torch/carla/numpy.

The leaderboard builds a fresh agent, and so a fresh SensorStager, for every
route of a route file, and all of them write into the one job directory. These
tests pin the behaviour that depends on: a later route must add to the earlier
routes' shards and manifest, never replace them.

Run directly (no pytest needed):   python3 tests/test_sensor_stager.py
Or via pytest:                      pytest tests/test_sensor_stager.py
"""
import errno
import json
import os
import shutil
import sys
import tarfile
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO, "leaderboard"))

from team_code import sensor_stager  # noqa: E402
from team_code.sensor_stager import SensorStager  # noqa: E402


def _drive_route(final_dir, stage_root, route, ticks, shard_size=2):
    """Simulate one route: one new stager, `ticks` frames, then finalize."""
    stager = SensorStager(final_dir, stage_root=stage_root, shard_size=shard_size)
    assert stager.enabled
    for tick in range(ticks):
        sensor_dir = stager.dir_for("rgb_front")
        with open(os.path.join(sensor_dir, "r%d_%06d.png" % (route, tick)), "w") as f:
            f.write("frame")
        stager.after_tick()
    return stager.finalize()


def _shard_members(final_dir):
    shard_dir = os.path.join(final_dir, "shards")
    members = []
    for name in sorted(os.listdir(shard_dir)):
        with tarfile.open(os.path.join(shard_dir, name)) as tar:
            members.extend(tar.getnames())
    return sorted(members)


def _workdir():
    root = tempfile.mkdtemp(prefix="stager_test_")
    return root, os.path.join(root, "final"), os.path.join(root, "stage")


def test_single_route_rolls_every_frame_into_shards():
    root, final_dir, stage_root = _workdir()
    try:
        manifest = _drive_route(final_dir, stage_root, route=1, ticks=5)
        assert _shard_members(final_dir) == ["rgb_front/r1_%06d.png" % t for t in range(5)]
        # 5 ticks at shard_size 2 -> two full shards + the remainder flushed by finalize()
        assert manifest["n_shards"] == 3
        assert manifest["total_ticks"] == 5
        assert not os.listdir(stage_root), "finalize() must drop the node-local stage"
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_second_route_does_not_overwrite_first_routes_shards():
    root, final_dir, stage_root = _workdir()
    try:
        _drive_route(final_dir, stage_root, route=1, ticks=4)
        _drive_route(final_dir, stage_root, route=2, ticks=4)
        expected = sorted("rgb_front/r%d_%06d.png" % (r, t) for r in (1, 2) for t in range(4))
        assert _shard_members(final_dir) == expected
        assert sorted(os.listdir(os.path.join(final_dir, "shards"))) == [
            "shard_%05d.tar" % i for i in range(4)]
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_manifest_accumulates_across_routes():
    root, final_dir, stage_root = _workdir()
    try:
        _drive_route(final_dir, stage_root, route=1, ticks=4)
        _drive_route(final_dir, stage_root, route=2, ticks=3)
        with open(os.path.join(final_dir, "shard_manifest.json")) as f:
            manifest = json.load(f)
        on_disk = sorted(os.listdir(os.path.join(final_dir, "shards")))
        assert [e["shard"] for e in manifest["shards"]] == on_disk
        assert manifest["n_shards"] == len(on_disk) == 4
        assert manifest["total_ticks"] == 7
        assert sum(e["n_files"] for e in manifest["shards"]) == 7
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_unusable_stage_root_disables_staging():
    root, final_dir, _stage_root = _workdir()
    try:
        blocker = os.path.join(root, "not_a_dir")
        with open(blocker, "w") as f:
            f.write("x")
        stager = SensorStager(final_dir, stage_root=blocker)
        assert not stager.enabled
        # Caller falls back to writing straight into the final dir.
        assert stager.dir_for("rgb_front") == os.path.join(final_dir, "rgb_front")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _stage_dir(stage_root, name, days_old, *markers):
    """A directory in the stage root with a frame of 10 bytes that was written so long ago."""
    folder = os.path.join(stage_root, name, "rgb_front")
    os.makedirs(folder)
    with open(os.path.join(folder, "000001.png"), "w") as f:
        f.write("ten bytes.")
    markers = [os.path.join(stage_root, name, marker) for marker in markers]
    for path in markers:
        open(path, "w").close()
    for path in markers + [folder, os.path.dirname(folder)]:
        os.utime(path, (time.time() - days_old * 86400,) * 2)


def _left_in_stage_root(room, log=None, uid=None):
    """Which directories are still there after a route has started, if frames of so many
    bytes fit beside the drives."""
    root, final_dir, stage_root = _workdir()

    def usage(path):
        kept = sum(1 for name in os.listdir(path) if ".recovery-" in name)
        return SimpleNamespace(free=room - 10 * kept)

    try:
        _stage_dir(stage_root, "job_1.recovery-aa", 3, ".unpublished")       # of an earlier version
        _stage_dir(stage_root, "job_2", 2, ".stage")
        _stage_dir(stage_root, "job_3", 2, ".stage", ".unpublished")
        _stage_dir(stage_root, "job_4.recovery-bb", 0.1, ".stage", ".unpublished")
        _stage_dir(stage_root, "job_5", 0.1, ".stage")         # another GPU of this node
        _stage_dir(stage_root, ".storage_errors", 9)
        _stage_dir(stage_root, "my_results", 9)                # the root can be /tmp
        with patch.object(sensor_stager.shutil, "disk_usage", usage), \
                patch.object(sensor_stager.os, "getuid", lambda: os.stat(root).st_uid if uid is None else uid):
            stager = SensorStager(final_dir, stage_root=stage_root, logger=log)
        assert stager.enabled and os.path.isdir(stager.stage)
        return sorted(name.split("-")[0] for name in os.listdir(stage_root) if name != os.path.basename(stager.stage))
    finally:
        shutil.rmtree(root, ignore_errors=True)


# Frames that could not be saved stay on the node, by default in its memory, and so did
# the stages of jobs whose allocation ended. Nothing ever deleted them.
def test_leftovers_make_room_for_the_drives():
    stay = [".storage_errors", "job_5", "my_results"]
    assert _left_in_stage_root(room=60) == sorted(stay + ["job_1.recovery", "job_3.recovery", "job_4.recovery"])
    assert _left_in_stage_root(room=59) == sorted(stay + ["job_3.recovery", "job_4.recovery"])
    assert _left_in_stage_root(room=20) == sorted(stay + ["job_4.recovery"])
    said = []
    assert _left_in_stage_root(room=0, log=said.append) == stay
    for name in ("job_1", "job_2", "job_3", "job_4"):
        assert any(name in line for line in said), (name, said)


# On a full disk there is no room for another directory either. The new stage was made
# before the clean-up, which then never ran.
def test_room_is_made_before_the_new_stage():
    root, final_dir, stage_root = _workdir()
    makedirs = os.makedirs

    def on_a_full_disk(path, *args, **kwargs):
        if not os.path.isdir(path) and any(".recovery-" in name for name in os.listdir(stage_root)):
            raise OSError(errno.ENOSPC, "No space left on device", path)
        return makedirs(path, *args, **kwargs)

    try:
        _stage_dir(stage_root, "job_1.recovery-aa", 1, ".stage", ".unpublished")
        with patch.object(os, "makedirs", on_a_full_disk), \
                patch.object(sensor_stager.shutil, "disk_usage", lambda path: SimpleNamespace(free=0)):
            assert SensorStager(final_dir, stage_root=stage_root).enabled
    finally:
        shutil.rmtree(root, ignore_errors=True)


# In a root like /tmp there can be stages of other users too.
def test_leftovers_of_other_users_are_theirs():
    everything = [".storage_errors", "job_1.recovery", "job_2", "job_3", "job_4.recovery", "job_5", "my_results"]
    assert _left_in_stage_root(room=0, uid=os.getuid() + 1) == everything


# The default root belonged to the first user who drove on the node. All others could not
# write to it and had every frame as a file of its own on the shared filesystem.
def test_each_user_has_a_default_root():
    with patch.dict(os.environ):
        os.environ.pop("HPC_CARLA_STAGE_ROOT", None)
        with patch.object(sensor_stager.os, "getuid", lambda: 1001):
            first = sensor_stager.stage_of("/data/job")
        with patch.object(sensor_stager.os, "getuid", lambda: 1002):
            second = sensor_stager.stage_of("/data/job")
        assert os.path.dirname(first) != os.path.dirname(second), (first, second)
        os.environ["HPC_CARLA_STAGE_ROOT"] = "/local"
        assert sensor_stager.stage_of("/data/job") == "/local/data__job"


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"  PASS {fn.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"  FAIL {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(fns)-failed}/{len(fns)} passed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
