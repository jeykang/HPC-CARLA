"""
sensor_stager.py — WekaFS-friendly sensor data writer.

Problem: the per-frame sensor dump writes ~7 tiny files per simulation tick
(one PNG/NPY/JSON per sensor), i.e. tens of thousands of small files per route.
On the cluster's WekaFS `/scratch` each create is a separate metadata op +
file-lease acquisition; that small-file storm is the load that drives Weka's
`HangingIos` / node-fencing (see NODE_FAILURE_EVIDENCE_2026-07-15.md).

Fix: write the per-frame files to a NODE-LOCAL staging directory (by default in
`/dev/shm`, which is never Weka), and periodically roll them into a single large
`.tar` shard on `/scratch`. This turns ~77k small-file/lease ops per route into a
few dozen large sequential writes — the access pattern Weka handles well.

Design notes:
- Stdlib only (no numpy/cv2), so it is importable + testable off the GPU nodes.
- `results.json` / `run_summary.json` / `metadata.json` are NOT handled here —
  they stay as direct small writes to `/scratch` (they are tiny and, crucially,
  `results.json` is the harvester's per-route recovery source; it must remain a
  live file on `/scratch`).
- Bounded loss on crash: only the current partial shard (< `shard_size` ticks)
  lives on node-local storage; everything rolled is already on `/scratch`.
- Frames whose shard could not be written stay on the node (`*.recovery-*` beside
  the stage) for as long as they leave enough room there. See _tidy().
- Fail-safe: if node-local staging can't be set up, `enabled` stays False and the
  caller transparently falls back to writing directly to `/scratch` (legacy path).

On-disk result under a route's `/scratch` dir:
    shards/shard_00000.tar        # each tar holds `<sensor_folder>/<frame>.<ext>`
    shards/shard_00001.tar
    ...
    shard_manifest.json           # index: shard_size, n_shards, per-shard file counts

One job dir is shared by every route of a route file, and the leaderboard builds
a fresh agent (hence a fresh stager) per route. Shard numbering and the manifest
therefore continue from whatever is already in the dir instead of restarting at
0, which would overwrite the earlier routes' shards. carla_watchdog.sh depends on
it too: it counts files, and a route that only replaces some looks like a stall.
It counts the files in the stage as well, by the path that _safe_name() gives.
Unpack with `tools/unpack_shards.py` (reconstructs the original per-frame layout).
"""

import os
import re
import json
import shutil
import tarfile
import time
import uuid

_SHARD_RE = re.compile(r"^shard_(\d+)\.tar(\.gz)?$")


def _safe_name(path):
    """Stable, filesystem-safe token derived from the final /scratch dir."""
    return path.strip("/").replace("/", "__").replace(" ", "_") or "route"


STORAGE_ERRORS_FILE = "storage_errors.json"
ABANDONED_SEC = 24 * 3600       # a stage without new files for so long has no drive any more
# Files in a stage that are not frames. A directory with one of them was made by a stager.
_STAGE_MARKER, _UNPUBLISHED = ".stage", ".unpublished"


def node_stage_root():
    """Where the drives of this node stage their frames.

    Every user of the node has a default root of their own: into one that belongs to
    somebody else, the frames could not be written. carla_watchdog.sh has the same default.
    """
    return os.environ.get("HPC_CARLA_STAGE_ROOT") or "/dev/shm/hpc_carla_stage_%d" % os.getuid()


def stage_of(final_dir, stage_root=None):
    """The stage of one job directory."""
    return os.path.join(stage_root or node_stage_root(), _safe_name(final_dir))


def storage_error_note(final_dir, stage_root=None):
    """Node-local path of the storage-error note for one job directory.

    The agent records failed sensor writes next to the data
    (``<final_dir>/storage_errors.json``) and here: when the dataset filesystem
    is the one failing, a note written to it may not land either. The
    scheduler reads this copy on the same node right after the evaluator exits.
    It lives beside the per-job stage directories, never inside one.
    """
    return os.path.join(stage_root or node_stage_root(), ".storage_errors", _safe_name(final_dir) + ".json")


def discard_partial_stage(path):
    """Clear away a stage that no stager will publish any more.

    If its last shard was not written, the stage is renamed instead of deleted, so
    that its frames can be recovered. Returns the new path and the I/O error that
    kept the shard from being written; the error is "" if the writer was killed in
    the middle of a shard, and both are "" if nothing was kept.
    """
    marker = os.path.join(path, _UNPUBLISHED)
    if not os.path.exists(marker):
        shutil.rmtree(path, ignore_errors=True)
        return "", ""
    with open(marker) as f:
        error = f.read()
    kept = path + ".recovery-" + uuid.uuid4().hex
    os.rename(path, kept)
    return kept, error


def _tidy(stage_root, log):
    """Clear the stage root of what no drive needs. By default it is memory.

    A stage without new files for a day belongs to a job that was cut off and has long
    been run somewhere else. Frames that discard_partial_stage kept must leave as much
    room free as they take up; the oldest go first. The root can be a directory that
    others use as well, such as /tmp: only what a stager of this user made is touched.
    """
    def is_stage(entry):
        return (entry.is_dir(follow_symlinks=False) and entry.stat(follow_symlinks=False).st_uid == os.getuid()
                and any(os.path.exists(os.path.join(entry.path, name)) for name in (_STAGE_MARKER, _UNPUBLISHED)))

    def last_write(path):
        return max(os.path.getmtime(p) for p in [path] + [e.path for e in os.scandir(path)])

    kept = []
    try:
        for entry in os.scandir(stage_root):
            path = entry.path
            if not is_stage(entry):
                continue
            if ".recovery-" not in entry.name:
                if time.time() - last_write(path) < ABANDONED_SEC:
                    continue
                path, _error = discard_partial_stage(path)
                log("[stager] %s: no frames for a day, so its job was cut off; %s"
                    % (entry.path, "frames that are not in the dataset are now in " + path if path else "deleted"))
                if not path:
                    continue
            size = sum(os.path.getsize(os.path.join(folder, name))
                       for folder, _dirs, names in os.walk(path) for name in names)
            kept.append((last_write(path), path, size))
        kept.sort()
        while kept and sum(size for _t, _p, size in kept) > shutil.disk_usage(stage_root).free:
            _time, path, _size = kept.pop(0)
            log("[stager] %s is filling up; deleting the frames that an earlier attempt left in %s"
                % (stage_root, path))
            shutil.rmtree(path, ignore_errors=True)
    except OSError as exc:      # another drive may be doing the same
        log("[stager] could not tidy up %s: %s" % (stage_root, exc))


class SensorStager:
    def __init__(self, final_dir, stage_root=None, shard_size=64, compress=False, logger=None):
        self.final_dir = final_dir
        self.shard_dir = os.path.join(final_dir, "shards")
        self.shard_size = max(1, int(shard_size))
        self.compress = bool(compress)
        self._log = logger if callable(logger) else (lambda _m: None)
        self.stage_root = stage_root or node_stage_root()
        self.stage = stage_of(final_dir, self.stage_root)
        self._tick = 0
        self._shard_idx = 0
        self._shard_error = ""       # why the last shard could not be written
        self._manifest = []
        self.enabled = False
        try:
            # unique per-route stage (clear any stale leftovers from a re-run)
            discard_partial_stage(self.stage)
            os.makedirs(self.stage_root, exist_ok=True)
            _tidy(self.stage_root, self._log)          # on a full disk, nothing can be made before this
            os.makedirs(self.stage, exist_ok=True)
            open(os.path.join(self.stage, _STAGE_MARKER), "w").close()
            os.makedirs(self.shard_dir, exist_ok=True)
            self._shard_idx = self._next_shard_index()
            self.enabled = True
            self._log("[stager] enabled: stage=%s shard_size=%d -> %s"
                      % (self.stage, self.shard_size, self.shard_dir))
        except OSError as exc:
            self._log("[stager] disabled (stage setup failed: %s); "
                      "falling back to direct /scratch writes" % exc)
            self.enabled = False

    # -- first free shard number in shard_dir -------------------------------
    def _next_shard_index(self):
        """One past the highest shard already present (0 for a fresh dir)."""
        highest = -1
        for name in os.listdir(self.shard_dir):
            m = _SHARD_RE.match(name)
            if m:
                highest = max(highest, int(m.group(1)))
        return highest + 1

    # -- directory handed to the per-sensor writer --------------------------
    def dir_for(self, folder_name):
        """Node-local sensor dir when enabled; else the /scratch dir (legacy)."""
        base = self.stage if self.enabled else self.final_dir
        path = os.path.join(base, folder_name)
        os.makedirs(path, exist_ok=True)
        return path

    # -- called once per simulation tick ------------------------------------
    def after_tick(self):
        if not self.enabled:
            return
        self._tick += 1
        if self._tick % self.shard_size == 0:
            self._roll()

    # -- roll everything staged so far into one tar on /scratch -------------
    def _roll(self, final=False):
        files = []
        for root, _dirs, names in os.walk(self.stage):
            for name in names:
                if name not in (_STAGE_MARKER, _UNPUBLISHED):
                    files.append(os.path.join(root, name))
        if not files:
            return
        suffix = ".tar.gz" if self.compress else ".tar"
        shard_name = "shard_%05d%s" % (self._shard_idx, suffix)
        shard_path = os.path.join(self.shard_dir, shard_name)
        tmp_path = shard_path + ".tmp"
        mode = "w:gz" if self.compress else "w"
        marker = os.path.join(self.stage, _UNPUBLISHED)
        try:
            with open(marker, "a"):
                pass
        except OSError:     # a full stage: writing the shard is what empties it
            pass
        try:
            with tarfile.open(tmp_path, mode) as tar:
                for f in sorted(files):
                    tar.add(f, arcname=os.path.relpath(f, self.stage))
            os.replace(tmp_path, shard_path)  # atomic within /scratch
        except OSError as exc:
            self._log("[stager] shard write failed (%s); keeping staged files" % exc)
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            # The next roll tries again and clears the marker if it succeeds, so a
            # passing error loses nothing. After a second one in a row, or when no
            # roll follows, the marker says why: if the evaluator is killed now,
            # storage was the cause (discard_partial_stage). Only the first error
            # is written: a full stage could not take another.
            again, self._shard_error = bool(self._shard_error), self._shard_error or str(exc)
            if again or final:
                try:
                    if not os.path.getsize(marker):
                        with open(marker, "w") as f:
                            f.write(self._shard_error)
                except OSError:
                    pass
            if final:
                raise
            _tidy(self.stage_root, self._log)
            return
        self._shard_error = ""
        for f in files + [marker]:
            try:
                os.unlink(f)
            except OSError:
                pass
        self._manifest.append({"shard": shard_name, "n_files": len(files),
                               "tick_end": self._tick})
        self._log("[stager] wrote %s (%d files)" % (shard_name, len(files)))
        self._shard_idx += 1

    # -- flush remainder + write the index, then drop the local stage -------
    def finalize(self):
        if not self.enabled:
            return
        # If this fails, or the evaluator is killed in it, the marker that _roll()
        # leaves keeps the frames through every later cleanup (discard_partial_stage).
        self._roll(final=True)
        manifest_path = os.path.join(self.final_dir, "shard_manifest.json")
        # Earlier routes of this job already indexed their shards here; extend
        # that index (dropping entries whose shard is gone) rather than replace it.
        prior_shards, prior_ticks = [], 0
        try:
            with open(manifest_path) as f:
                prior = json.load(f)
            prior_shards = [e for e in prior.get("shards", [])
                            if isinstance(e, dict) and os.path.exists(
                                os.path.join(self.shard_dir, str(e.get("shard"))))]
            prior_ticks = int(prior.get("total_ticks", 0)) if prior_shards else 0
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        shards = prior_shards + self._manifest
        manifest = {
            "shard_size": self.shard_size,
            "compress": self.compress,
            "n_shards": len(shards),
            "total_ticks": prior_ticks + self._tick,
            "shards": shards,
        }
        tmp = manifest_path + ".tmp"
        try:
            with open(tmp, "w") as f:
                json.dump(manifest, f, indent=2)
            os.replace(tmp, manifest_path)
        except OSError as exc:
            self._log("[stager] manifest write failed: %s" % exc)
            raise
        shutil.rmtree(self.stage, ignore_errors=True)
        self.enabled = False
        return manifest
