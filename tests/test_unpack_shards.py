"""tools/unpack_shards.py: back from tar shards to one file per frame."""

import io
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import unpack_shards  # noqa: E402


@pytest.fixture
def unpack(tmp_path, monkeypatch):
    """Writes the given shards of one job, runs the tool, and returns its exit status."""
    def run(*shards, options=("--purge",)):
        (tmp_path / "job" / "shards").mkdir(parents=True, exist_ok=True)
        for number, frames in enumerate(shards):
            with tarfile.open(tmp_path / "job" / "shards" / f"shard_{number:05d}.tar", "w") as tar:
                for name, content in frames.items():
                    member = tarfile.TarInfo(name)
                    member.size = len(content)
                    tar.addfile(member, io.BytesIO(content))
        monkeypatch.setattr(sys, "argv", ["unpack_shards.py", "--recursive", *options, str(tmp_path)])
        return unpack_shards.main()

    run.job = tmp_path / "job"
    run.files = lambda: {str(path.relative_to(run.job)): path.read_bytes()
                         for path in run.job.rglob("*") if path.is_file() and path.suffix != ".tar"}
    run.shards = lambda: len(list(run.job.glob("shards/*.tar")))
    return run


def test_frames_of_all_shards(unpack):
    first, second = {"rgb/000001.png": b"one", "rgb/000002.png": b"two"}, {"rgb/000003.png": b"three"}
    assert unpack(first, second, options=()) == 0
    assert (unpack.files(), unpack.shards()) == ({**first, **second}, 2)
    assert unpack() == 0                    # again, and this time without keeping the shards
    assert (unpack.files(), unpack.shards()) == ({**first, **second}, 0)


# The shards of a job hold the frames of all its routes, named after the simulator's
# frame number only. A second frame of the same name replaced the first one, and
# --purge then deleted the only copy.
def test_two_routes_with_the_same_frame_numbers(unpack, capsys):
    assert unpack({"rgb/000001.png": b"route 1"}, {"rgb/000000.png": b"x", "rgb/000001.png": b"route 2"}) == 1
    assert (unpack.files(), unpack.shards()) == ({}, 2)
    assert "different frames named rgb/000001.png" in capsys.readouterr().out


def test_file_that_is_already_there_is_not_replaced(unpack):
    (unpack.job / "rgb").mkdir(parents=True)
    (unpack.job / "rgb" / "000001.png").write_bytes(b"edited")
    assert unpack({"rgb/000001.png": b"route 1"}) == 1
    assert (unpack.files(), unpack.shards()) == ({"rgb/000001.png": b"edited"}, 1)


# An evaluator that is killed right after it wrote a shard leaves its frames in the
# stage, and the next shard can hold them again.
def test_the_same_frame_twice_is_no_conflict(unpack):
    assert unpack({"rgb/000001.png": b"one"}, {"rgb/000001.png": b"one", "rgb/000002.png": b"two"}) == 0
    assert (unpack.files(), unpack.shards()) == ({"rgb/000001.png": b"one", "rgb/000002.png": b"two"}, 0)
