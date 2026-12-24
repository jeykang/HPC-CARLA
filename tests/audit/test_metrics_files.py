"""The GPU and system metrics, from the daemon's writer to the tools that read them."""

import csv
import gzip
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest
from audit_support import ROOT, expect

START = datetime(2026, 7, 16, 8, tzinfo=timezone.utc)


@pytest.fixture
def writer(tmp_path, monkeypatch):
    from hpc_metrics import MetricsWriter

    monkeypatch.setenv("SLURMD_NODENAME", "node-A")
    monkeypatch.setenv("GPUS_PER_NODE", "2")
    monkeypatch.setenv("METRICS_ROTATE_MB", "0.02")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    return MetricsWriter(tmp_path, job_id="77")


def write(writer, count, first=0):
    """`count` samples of two GPUs with 20 and 80 % load, two seconds apart."""
    for number in range(first, first + count):
        ts = (START + timedelta(seconds=2 * number)).isoformat()
        writer.write_gpu_samples([{"ts": ts, "index": gpu, "uuid": f"GPU-{gpu}", "tempC": 45.0, "util_sm": load,
                                   "mem_total_MiB": 1000, "mem_used_MiB": 100, "power_W": 90.0}
                                  for gpu, load in ((0, 20.0), (1, 80.0))])
        writer.write_system_sample({"ts": ts, "cpu_pct": 5.0})


def files(writer):
    return sorted(path.name for path in writer.metrics_dir.glob("gpu*"))


def stamps(writer):
    from tools.metrics_streams import samples, streams

    (job, stream), = streams(writer.state_dir, "gpu")
    expect(job, "77", "SLURM job of the stream")
    return [sample["ts"] for sample in samples(stream) if sample["index"] == 0]


# The daemon appended to one file for as long as it ran: some 0.2 GB for each node and day.
def test_large_files_continue_in_a_new_one(writer):
    write(writer, 200)
    expect(files(writer)[:3], ["gpu.77.jsonl", "gpu.77.part0001.jsonl.gz", "gpu.77.part0002.jsonl.gz"], "files")
    assert (writer.metrics_dir / "gpu.77.jsonl").stat().st_size < 25000
    expect(stamps(writer), [(START + timedelta(seconds=2 * n)).isoformat() for n in range(200)], "samples, in order")

    from hpc_metrics import MetricsWriter
    count = len(files(writer))
    restarted = MetricsWriter(writer.state_dir, job_id="77")
    write(restarted, 100, first=200)
    assert len(files(restarted)) > count
    expect(len(stamps(restarted)), 300, "samples after the daemon was started again")


def test_no_sample_is_lost_or_read_twice_when_a_file_is_moved(writer):
    write(writer, 60)
    before = stamps(writer)

    # Killed between the two steps: the part is there, and a compressed copy of some of it.
    part = writer.metrics_dir / "gpu.77.part0009.jsonl"
    part.write_text((writer.metrics_dir / "gpu.77.jsonl").read_text())
    (writer.metrics_dir / "gpu.77.jsonl").unlink()
    (writer.metrics_dir / "gpu.77.part0009.jsonl.gz").write_bytes(gzip.compress(part.read_bytes())[:-20])
    expect(stamps(writer), before, "samples while the copy is not finished")

    # The disk is full: the part stays readable, and the next samples get a file of their own.
    write(writer, 1, first=60)
    large = writer.metrics_dir / "gpu.77.jsonl"
    large.write_text(large.read_text() * 60)
    with patch("hpc_metrics.shutil.copyfileobj", side_effect=OSError(28, "No space left on device")), pytest.raises(OSError):
        write(writer, 1, first=61)
    write(writer, 1, first=62)
    expect("gpu.77.part0010.jsonl" in files(writer) and "gpu.77.part0010.jsonl.gz" not in files(writer), True, "part kept as it is")
    expect(len(stamps(writer)), len(before) + 60 + 1, "samples afterwards")


def tool(writer, script, *arguments):
    return subprocess.run([sys.executable, str(ROOT / script), *arguments], cwd=writer.state_dir, capture_output=True, text=True)


def rows(writer, name):
    with (writer.state_dir / name).open(newline="") as source:
        return list(csv.DictReader(source))


# Every number of a sample between 0 and 100 was drawn as the load of GPU 0: here its index, load
# and temperature, for both GPUs.
def test_gpu_plot_reads_the_load_of_each_gpu(writer):
    write(writer, 200)
    result = tool(writer, "tools/plot_gpu_util.py", "-i", str(writer.metrics_dir / "gpu.77.jsonl"), "--csv", "util.csv", "-o", "util.png")
    expect(result.returncode, 0, "exit status")
    loads = {}
    for row in rows(writer, "util.csv"):
        loads.setdefault(row["gpu"], []).append(float(row["util"]))
    expect({gpu: (len(load), set(load)) for gpu, load in loads.items()}, {"0": (200, {20.0}), "1": (200, {80.0})}, "loads")
    assert tool(writer, "tools/plot_gpu_util.py", "-i", "nowhere.jsonl").returncode != 0


# The start of a bin was found from the seconds within the minute, so bins never got longer than one.
@pytest.mark.parametrize("seconds, bins", [(60, 20), (300, 4), (3600, 1)])
def test_gpu_samples_are_binned_by_any_length(writer, seconds, bins):
    write(writer, 600)
    path = str(writer.metrics_dir / "gpu.77.jsonl")
    result = tool(writer, "tools/downsample_gpu_metrics.py", "-i", path, "-o", "small.csv", "--bin-seconds", str(seconds))
    expect(result.returncode, 0, "exit status")
    got = [row["ts"] for row in rows(writer, "small.csv") if row["gpu"] == "1"]
    expect(got, [(START + timedelta(seconds=seconds * n)).isoformat() for n in range(bins)], "starts of the bins")


def test_export_reads_every_part(writer):
    write(writer, 200)
    (writer.metrics_dir / "gpu.jsonl").write_text(json.dumps({"ts": "x", "index": 0}) + "\n")      # no SLURM job
    result = tool(writer, "export_metrics.py", "--state-dir", str(writer.state_dir))
    expect(result.returncode, 0, "exit status")
    jobs = [row["slurm_job_id"] for row in rows(writer, "metrics_export_gpu.csv")]
    expect((jobs.count("77"), jobs.count("")), (400, 1), "GPU samples per SLURM job")
    expect(len(rows(writer, "metrics_export_system.csv")), 200, "system samples")
