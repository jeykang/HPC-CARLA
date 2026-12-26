"""Reading the metrics that metrics_daemon.py writes: metrics/node/<node>/{gpu,system}[.<SLURM job>].jsonl.

The daemon continues in a new file when one has grown large, and compresses the old one, so a stream
is that file and any number of earlier parts beside it (gpu.<job>.part0001.jsonl.gz, ...).
"""
import gzip
import json
import re
from pathlib import Path

_NAME = re.compile(r"(?P<stream>(?P<kind>gpu|system)(?:\.(?P<job>.+?))?)(?:\.part(?P<part>\d+))?\.jsonl(?P<gz>\.gz)?")


def _files(directory):
    """{stream name: [(part number or None for the current file, path)]} of a node's directory."""
    streams = {}
    for path in Path(directory).iterdir():
        name = _NAME.fullmatch(path.name)
        # A compressed copy is complete once the part it was made from is gone.
        if name and not (name["gz"] and path.with_suffix("").exists()):
            streams.setdefault(name["stream"], []).append((name["part"] and int(name["part"]), path))
    return streams


def streams(state_dir, kind):
    """(SLURM job id or "", path of the current file) of every `kind` stream, "gpu" or "system", of every node.
    samples() takes the path, also if that file has just been moved aside."""
    for node in sorted(p for p in (Path(state_dir) / "metrics" / "node").glob("*") if p.is_dir()):
        for name in sorted(_files(node)):
            if name.split(".")[0] == kind:
                yield name.partition(".")[2], node / f"{name}.jsonl"


def samples(path):
    """The samples of a stream, oldest first, or those of one part."""
    path = Path(path)
    name = _NAME.fullmatch(path.name)
    files = [path]
    if name and not name["part"] and not name["gz"] and path.parent.is_dir():
        known = _files(path.parent).get(name["stream"], [])
        files = [p for _, p in sorted(known, key=lambda f: (f[0] is None, f[0]))] or files
    for file in files:
        with (gzip.open if file.suffix == ".gz" else open)(file, "rt", encoding="utf-8", errors="ignore") as lines:
            for line in lines:
                try:
                    sample = json.loads(line)
                except ValueError:          # an empty line, or the last one of a daemon that was killed
                    continue
                if isinstance(sample, dict):
                    yield sample
