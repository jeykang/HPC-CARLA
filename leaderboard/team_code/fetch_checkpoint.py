"""Install a PyTorch checkpoint atomically from a public URL or a local mirror."""
import os
from pathlib import Path
import shutil
import sys
from urllib.request import urlopen
import uuid
import zipfile


def install(source, destination, size=None):
    """`size`: how many bytes it has, where the source says so in another place than its reply."""
    destination = Path(destination)
    destination.parent.mkdir(exist_ok=True, parents=True)
    if destination.is_file():
        return
    # Not made by tempfile: only its owner can read such a file, also under its final name.
    path = destination.with_name(".%s.%s" % (uuid.uuid4().hex, destination.name))
    try:
        if Path(source).is_file():
            stream = open(source, "rb")
        else:
            stream = urlopen(source, timeout=120)
            size = size or stream.headers.get("Content-Length")
        with stream, path.open("xb") as out:
            shutil.copyfileobj(stream, out)
        # A connection that breaks off looks like the end of the file here.
        if size and path.stat().st_size != int(size):
            raise ValueError(f"{destination.name}: received {path.stat().st_size} of {size} bytes")
        # Never install an HTML share page or Git LFS pointer as a model.
        with path.open("rb") as src:
            signature = src.read(2)
        if signature[:1] != b"\x80" and not zipfile.is_zipfile(path):
            raise ValueError(f"Download did not return a checkpoint for {destination.name}")
        os.replace(path, destination)
    finally:
        if path.exists():
            path.unlink()


if __name__ == "__main__":
    install(*sys.argv[1:])
