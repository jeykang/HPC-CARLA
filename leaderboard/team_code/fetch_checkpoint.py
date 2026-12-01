"""Install a PyTorch checkpoint atomically from a public URL or a local mirror."""
import os
from pathlib import Path
import shutil
import sys
import tempfile
from urllib.request import urlopen
import zipfile


def install(source, destination):
    destination = Path(destination)
    destination.parent.mkdir(exist_ok=True, parents=True)
    if destination.is_file():
        return
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temp:
        path = Path(temp.name)
    try:
        stream = open(source, "rb") if Path(source).is_file() else urlopen(source, timeout=120)
        with stream, path.open("wb") as out:
            shutil.copyfileobj(stream, out)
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
