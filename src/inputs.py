"""Optional verified local mirror for inference without Hub access."""
import argparse
import hashlib
import os
from pathlib import Path
from urllib.request import urlopen
from shutil import copyfileobj

from config import DATASET_REVISIONS, ROOT_DIR, IMDB_DATASET, SST2_DATASET
from registry import checkpoint


def sources():
    files = {}
    for line in (ROOT_DIR / "protocol/inputs.sha256").read_text().splitlines():
        checksum, path = line.split()
        if path == "imdb.parquet":
            repo = f"datasets/{IMDB_DATASET}/resolve/{DATASET_REVISIONS[IMDB_DATASET]}"
            remote = "plain_text/test-00000-of-00001.parquet"
        elif path == "sst2.parquet":
            repo = f"datasets/{SST2_DATASET}/resolve/{DATASET_REVISIONS[SST2_DATASET]}"
            remote = "data/validation-00000-of-00001.parquet"
        else:
            model, remote = path.split("/")
            spec = checkpoint(model)
            repo = f"{spec.repo}/resolve/{spec.revision}"
        files[path] = (checksum, f"https://huggingface.co/{repo}/{remote}")
    return files


def verify(path, checksum):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != checksum:
            raise ValueError(f"Invalid input checksum for {path.name}")


def local_input(name):
    folder = os.getenv("CONFIDENCE_INPUTS")
    if not folder:
        return None
    root = Path(folder)
    for path, (checksum, _) in sources().items():
        if path.split("/")[0] == name:
            verify(root / path, checksum)
    return str(root / name)


def fetch(root):
    for name, (checksum, url) in sources().items():
        dest = root / name
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            temp = dest.with_suffix(".partial")
            with urlopen(url, timeout=180) as stream, temp.open("wb") as out:
                copyfileobj(stream, out)
            verify(temp, checksum)
            temp.replace(dest)
        else:
            verify(dest, checksum)
        print("Verified", name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    fetch(parser.parse_args().directory)
