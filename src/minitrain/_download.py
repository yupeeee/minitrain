"""Download and verify files before publishing them to the cache."""

from __future__ import annotations

import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from filelock import FileLock
from tqdm import tqdm

from ._types import PathInput


def fetch_file(url: str, destination: PathInput, *, digest: str | None = None) -> Path:
    path = Path(destination).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    algorithm, expected = digest.split(":", 1) if digest else ("sha256", None)

    with FileLock(path.with_name(path.name + ".lock")):
        if path.is_file():
            if expected is None:
                return path
            value = hashlib.new(algorithm, usedforsecurity=False)
            with path.open("rb") as cached:
                while chunk := cached.read(1024 * 1024):
                    value.update(chunk)
            if value.hexdigest() == expected:
                return path
        with NamedTemporaryFile(dir=path.parent, delete=False) as output:
            temporary = Path(output.name)
            try:
                value = hashlib.new(algorithm, usedforsecurity=False)
                with urlopen(url, timeout=60) as response:
                    length = response.headers.get("Content-Length", "")
                    with tqdm(
                        total=int(length) if length.isdecimal() else None,
                        desc=path.name,
                        unit="B",
                        unit_scale=True,
                    ) as progress:
                        while chunk := response.read(1024 * 1024):
                            output.write(chunk)
                            value.update(chunk)
                            progress.update(len(chunk))
                if length.isdecimal() and output.tell() != int(length):
                    raise OSError(f"Incomplete download for {url}")
                if expected is not None and value.hexdigest() != expected:
                    raise ValueError(f"Checksum mismatch for {url}")
                output.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        return path
