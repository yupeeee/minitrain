"""Discover training runs and page through their metric logs."""

from __future__ import annotations

import json
import os
import stat
from hashlib import blake2s
from math import isfinite
from pathlib import Path
from typing import BinaryIO

from .._types import Options

LOG_NAME = "metrics.jsonl"
PAGE_BYTES = 1024 * 1024
CURSOR_BYTES = 256


def discover_runs(root: Path) -> list[str]:
    runs = []
    for directory, _, files in os.walk(root, followlinks=False):
        log = Path(directory) / LOG_NAME
        if LOG_NAME in files and not log.is_symlink() and log.is_file():
            runs.append(Path(directory).relative_to(root).as_posix())
    return sorted(runs)


def _open_log(root: Path, run: str) -> BinaryIO:
    path = Path(run)
    if not run or path.is_absolute() or path.drive or ".." in path.parts:
        raise ValueError("Expected a relative run path")
    parts = (*path.parts, LOG_NAME)
    if os.open in os.supports_dir_fd and hasattr(os, "O_NOFOLLOW"):
        directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        directory = os.open(root, directory_flags)
        try:
            for part in parts[:-1]:
                child = os.open(part, directory_flags, dir_fd=directory)
                os.close(directory)
                directory = child
            fd = os.open(
                LOG_NAME,
                os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                dir_fd=directory,
            )
        finally:
            os.close(directory)
        source = os.fdopen(fd, "rb")
        if stat.S_ISREG(os.fstat(source.fileno()).st_mode):
            return source
        source.close()
        raise FileNotFoundError(LOG_NAME)

    log = root.joinpath(*parts)
    if log.resolve() != log or not log.is_file():
        raise FileNotFoundError(LOG_NAME)
    return log.open("rb")


def _cursor(source: BinaryIO, offset: int, identity: str) -> str:
    # Hash the start and cursor boundary to detect a rewrite on the same inode.
    digest = blake2s(digest_size=12)
    source.seek(0)
    digest.update(source.read(min(offset, CURSOR_BYTES)))
    if offset > CURSOR_BYTES:
        start = max(CURSOR_BYTES, offset - CURSOR_BYTES)
        source.seek(start)
        digest.update(source.read(offset - start))
    return f"{identity}:{digest.hexdigest()}"


def _finite_float(value: str) -> float | None:
    number = float(value)
    return number if isfinite(number) else None


def read_events(root: Path, run: str, offset: int, identity: str) -> Options:
    if not 0 <= offset <= 2**53 - 1 or (offset and not identity):
        raise ValueError("Invalid log cursor")

    with _open_log(root, run) as source:
        info = os.fstat(source.fileno())
        file_id = f"{info.st_dev}:{info.st_ino}"
        reset = bool(identity) and (
            offset > info.st_size or identity != _cursor(source, offset, file_id)
        )
        if reset:
            offset = 0
        source.seek(offset)
        page = source.read(min(PAGE_BYTES, max(0, info.st_size - offset)))
        boundary = page.rfind(b"\n") + 1
        if not boundary and len(page) == PAGE_BYTES:
            raise ValueError("A metric record exceeds the viewer's 1 MiB limit")
        lines = page[:boundary].split(b"\n")[:-1]
        events = []
        for line in lines:
            try:
                event = json.loads(
                    line, parse_float=_finite_float, parse_constant=_finite_float
                )
            except (ValueError, RecursionError):
                continue
            if isinstance(event, dict):
                events.append(event)
        next_offset = offset + boundary
        return {
            "events": events,
            "offset": next_offset,
            "identity": _cursor(source, next_offset, file_id),
            "reset": reset,
            "more": boundary > 0 and info.st_size - offset > len(page),
        }
