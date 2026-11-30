"""Data writers — persist one grid side to its JSON file.

Writes are atomic: the payload lands in a sibling temp file and is swapped in
with ``os.replace``, so a crash mid-write cannot truncate the store. The
writer is the only place that knows the on-disk shape of the two files, and it
takes the target path explicitly (see ``readers`` for why).
"""
from __future__ import annotations

import json
import os
import tempfile

from . import readers
from .grid import INDEX, SRS, Grid


def write_index(grid: Grid, path: str) -> None:
    payload = readers.build_index_payload(grid.index_items())
    _atomic_write(path, payload)
    grid.disk_mtime[INDEX] = readers.file_mtime(path)
    grid.index_meta = dict(payload["meta"])


def write_srs(grid: Grid, path: str) -> None:
    payload = readers.build_srs_payload(grid.srs_intervals(), grid.srs_items())
    _atomic_write(path, payload)
    grid.disk_mtime[SRS] = readers.file_mtime(path)


def write_side(grid: Grid, side: str, index_path: str, srs_path: str) -> None:
    if side == INDEX:
        write_index(grid, index_path)
    elif side == SRS:
        write_srs(grid, srs_path)
    else:
        raise ValueError(f"unknown grid side: {side!r}")


def _atomic_write(path: str, payload: dict) -> None:
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    descriptor, temp_path = tempfile.mkstemp(
        dir=directory, prefix=".memreview-", suffix=".tmp",
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    except BaseException:
        # Never leave a half-written temp file behind for the next run to trip on.
        try:
            os.unlink(temp_path)
        except OSError:
            pass
        raise
