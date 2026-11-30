"""Data readers — hydrate the grid from disk on a cold start.

The reverse of the pump. On startup the grid is empty, so one read per side
fills it; after that the process never reads these files again unless another
process has written them (the pump's mtime guard reuses ``read_srs``).

Every function takes the file path explicitly. The grid does not trust the
module-level config at call time, because callers such as the benchmark rebind
those paths between runs and a stale path would write into the wrong store.
"""
from __future__ import annotations

import json
import os
from datetime import datetime

EMPTY_INDEX = {"meta": {"last_indexed": None, "total": 0}}
EMPTY_SRS = {"config": {}}


def _read_json(path: str, empty: dict) -> dict:
    if not os.path.exists(path):
        return {"items": [], **empty}
    try:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"cannot read {path}: {exc}. Move the file aside and rebuild with "
            f"'memreview index' if it is corrupt."
        ) from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"cannot read {path}: expected a JSON object")  # noqa: TRY004
    return payload


def read_index(path: str) -> dict:
    """Return the index payload as stored, or an empty index shape."""
    return _read_json(path, EMPTY_INDEX)


def read_srs(path: str) -> dict:
    """Return the SRS payload as stored, or an empty SRS shape."""
    return _read_json(path, EMPTY_SRS)


def file_mtime(path: str) -> float:
    """Modification time, or 0.0 when the file does not exist yet."""
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0.0


def build_index_payload(items: list[dict]) -> dict:
    return {
        "items": items,
        "meta": {
            "last_indexed": datetime.now().isoformat(timespec="seconds"),
            "total": len(items),
        },
    }


def build_srs_payload(intervals: list[int], items: list[dict]) -> dict:
    return {"config": {"intervals_days": intervals}, "items": items}
