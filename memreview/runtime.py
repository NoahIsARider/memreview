"""The deployment manager — one runtime per process, owning grid and pump.

Everything the facades (``indexer``, ``srs``) need lives here: hydrate the
grid once from disk, start the pump, and stop it cleanly on exit. Keeping the
lifecycle in one place is what lets the rest of the package assume the grid is
already warm.

The runtime binds its two file paths when it is created. If the configured
paths change afterwards (the benchmark rebinds them per simulated run) the
next ``get_runtime()`` flushes and retires the old store instead of writing
new data into an old file.
"""
from __future__ import annotations

import atexit
import threading

from . import config, readers
from .grid import INDEX, SRS, Grid
from .pump import DataPump


class Runtime:
    """A hydrated grid plus the pump that persists it."""

    def __init__(
        self,
        index_path: str | None = None,
        srs_path: str | None = None,
        interval_s: float | None = None,
        autostart: bool = True,
    ) -> None:
        self.index_path = index_path or config.INDEX_FILE
        self.srs_path = srs_path or config.SRS_FILE
        self.grid = Grid()
        self.pump = DataPump(self.grid, self.index_path, self.srs_path, interval_s)
        self._active = False
        self.hydrate()
        if autostart:
            self.start()

    def paths(self) -> tuple[str, str]:
        return (self.index_path, self.srs_path)

    def hydrate(self) -> None:
        """Cold start: one read per side, then the grid serves every request."""
        index_payload = readers.read_index(self.index_path)
        self.grid.hydrate_index(index_payload.get("items", []), index_payload.get("meta"))
        self.grid.disk_mtime[INDEX] = readers.file_mtime(self.index_path)

        srs_payload = readers.read_srs(self.srs_path)
        self.grid.hydrate_srs(
            srs_payload.get("config", {}),
            srs_payload.get("items", []),
        )
        self.grid.disk_mtime[SRS] = readers.file_mtime(self.srs_path)

    def start(self) -> None:
        if self._active:
            return
        self.pump.start()
        self._active = True

    def flush(self) -> bool:
        return self.pump.flush()

    def shutdown(self) -> None:
        if not self._active:
            return
        self.pump.stop(flush=True)
        self._active = False

    @property
    def active(self) -> bool:
        return self._active


_lock = threading.Lock()
_runtime: Runtime | None = None
_atexit_registered = False


def get_runtime() -> Runtime:
    """The process-wide runtime, created and hydrated on first use.

    Rebinds automatically when the configured store paths have changed.
    """
    global _runtime, _atexit_registered
    with _lock:
        wanted = (config.INDEX_FILE, config.SRS_FILE)
        if _runtime is not None and _runtime.paths() != wanted:
            _runtime.shutdown()
            _runtime = None
        if _runtime is None:
            _runtime = Runtime()
            if not _atexit_registered:
                atexit.register(_atexit_shutdown)
                _atexit_registered = True
        return _runtime


def flush() -> bool:
    """Persist pending writes now. Safe to call when nothing is pending."""
    return get_runtime().flush()


def shutdown() -> None:
    global _runtime
    with _lock:
        if _runtime is not None:
            _runtime.shutdown()
            _runtime = None


def reset(interval_s: float | None = None) -> Runtime:
    """Replace the runtime — used by tests between cases."""
    global _runtime
    with _lock:
        if _runtime is not None:
            _runtime.shutdown()
        _runtime = Runtime(interval_s=interval_s)
    return _runtime


def _atexit_shutdown() -> None:
    try:
        flush()
    except Exception as exc:  # noqa: BLE001 - never mask the real failure at exit
        import sys

        sys.stderr.write(f"memreview: final flush failed: {exc}\n")
