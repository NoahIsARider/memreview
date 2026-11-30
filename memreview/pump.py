"""The data pump — persist dirty grid sides in the background.

Callers never wait for disk. A mutation marks its side dirty, the pump thread
drains that set on an interval, and each side is written by ``writers``. The
pump is also where cross-process writes are reconciled: before overwriting a
file it checks the modification time, and if another process (the CLI while
the MCP server is running, say) has written it since our last flush, the
change is merged into the grid first.

Trade-off, stated plainly: a crash can lose up to one flush interval of
writes. ``flush()`` makes that window explicit, and the runtime flushes on
interpreter exit.
"""
from __future__ import annotations

import sys
import threading

from . import config, readers, writers
from .grid import INDEX, Grid


class DataPump:
    """Drains dirty grid sides to the two bound files."""

    def __init__(
        self,
        grid: Grid,
        index_path: str,
        srs_path: str,
        interval_s: float | None = None,
    ) -> None:
        self.grid = grid
        self.index_path = index_path
        self.srs_path = srs_path
        self.interval_s = config.FLUSH_INTERVAL_S if interval_s is None else interval_s
        self.last_error: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._flush_lock = threading.Lock()

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._loop, name="memreview-pump", daemon=True
        )
        self._thread.start()

    def stop(self, flush: bool = True) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(2.0, self.interval_s * 4))
            self._thread = None
        if flush:
            self.flush()

    def flush(self) -> bool:
        """Write every dirty side now. Returns True when the grid is clean."""
        with self._flush_lock:
            sides = self.grid.take_dirty()
            if not sides:
                return True
            written: set[str] = set()
            try:
                for side in sorted(sides):
                    self._merge_external(side)
                    writers.write_side(self.grid, side, self.index_path, self.srs_path)
                    written.add(side)
                    self.grid.stats["writes"] += 1
            except Exception as exc:  # noqa: BLE001 - keep the side dirty and retry
                self.last_error = f"{exc}"
                self.grid.restore_dirty(sides - written)
                sys.stderr.write(f"memreview: pump write failed: {exc}\n")
                return False
            self.grid.stats["pumps"] += 1
            self.last_error = None
            return True

    def _merge_external(self, side: str) -> None:
        """Fold in writes made by another process since our last flush."""
        path = self.index_path if side == INDEX else self.srs_path
        current = readers.file_mtime(path)
        known = self.grid.disk_mtime.get(side, 0.0)
        if not current or current == known:
            return
        if side == INDEX:
            payload = readers.read_index(path)
            self.grid.hydrate_index(payload.get("items", []), payload.get("meta"))
        else:
            payload = readers.read_srs(path)
            self.grid.merge_srs(payload.get("config", {}), payload.get("items", []))

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                self.flush()
            except Exception as exc:  # noqa: BLE001 - never let the pump die
                self.last_error = f"{exc}"
                sys.stderr.write(f"memreview: pump loop error: {exc}\n")
