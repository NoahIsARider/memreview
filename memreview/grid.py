"""The in-memory grid — the live source of truth for one memreview process.

This is the space-based part of memreview. Reads and writes go to structures
in this object, never to disk, and a background pump persists the grid
asynchronously (see ``pump.py``). The Markdown notes stay the durable record,
so the two stores cannot diverge without a pump write being missed.

Two sides are tracked independently because they are written back to two
different files:

    index  — embedded chunks (``index.json``)
    srs    — flashcards and their review history (``srs/items.json``)

Every mutation marks its side dirty; the pump drains the dirty set. Read
paths (``search``, ``due``, ``stats``) touch nothing but these structures.
"""
from __future__ import annotations

import threading
from collections.abc import Iterable

import numpy as np

INDEX = "index"
SRS = "srs"
SIDES = (INDEX, SRS)


def _card_content(item: dict) -> tuple:
    """The fields a user can edit, for tie-breaking a merge."""
    return (item.get("category"), item.get("front"), item.get("back"),
            item.get("example"))


class Grid:
    """In-memory working set for one process. Safe for concurrent callers."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._index: dict[str, dict] = {}
        self._srs: dict[str, dict] = {}
        self._srs_config: dict = {}
        self._dirty: set[str] = set()
        self.hydrated: set[str] = set()
        self.disk_mtime: dict[str, float] = {}
        self.index_meta: dict = {"last_indexed": None, "total": 0}
        self.stats = {
            "searches": 0,
            "hydrations": 0,
            "pumps": 0,
            "writes": 0,
            "merges": 0,
        }
        self._vectors: np.ndarray | None = None
        self._vector_ids: list[str] = []
        self._vectors_stale = True
        self._query_cache: dict[str, list[float]] = {}
        self._query_cache_size = 64

    # ─── Index side ────────────────────────────────────────────

    def index_items(self) -> list[dict]:
        """All embedded chunks, in insertion (= file) order."""
        with self._lock:
            return [dict(item) for item in self._index.values()]

    def index_item(self, item_id: str) -> dict | None:
        with self._lock:
            item = self._index.get(item_id)
            return dict(item) if item else None

    def has_index_item(self, item_id: str) -> bool:
        with self._lock:
            return item_id in self._index

    def add_index_item(self, item: dict) -> bool:
        """Append a chunk. Returns False when the id is already present."""
        with self._lock:
            if item["id"] in self._index:
                return False
            self._index[item["id"]] = item
            self._vectors_stale = True
            self._dirty.add(INDEX)
            return True

    def index_count(self) -> int:
        with self._lock:
            return len(self._index)

    def search(
        self,
        query_vector: Iterable[float],
        n: int = 8,
        source_filter: str | None = None,
    ) -> list[tuple[float, dict]]:
        """Cosine search over the grid. No disk access, no JSON parsing."""
        with self._lock:
            self.stats["searches"] += 1
            if not self._index:
                return []
            ids, matrix = self._matrix()
            if source_filter:
                keep = [
                    i for i, item_id in enumerate(ids)
                    if self._index[item_id].get("source") == source_filter
                ]
                if not keep:
                    return []
                ids = [ids[i] for i in keep]
                matrix = matrix[keep]
            query = np.asarray(query_vector, dtype=np.float64)
            norm = np.linalg.norm(query)
            if norm == 0:
                return []
            scores = matrix @ (query / norm)
            top = np.argsort(-scores)[:n]
            return [(float(scores[i]), dict(self._index[ids[i]])) for i in top]

    def _matrix(self) -> tuple[list[str], np.ndarray]:
        """Row-normalised embedding matrix, rebuilt when the index changes."""
        if self._vectors is None or self._vectors_stale or len(self._vector_ids) != len(self._index):
            ids = list(self._index)
            rows = [self._index[item_id].get("embedding") or [] for item_id in ids]
            width = max((len(row) for row in rows), default=0)
            matrix = np.zeros((len(rows), width), dtype=np.float64)
            for row_index, row in enumerate(rows):
                if row:
                    matrix[row_index, : len(row)] = row
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            self._vectors = matrix / norms
            self._vector_ids = ids
            self._vectors_stale = False
        return self._vector_ids, self._vectors

    # ─── SRS side ──────────────────────────────────────────────

    def srs_items(self) -> list[dict]:
        """Flashcards in insertion (= file) order."""
        with self._lock:
            return [dict(item) for item in self._srs.values()]

    def srs_item(self, item_id: str) -> dict | None:
        with self._lock:
            item = self._srs.get(item_id)
            return dict(item) if item else None

    def add_srs_item(self, item: dict) -> None:
        with self._lock:
            self._srs[item["id"]] = item
            self._dirty.add(SRS)

    def update_srs_item(self, item_id: str, **changes) -> dict | None:
        """Apply field changes to a stored card and mark the side dirty."""
        with self._lock:
            item = self._srs.get(item_id)
            if item is None:
                return None
            item.update(changes)
            self._dirty.add(SRS)
            return dict(item)

    def srs_intervals(self) -> list[int]:
        with self._lock:
            if self._srs_config.get("intervals_days"):
                return list(self._srs_config["intervals_days"])
            return []

    def set_srs_intervals(self, intervals: list[int]) -> None:
        with self._lock:
            self._srs_config["intervals_days"] = list(intervals)
            self._dirty.add(SRS)

    # ─── Query vectors (bounded, in-memory) ────────────────────

    def cached_vector(self, text: str) -> list[float] | None:
        """Repeat queries skip the embedding round-trip entirely."""
        with self._lock:
            return self._query_cache.get(text)

    def remember_vector(self, text: str, vector: list[float]) -> None:
        with self._lock:
            if len(self._query_cache) >= self._query_cache_size:
                self._query_cache.pop(next(iter(self._query_cache)))
            self._query_cache[text] = vector

    # ─── Hydration and persistence hand-off ────────────────────

    def hydrate_index(self, items: list[dict], meta: dict | None = None) -> None:
        """Load the index side from disk. Existing in-memory items win."""
        with self._lock:
            for item in items:
                self._index.setdefault(item["id"], item)
            self._vectors_stale = True
            self.hydrated.add(INDEX)
            self.stats["hydrations"] += 1
            if meta:
                self.index_meta = dict(meta)

    def hydrate_srs(self, config: dict, items: list[dict]) -> None:
        """Load the SRS side from disk. Existing in-memory cards win."""
        with self._lock:
            if config:
                self._srs_config = dict(config)
            for item in items:
                self._srs.setdefault(item["id"], item)
            self.hydrated.add(SRS)
            self.stats["hydrations"] += 1

    def merge_srs(self, config: dict, items: list[dict]) -> int:
        """Merge an externally changed SRS file into the grid.

        Conflict rules, in order. A card with more review history wins, so a
        review recorded in another process is never dropped by a stale local
        copy. On a tie with different content (both processes added a card and
        generated the same sequential id) both survive: the local card is
        renumbered to the next free id rather than overwritten.
        """
        merged = 0
        with self._lock:
            if config and not self._srs_config:
                self._srs_config = dict(config)
            for item in items:
                mine = self._srs.get(item["id"])
                if mine is None:
                    self._srs[item["id"]] = item
                    merged += 1
                    continue
                disk_reviews = len(item.get("reviews") or [])
                mine_reviews = len(mine.get("reviews") or [])
                if disk_reviews > mine_reviews:
                    self._srs[item["id"]] = item
                    merged += 1
                elif disk_reviews == mine_reviews and _card_content(mine) != _card_content(item):
                    self._srs[self._next_free_id(mine["id"])] = mine
                    self._srs[item["id"]] = item
                    merged += 1
            if merged:
                self.stats["merges"] += 1
        return merged

    def _next_free_id(self, item_id: str) -> str:
        prefix, _, number = item_id.rpartition("-")
        if not prefix or not number.isdigit():
            return f"{item_id}-2"
        taken = {int(i.rsplit("-", 1)[1]) for i in self._srs
                 if i.rsplit("-", 1)[0] == prefix and i.rsplit("-", 1)[1].isdigit()}
        return f"{prefix}-{max(taken, default=0) + 1:03d}"

    # ─── Dirty tracking (the pump's queue) ─────────────────────

    def mark_dirty(self, side: str) -> None:
        if side not in SIDES:
            raise ValueError(f"unknown grid side: {side!r}")
        with self._lock:
            self._dirty.add(side)

    def pending(self, side: str) -> bool:
        with self._lock:
            return side in self._dirty

    def take_dirty(self) -> set[str]:
        with self._lock:
            taken = set(self._dirty)
            self._dirty -= taken
            return taken

    def restore_dirty(self, sides: set[str]) -> None:
        """Put sides back after a failed write so they are retried."""
        with self._lock:
            self._dirty |= sides
