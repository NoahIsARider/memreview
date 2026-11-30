"""Tests for the data pump: deferred writes, atomic files, and merge safety."""
import json
import os
import time

from memreview import config, srs, writers
from memreview.grid import INDEX, SRS


def _read(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def test_write_is_deferred_until_flush(store):
    srs.add("abc", "front", "back")

    assert not os.path.exists(config.SRS_FILE), "add() must not touch the disk"

    assert store.flush() is True
    payload = _read(config.SRS_FILE)
    assert payload["items"][0]["front"] == "front"
    assert payload["config"]["intervals_days"] == [1, 3, 7, 14, 30]


def test_one_flush_writes_both_sides(store):
    grid = store.grid
    srs.add("abc", "front", "back")
    grid.add_index_item({"id": "chunk-1", "source": "notes", "name": "a.md",
                         "text": "hello", "embedding": [1.0, 0.0]})

    store.flush()

    assert os.path.exists(config.SRS_FILE)
    assert os.path.exists(config.INDEX_FILE)
    assert grid.pending(SRS) is False
    assert grid.pending(INDEX) is False


def test_flush_leaves_no_temp_files(store):
    srs.add("abc", "front", "back")
    store.flush()

    leftovers = [name for name in os.listdir(os.path.dirname(config.SRS_FILE))
                 if name.startswith(".memreview-")]
    assert leftovers == []


def test_external_srs_write_is_merged_before_overwriting(store):
    srs.add("abc", "first", "back")
    store.flush()

    # Another process appends a card and writes the file.
    payload = _read(config.SRS_FILE)
    payload["items"].append({
        "id": "abc-002", "category": "abc", "front": "from another process",
        "back": "b", "example": "", "reviews": [], "next_review": "2026-01-01",
    })
    time.sleep(0.02)  # make sure the mtime differs on coarse filesystems
    with open(config.SRS_FILE, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)

    srs.add("abc", "ours", "back")
    store.flush()

    fronts = [item["front"] for item in _read(config.SRS_FILE)["items"]]
    assert "from another process" in fronts
    assert "ours" in fronts
    assert "first" in fronts


def test_external_index_write_is_merged_before_overwriting(store):
    store.grid.add_index_item({"id": "chunk-1", "source": "notes", "name": "a.md",
                               "text": "hello", "embedding": [1.0]})
    store.flush()

    payload = _read(config.INDEX_FILE)
    payload["items"].append({"id": "chunk-2", "source": "journal", "name": "b.md",
                             "text": "world", "embedding": [0.0]})
    time.sleep(0.02)
    with open(config.INDEX_FILE, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)

    store.grid.add_index_item({"id": "chunk-3", "source": "notes", "name": "c.md",
                               "text": "third", "embedding": [0.5]})
    store.flush()

    ids = {item["id"] for item in _read(config.INDEX_FILE)["items"]}
    assert ids == {"chunk-1", "chunk-2", "chunk-3"}


def test_failed_write_keeps_the_side_dirty(store, monkeypatch):
    srs.add("abc", "front", "back")

    def explode(*_args, **_kwargs):
        raise OSError("disk on fire")

    monkeypatch.setattr(writers, "write_side", explode)
    assert store.flush() is False
    assert store.pump.last_error == "disk on fire"
    assert store.grid.pending(SRS) is True

    monkeypatch.undo()
    assert store.flush() is True
    assert store.grid.pending(SRS) is False
    assert _read(config.SRS_FILE)["items"][0]["front"] == "front"


def test_flush_on_a_clean_grid_is_a_noop(store):
    assert store.flush() is True
    assert not os.path.exists(config.SRS_FILE)
