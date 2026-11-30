"""Tests for the public facades: srs, indexer, and the runtime lifecycle."""
import builtins
import os

from memreview import config, indexer, runtime, srs


def test_add_schedules_the_first_review_for_tomorrow(store):
    item = srs.add("english", "serendipity", "意外的幸运")

    assert item["id"] == "engl-001"
    assert item["next_review"] > srs.today_str()
    assert store.grid.pending("srs")


def test_due_and_stats_read_the_grid(store):
    item = srs.add("english", "front", "back")
    store.grid.update_srs_item(item["id"], next_review=srs.today_str())

    assert [i["id"] for i in srs.due()] == [item["id"]]
    assert srs.stats() == {"total": 1, "due_today": 1, "graduated": 0}


def test_review_advances_the_interval(store):
    item = srs.add("english", "front", "back")

    reviewed = srs.review(item["id"], correct=True)

    assert reviewed["next_review"] == _days_from_today(1)
    assert reviewed["reviews"] == [{"date": srs.today_str(), "interval_index": 0}]


def test_wrong_review_reschedules_tomorrow(store):
    item = srs.add("english", "front", "back")

    reviewed = srs.review(item["id"], correct=False)

    assert reviewed["next_review"] == _days_from_today(1)
    assert reviewed["reviews"][0]["interval_index"] == -1


def test_review_of_unknown_id_returns_none(store):
    assert srs.review("nope-999") is None


def test_five_correct_reviews_graduate_the_card(store):
    item = srs.add("english", "front", "back")
    for _ in range(5):
        srs.review(item["id"], correct=True)

    assert srs.review(item["id"], correct=True)["next_review"] == "graduated"


def test_reads_do_not_touch_disk_once_hydrated(store, monkeypatch):
    item = srs.add("english", "front", "back")
    store.grid.update_srs_item(item["id"], next_review=srs.today_str())

    def refuse(*_args, **_kwargs):
        raise AssertionError("a read path opened a file")

    monkeypatch.setattr(builtins, "open", refuse)
    assert len(srs.due()) == 1
    assert srs.stats()["total"] == 1


def test_writes_survive_a_process_restart(store):
    srs.add("english", "front", "back")
    store.flush()
    runtime.shutdown()

    fresh = runtime.reset()
    assert [i["front"] for i in srs.due()] == []
    assert srs.stats()["total"] == 1
    assert [i["front"] for i in fresh.grid.srs_items()] == ["front"]


def test_index_and_search_use_a_fake_embedding(store, monkeypatch):
    monkeypatch.setattr(indexer, "embed", lambda text, retries=2: _fake_vector(text))
    notes = config.NOTES_DIR
    os.makedirs(notes, exist_ok=True)
    with open(os.path.join(notes, "a.md"), "w", encoding="utf-8") as handle:
        handle.write("spaced repetition beats cramming")
    with open(os.path.join(notes, "b.md"), "w", encoding="utf-8") as handle:
        handle.write("sourdough needs a warm kitchen")

    added, total = indexer.index_sources()
    assert (added, total) == (2, 2)

    results = indexer.search("spaced repetition")
    assert results[0][1]["name"] == "a.md"

    more_added, total_again = indexer.index_sources()
    assert (more_added, total_again) == (0, 2), "indexing must be incremental"


def test_repeated_query_is_embedded_once(store, monkeypatch):
    calls = []

    def counting_embed(text, retries=2):
        calls.append(text)
        return _fake_vector(text)

    monkeypatch.setattr(indexer, "embed", counting_embed)
    os.makedirs(config.NOTES_DIR, exist_ok=True)
    with open(os.path.join(config.NOTES_DIR, "a.md"), "w", encoding="utf-8") as handle:
        handle.write("hello memory")
    indexer.index_sources()
    calls.clear()

    indexer.search("hello")
    indexer.search("hello")

    assert calls == ["hello"]


def test_load_index_reflects_the_grid(store):
    store.grid.add_index_item({"id": "c1", "source": "notes", "name": "a.md",
                               "text": "t", "embedding": [1.0]})

    snapshot = indexer.load_index()

    assert snapshot["meta"]["total"] == 1
    assert snapshot["items"][0]["name"] == "a.md"


def test_runtime_rebinds_when_the_store_path_changes(store, tmp_path):
    srs.add("english", "first store", "back")
    store.flush()

    config.SRS_FILE = str(tmp_path / "other" / "items.json")
    config.INDEX_FILE = str(tmp_path / "other" / "index.json")
    rebound = runtime.get_runtime()

    assert rebound.srs_path == config.SRS_FILE
    assert srs.stats()["total"] == 0, "a new path is a new store, not a merged one"


def _days_from_today(days):
    from datetime import datetime, timedelta

    return (datetime.now(srs.TIMEZONE) + timedelta(days=days)).strftime("%Y-%m-%d")


def _fake_vector(text, size=8):
    """Deterministic pseudo-embedding: same token overlap, same direction."""
    vector = [0.0] * size
    for word in text.lower().split():
        vector[sum(word.encode()) % size] += 1.0
    return vector or [1.0] + [0.0] * (size - 1)
