"""Tests for the in-memory grid: the read path must not touch disk."""
import builtins

from memreview.grid import INDEX, SRS, Grid


def _item(item_id, vector, source="notes"):
    return {"id": item_id, "source": source, "name": item_id,
            "text": item_id, "embedding": vector}


def test_search_orders_by_cosine_similarity():
    grid = Grid()
    grid.hydrate_index([_item("near", [1.0, 0.0]), _item("far", [0.0, 1.0])])

    results = grid.search([0.9, 0.1], n=2)

    assert [item["id"] for _, item in results] == ["near", "far"]
    assert results[0][0] > results[1][0]


def test_search_respects_n_and_source_filter():
    grid = Grid()
    grid.hydrate_index([
        _item("a", [1.0, 0.0], source="notes"),
        _item("b", [0.9, 0.1], source="journal"),
        _item("c", [0.8, 0.2], source="notes"),
    ])

    assert len(grid.search([1.0, 0.0], n=1)) == 1
    only_notes = grid.search([1.0, 0.0], n=5, source_filter="notes")
    assert [item["id"] for _, item in only_notes] == ["a", "c"]
    assert grid.search([1.0, 0.0], source_filter="missing") == []


def test_search_on_empty_grid_returns_nothing():
    assert Grid().search([1.0, 0.0]) == []


def test_search_never_opens_a_file(monkeypatch):
    """The whole point: a warm grid answers without any disk access."""
    grid = Grid()
    grid.hydrate_index([_item("a", [1.0, 0.0]), _item("b", [0.0, 1.0])])

    def refuse(*_args, **_kwargs):
        raise AssertionError("search opened a file")

    monkeypatch.setattr(builtins, "open", refuse)
    assert grid.search([1.0, 0.0])[0][1]["id"] == "a"


def test_hydration_keeps_in_memory_items():
    grid = Grid()
    grid.add_index_item(_item("a", [1.0, 0.0]))

    grid.hydrate_index([_item("a", [0.0, 1.0]), _item("b", [0.5, 0.5])])

    assert grid.index_count() == 2
    assert grid.search([1.0, 0.0])[0][1]["id"] == "a"


def test_zero_vector_does_not_divide_by_zero():
    grid = Grid()
    grid.hydrate_index([_item("a", [1.0, 0.0])])

    assert grid.search([0.0, 0.0]) == []


def test_dirty_tracking_round_trip():
    grid = Grid()
    grid.add_srs_item({"id": "abc-001", "front": "f", "reviews": []})
    assert grid.pending(SRS) and not grid.pending(INDEX)

    taken = grid.take_dirty()
    assert taken == {SRS} and not grid.pending(SRS)

    grid.restore_dirty(taken)
    assert grid.pending(SRS)


def test_merge_prefers_the_card_with_more_reviews():
    grid = Grid()
    grid.add_srs_item({"id": "abc-001", "category": "abc", "front": "local",
                       "back": "b", "reviews": [{"date": "2026-01-01"}]})

    grid.merge_srs({}, [
        {"id": "abc-001", "category": "abc", "front": "disk", "back": "b",
         "reviews": [{"date": "2026-01-01"}, {"date": "2026-01-02"}]},
    ])

    assert grid.srs_item("abc-001")["front"] == "disk"


def test_merge_renumbers_instead_of_dropping_a_colliding_card():
    grid = Grid()
    grid.add_srs_item({"id": "abc-001", "category": "abc", "front": "local",
                       "back": "b", "reviews": []})

    grid.merge_srs({}, [
        {"id": "abc-001", "category": "abc", "front": "other process",
         "back": "b", "reviews": []},
    ])

    fronts = sorted(item["front"] for item in grid.srs_items())
    assert fronts == ["local", "other process"]
    assert grid.srs_item("abc-001")["front"] == "other process"
    assert grid.srs_item("abc-002")["front"] == "local"


def test_query_cache_is_bounded():
    grid = Grid()
    for index in range(grid._query_cache_size + 10):
        grid.remember_vector(f"q{index}", [float(index)])

    assert len(grid._query_cache) == grid._query_cache_size
    assert grid.cached_vector("q0") is None
    assert grid.cached_vector("q73") == [73.0]
