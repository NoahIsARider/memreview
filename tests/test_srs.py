from memreview import srs


def test_overdue_cards_remain_due_after_reopening_store(store, monkeypatch):
    from memreview import runtime

    dates = {"past": "2026-12-01", "today": "2026-12-02",
             "future": "2026-12-03", "finished": "graduated"}
    for item_id, scheduled in dates.items():
        store.grid.add_srs_item({"id": item_id, "category": "notes", "front": item_id,
                                 "back": "answer", "reviews": [], "next_review": scheduled})
    store.flush()
    runtime.reset()
    monkeypatch.setattr(srs, "today_str", lambda: "2026-12-02")

    assert {item["id"] for item in srs.due()} == {"past", "today"}
    assert srs.stats() == {"total": 4, "due_today": 2, "graduated": 1}
