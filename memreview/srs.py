"""Spaced-repetition review engine (Ebbinghaus schedule).

Intervals default to 1 → 3 → 7 → 14 → 30 days; after the last interval an
item "graduates". This is what makes memreview a *memory* system rather than
just a search index: memories that are not reviewed decay, so the engine
actively pushes due items back into your (or your agent's) attention.

Cards live in the grid, so a review is a memory update plus a dirty mark; the
pump writes the file. Reading is free: `due` and `stats` never touch disk.
"""
import os
from datetime import datetime, timedelta, timezone

from . import runtime

DEFAULT_INTERVALS = [1, 3, 7, 14, 30]
TZ_OFFSET = int(os.environ.get("MEMREVIEW_TZ_OFFSET_HOURS", "8"))
TIMEZONE = timezone(timedelta(hours=TZ_OFFSET))


def today_str():
    return datetime.now(TIMEZONE).strftime("%Y-%m-%d")


def _grid():
    return runtime.get_runtime().grid


def _intervals(grid):
    return grid.srs_intervals() or DEFAULT_INTERVALS


def add(category, front, back, example=""):
    """Add an item; first review scheduled for tomorrow."""
    grid = _grid()
    if not grid.srs_intervals():
        grid.set_srs_intervals(DEFAULT_INTERVALS)
    prefix = category[:4].lower() if category else "item"
    existing = [i for i in grid.srs_items() if i["id"].startswith(prefix)]
    nid = f"{prefix}-{len(existing)+1:03d}"
    item = {
        "id": nid,
        "category": category,
        "front": front,
        "back": back,
        "example": example,
        "reviews": [],
        "next_review": (datetime.now(TIMEZONE) + timedelta(days=1)).strftime("%Y-%m-%d"),
    }
    grid.add_srs_item(item)
    return dict(item)


def _is_due(item, today):
    scheduled = item.get("next_review")
    return isinstance(scheduled, str) and scheduled != "graduated" and scheduled <= today


def due():
    """Items scheduled for today or an earlier date."""
    today = today_str()
    return [i for i in _grid().srs_items() if _is_due(i, today)]


def stats():
    items = _grid().srs_items()
    today = today_str()
    return {
        "total": len(items),
        "due_today": sum(1 for i in items if _is_due(i, today)),
        "graduated": sum(1 for i in items if i.get("next_review") == "graduated"),
    }


def review(item_id, correct=True):
    """Advance an item after review. `correct=False` reschedules to tomorrow."""
    grid = _grid()
    intervals = _intervals(grid)
    item = grid.srs_item(item_id)
    if item is None:
        return None
    reviews = list(item.get("reviews") or [])
    if not correct:
        reviews.append({"date": today_str(), "interval_index": -1})
        next_review = (datetime.now(TIMEZONE) + timedelta(days=1)).strftime("%Y-%m-%d")
        return grid.update_srs_item(item_id, reviews=reviews, next_review=next_review)

    count = len([r for r in reviews if r.get("interval_index", -1) >= 0])
    reviews.append({"date": today_str(), "interval_index": count})
    if count < len(intervals):
        days = intervals[count]
        next_review = (datetime.now(TIMEZONE) + timedelta(days=days)).strftime("%Y-%m-%d")
    else:
        next_review = "graduated"
    return grid.update_srs_item(item_id, reviews=reviews, next_review=next_review)


def format_due(items):
    if not items:
        return "🎉 Nothing due today."
    lines = [f"📚 {len(items)} item(s) due today:"]
    for i, item in enumerate(items, 1):
        lines.append(f"\n[{i}] {item['category']} — {item['front']}")
        lines.append(f"    {item['back']}")
        if item.get("example"):
            lines.append(f"    e.g. {item['example']}")
        lines.append(f"    (id: {item['id']})")
    return "\n".join(lines)
