"""Test fixtures — every test gets its own isolated store.

Environment is set before memreview is imported so config.py reads a temp
home, and the pump interval is pushed out of the way (the tests drive
``flush()`` explicitly instead of waiting on a timer).
"""
import os
import tempfile

os.environ.setdefault("MEMREVIEW_HOME", tempfile.mkdtemp(prefix="memreview-tests-home-"))
os.environ.setdefault("MEMREVIEW_FLUSH_INTERVAL_S", "3600")

import pytest


@pytest.fixture()
def store(tmp_path):
    """A runtime bound to a throwaway store; torn down after the test."""
    from memreview import config, runtime

    config.HOME = str(tmp_path)
    config.NOTES_DIR = str(tmp_path / "notes")
    config.CONTEXT_DIR = str(tmp_path / "contexts")
    config.INDEX_FILE = str(tmp_path / "index.json")
    config.SRS_FILE = str(tmp_path / "srs" / "items.json")
    config.ensure_dirs()

    active = runtime.reset()
    yield active
    runtime.shutdown()
