"""Configuration — everything is overridable via environment variables."""
import os
import re

# Root data directory (index, contexts, SRS store)
HOME = os.environ.get("MEMREVIEW_HOME", os.path.expanduser("~/.memreview"))
INDEX_FILE = os.environ.get("MEMREVIEW_INDEX", os.path.join(HOME, "index.json"))
CONTEXT_DIR = os.path.join(HOME, "contexts")
SRS_FILE = os.environ.get("MEMREVIEW_SRS", os.path.join(HOME, "srs", "items.json"))
NOTES_DIR = os.path.join(HOME, "notes")

# How often the data pump persists dirty grid sides, in seconds. This is the
# crash window: at most one interval of writes can be lost.
FLUSH_INTERVAL_S = float(os.environ.get("MEMREVIEW_FLUSH_INTERVAL_S", "0.5"))

# Embedding backend (Ollama by default; point MEMREVIEW_EMBED_URL at any
# OpenAI-compatible /api/embeddings endpoint that accepts {"model","prompt"})
EMBED_URL = os.environ.get("MEMREVIEW_EMBED_URL", "http://localhost:11434/api/embeddings")
EMBED_MODEL = os.environ.get("MEMREVIEW_EMBED_MODEL", "nomic-embed-text")

# Index sources: separated by os.pathsep (';' on Windows, ':' elsewhere) —
# a list of directories whose .md files are indexed. Each top-level directory
# name becomes the item's "source" tag.
# Default: the notes directory under MEMREVIEW_HOME.
_DRIVE_LETTER = re.compile(r"^[A-Za-z]:")


def _split_sources(raw):
    """Split a source list, tolerating a POSIX-style colon list on Windows.

    A drive letter ("C:\\notes") must not be read as a separator, which is why
    the platform separator wins and the colon form is only accepted when no
    segment looks like a drive.
    """
    raw = raw.strip()
    if not raw:
        return []
    parts = [part.strip() for part in raw.split(os.pathsep) if part.strip()]
    posix_habit = os.pathsep == ";" and len(parts) == 1 and ":" in raw
    if posix_habit and not _DRIVE_LETTER.match(raw):
        parts = [part.strip() for part in raw.split(":") if part.strip()]
    return parts


def get_sources():
    raw = os.environ.get("MEMREVIEW_SOURCES", "")
    sources = _split_sources(raw)
    return sources or [NOTES_DIR]


def ensure_dirs():
    for d in (HOME, CONTEXT_DIR, os.path.dirname(SRS_FILE), NOTES_DIR):
        os.makedirs(d, exist_ok=True)
