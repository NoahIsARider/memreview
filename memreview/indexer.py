"""Semantic indexer — embed Markdown files and search them locally.

Indexes every .md file under the configured source directories. Each source
directory's basename becomes the item's `source` tag, so you can filter by
kind (e.g. notes/, skills/, journal/). Embeddings are computed locally via
Ollama by default; incremental (only new/changed files are embedded).

Both halves run against the in-memory grid: search never parses index.json,
and the chunks added by an index run are persisted by the pump.
"""
import glob
import hashlib
import json
import os
import sys
import time
import urllib.request

from . import config, runtime


def _log(message):
    """Progress goes to stderr: this code also runs inside the stdio MCP
    server, where anything on stdout corrupts the JSON-RPC stream."""
    sys.stderr.write(message + "\n")


# ─── Embedding ─────────────────────────────────────────────

def embed(text, retries=2):
    """Get an embedding from the configured endpoint (Ollama by default)."""
    data = json.dumps({"model": config.EMBED_MODEL, "prompt": text[:2000]}).encode()
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(
                config.EMBED_URL, data=data,
                headers={"Content-Type": "application/json"})
            return json.loads(urllib.request.urlopen(req, timeout=30).read())["embedding"]
        except Exception:
            if attempt < retries:
                time.sleep(1)
                continue
            raise


def make_item_id(source, name):
    return hashlib.md5(f"{source}:{name}".encode()).hexdigest()[:16]


def chunk_text(text, max_chars=800, overlap=100):
    """Split long text into overlapping chunks for better embedding."""
    if len(text) <= max_chars:
        return [text]
    chunks, start = [], 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        chunks.append(text[start:end])
        start += max_chars - overlap
    return chunks


# ─── Snapshot and search ───────────────────────────────────

def load_index():
    """The index as the grid currently holds it (no disk read)."""
    grid = runtime.get_runtime().grid
    return {
        "items": grid.index_items(),
        "meta": {**grid.index_meta, "total": grid.index_count()},
    }


def search(query, n=8, source_filter=None):
    """Semantic search over the in-memory grid; optional source tag filter."""
    grid = runtime.get_runtime().grid
    if grid.index_count() == 0:
        return []
    return grid.search(_query_vector(grid, query), n=n, source_filter=source_filter)


def _query_vector(grid, query):
    """Embed once per distinct query, then answer from the grid's cache."""
    cached = grid.cached_vector(query)
    if cached is not None:
        return cached
    vector = embed(query)
    grid.remember_vector(query, vector)
    return vector


def format_results(results):
    lines = []
    for i, (score, item) in enumerate(results):
        lines.append(f"[{i+1}] ({score*100:.0f}%) {item.get('source')}/{item.get('name')}")
        lines.append(f"    {item.get('text', '')[:150]}")
    return "\n".join(lines)


# ─── Indexing ──────────────────────────────────────────────

def index_sources():
    """(Re)index all configured sources. Returns (new_items, total_items)."""
    store = runtime.get_runtime()
    grid = store.grid
    total_new = 0

    for src_dir in config.get_sources():
        if not os.path.isdir(src_dir):
            _log(f"  (skip: {src_dir} does not exist)")
            continue
        source = os.path.basename(os.path.normpath(src_dir))
        files = sorted(glob.glob(f"{src_dir}/**/*.md", recursive=True))
        _log(f"📄 {source} — {len(files)} markdown files")
        for fpath in files:
            fname = os.path.relpath(fpath, src_dir)
            try:
                with open(fpath, encoding="utf-8", errors="ignore") as f:
                    content = f.read()
            except OSError as exc:
                _log(f"    ✗ {fname}: {exc}")
                continue
            if not content.strip():
                continue
            added = _index_file(grid, source, fname, content)
            if added:
                _log(f"    + {fname} ({added} chunk(s))")
            total_new += added

    store.flush()
    return total_new, grid.index_count()


def _index_file(grid, source, name, content):
    """Embed one file (possibly chunked); returns count of new chunks."""
    added = 0
    for i, chunk in enumerate(chunk_text(content)):
        item_id = make_item_id(source, f"{name}.{i}")
        if grid.has_index_item(item_id):
            continue
        try:
            vector = embed(chunk)
        except Exception as exc:  # noqa: BLE001 - one bad chunk must not stop the run
            _log(f"    ✗ {name}[{i}]: {exc}")
            continue
        grid.add_index_item({
            "id": item_id, "source": source, "name": name,
            "type": "note", "text": chunk[:500], "embedding": vector,
        })
        added += 1
    return added
