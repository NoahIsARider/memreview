# memreview 🧠

**Local-first Markdown memory with spaced-repetition review for AI agents.**

Your agent's memory should do more than store and retrieve — it should
*remember*, which means it must also **review**. memreview combines three ideas:

1. **Markdown is the source of truth.** Memories are plain `.md` files you can
   read, edit, and version — no database, no lock-in, no vendor.
2. **Local semantic search.** Files are embedded with a local embedding model
   (Ollama by default) into an incremental, filterable index. Private by
   design — embeddings never leave your machine.
3. **Ebbinghaus spaced repetition.** Memories that are never revisited decay.
   memreview schedules every item on a 1 → 3 → 7 → 14 → 30 day curve and
   actively pushes due items back into your (or your agent's) attention —
   so long-term memory is *maintained*, not just stored.

Built from a memory system that has run continuously for a year in a real
agent workspace (daily notes, long-term memory file, skill library, and a
knowledge base all indexed and reviewed together).

## Why another memory tool?

The "store + retrieve" half of agent memory is crowded (mem0, EverOS, Basic
Memory...). The **review** half is empty: no mainstream tool schedules memory
revision on a forgetting curve. Retrieval only finds what you search for;
repetition is what actually moves information into long-term memory. memreview
is built around that gap.

## Quick start

```bash
pip install -e .            # or: pip install numpy && clone this repo

export MEMREVIEW_HOME=~/.memreview   # optional; defaults here
memreview index             # embed all .md files under $MEMREVIEW_HOME/notes
memreview search "what was the OOM experiment setup?"
memreview add "ML" "WAL vs DELETE" "SQLite WAL: 10-100x faster concurrent writes" "wal_mode=wal"
memreview review            # show items due today (Ebbinghaus schedule)
memreview review <id> y     # mark correct → next interval
memreview review <id> n     # mark wrong → reschedule tomorrow
```

### Point it at your own notes

```bash
export MEMREVIEW_SOURCES="$HOME/notes:$HOME/journal:$HOME/skills"
memreview index
memreview search "meeting notes about the budget" --source journal
```

### Session continuity for agents

```bash
memreview save --task "switching from experiment A to paper writing"
memreview save --reset                      # full pre-reset dump
memreview restore                           # session-start summary
memreview restore --full
memreview restore --search "what was I doing with the GPU server"
```

## MCP server — plug memreview into any agent

`memreview-mcp` exposes the whole memory (search / write / daily notes /
context snapshots / SRS review) as **MCP tools**, so Claude Desktop, Claude
Code, Cursor, Trae or any MCP client can *use* your memory directly — and
more importantly, *review* it on the forgetting curve.

**Local-first:** the server runs on your own machine over stdio and only
touches files under `MEMREVIEW_HOME`. No cloud, no network, no vendor.

### Install

```bash
pip install -e ".[mcp-server]"     # installs memreview-mcp + MCP SDK
```

### Connect a client

**Claude Code** (in your project dir):

```bash
claude mcp add memreview -- memreview-mcp
```

**Claude Desktop** — add to `claude_desktop_config.json` → `mcpServers`:

```json
{
  "mcpServers": {
    "memreview": {
      "command": "memreview-mcp"
    }
  }
}
```

**Cursor** — add to `.cursor/mcp.json`:

```json
{
  "mcpServers": {
    "memreview": {
      "command": "memreview-mcp"
    }
  }
}
```

Trae works the same way (command + args in its MCP settings). If the
`memreview-mcp` binary isn't on your PATH, use
`python -m memreview.mcp_server` as the command (on Windows, prefix with
`cmd /c` if needed).

### Tools exposed

| tool | does |
|---|---|
| `status` | overview: home, sources, index, SRS stats |
| `memory_search(q, n, source)` | semantic search over indexed notes |
| `memory_write(filename, content)` | write/append a note under `notes/` |
| `memory_daily(content)` | append to today's `notes/YYYY-MM-DD.md` |
| `memory_read(path)` | read a note (path-traversal safe) |
| `context_save(task, kind)` | snapshot current context |
| `context_restore(full)` | latest snapshot summary / full dump |
| `contexts_list()` | list saved snapshots |
| `srs_add(category, front, back, example)` | add a flashcard |
| `srs_due()` | items due today (forgetting-curve push) |
| `srs_review(item_id, correct)` | grade a review |
| `srs_stats()` | SRS totals |
| `index_rebuild()` | re-embed changed files |

## How it works

```
   Markdown files              ← the durable record, human-readable
   notes/ journal/ skills/
             │  index: embed each 800-char chunk once (incremental)
             ▼
   ┌──────────────────────── in-memory grid ────────────────────────┐
   │  chunks + embeddings   cards + review history   query cache    │
   │  one normalised matrix — search, due, stats answer from here   │
   └──────────────────────────────┬────────────────────────────────┘
        data pump (every 0.5s)    │    atomic write + mtime merge
                                  ▼
                     index.json        srs/items.json
```

- **Reads never touch disk.** Search runs one matrix multiply over the
  embeddings held in memory, so the thousandth query in a session costs the
  same as the first. `due` and `stats` are dictionary scans, not file parses.
- **Writes are deferred.** `add` and `review` update the grid and mark it
  dirty; a background pump persists it. A mutation returns before the file is
  written, and the pump merges anything another process wrote in the meantime
  (a review recorded by the CLI is never lost by a running MCP server).
- **Files stay the truth.** The pump writes atomically (temp file plus rename),
  the grid is rebuilt from disk on every start, and `memreview flush` forces
  the write when a shell script is about to read the JSON.
- **Incremental indexing** — only new chunks are embedded (id = hash of
  source+name+chunk).
- **Chunking** — long files are split into 800-char overlapping windows so a
  search can find a needle in a haystack.
- **Filterable** — each source directory becomes a tag (`--source`).
- **Zero servers** — a Python package plus Ollama (or any `/api/embeddings`
  endpoint you point `MEMREVIEW_EMBED_URL` at).

### Architecture, in five lines

```
Style: space-based transfer at process scale — in-memory grid, no store in the read path.
Drivers: latency of repeated queries, one binary serving both CLI and MCP clients.
Given up: cross-process consistency is eventual (one flush interval), no distributed grid.
Boundaries: only grid.py holds state; indexer.py and srs.py are facades; only writers.py knows the file shape.
Re-evaluate if: the corpus stops fitting in memory, or more than a handful of processes write at once.
```

## Configuration (all via env vars)

| variable | default | meaning |
|---|---|---|
| `MEMREVIEW_HOME` | `~/.memreview` | index, contexts, SRS store |
| `MEMREVIEW_SOURCES` | `$HOME/notes` | colon-separated dirs of `.md` files |
| `MEMREVIEW_EMBED_URL` | `http://localhost:11434/api/embeddings` | embedding endpoint |
| `MEMREVIEW_EMBED_MODEL` | `nomic-embed-text` | embedding model |
| `MEMREVIEW_TZ_OFFSET_HOURS` | `8` | SRS day boundary |
| `MEMREVIEW_FLUSH_INTERVAL_S` | `0.5` | pump interval, i.e. the crash window |

## Project layout

```
memreview/
├── memreview/
│   ├── grid.py       # in-memory working set: chunks, cards, query cache
│   ├── readers.py    # cold-start hydration (disk → grid)
│   ├── writers.py    # atomic persistence (grid → disk)
│   ├── pump.py       # background data pump, mtime-guarded merge
│   ├── runtime.py    # deployment manager: one grid + pump per process
│   ├── indexer.py    # facade: embed, index, search
│   ├── srs.py        # facade: spaced-repetition engine (1/3/7/14/30 days)
│   ├── context.py    # context snapshots: save / restore / reset dumps
│   ├── mcp_server.py # `memreview-mcp` — MCP server (stdio, local-first)
│   ├── cli.py        # `memreview` command
│   └── config.py     # env-driven paths & embedding config
├── benchmark/        # AgentForget retention benchmark
├── tests/
│   ├── test_grid.py      # grid behaviour, no disk in the read path
│   ├── test_pump.py      # deferred writes, atomic files, merges
│   ├── test_facade.py    # srs/indexer API and runtime lifecycle
│   └── test_mcp_server.py # end-to-end MCP client test (isolated HOME)
├── pyproject.toml
└── LICENSE
```

## Roadmap

- [x] Semantic index + incremental embedding
- [x] Context snapshots (task-switch & pre-reset)
- [x] SRS review engine (Ebbinghaus schedule)
- [x] MCP server (`memreview-mcp`) for agents that speak MCP
- [ ] OpenAI-compatible embedding client (beyond raw JSON endpoint)
- [ ] `memreview import` from Obsidian / logseq folders
- [ ] Review CLI with inline grading prompts

## License

MIT

### Import an Obsidian vault

```sh
memreview import-obsidian ~/my-vault --name research --dry-run
memreview import-obsidian ~/my-vault --name research
memreview index
```

The importer copies Markdown, retaining front matter, tags and relative paths.
Repeat the command to bring in changed notes. Local edits that differ from
the last imported version are flagged as conflicts. The import leaves
deleted source notes in place and preserves existing SRS records.
