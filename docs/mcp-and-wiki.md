# MCP Transport, Librarian Wiki & External Hook Boundary

| Relation | Links |
| --- | --- |
| Owns code | `yaw/mcp_server.py`, `yaw/wiki/*.py` |
| Rules | [FOUNDATIONAL.md](../FOUNDATIONAL.md), [AGENTS.md](../AGENTS.md) |
| Peers | [architecture.md](architecture.md), [retrieval-math.md](retrieval-math.md), [roadmap.md](roadmap.md) |

## 1. Streamable HTTP MCP Contract (`yaw/mcp_server.py`)

`yaw daemon` runs `FastMCP("yaw", instructions=...)` on loopback (`http_host = "127.0.0.1"`, `http_port = 13306`, `http_path = "/mcp"`). `_LoopbackGuardMiddleware` validates `Host` and `Origin` headers prior to dispatch (rejecting non-loopback or duplicate headers with HTTP `403`).

### Operational Routes
- `/healthz`: Process liveness probe (`200`).
- `/readyz?wait=<sec>`: Blocks up to `<sec>` until initial indexing completes or fails (`200` ready / `503` booting/error).
- `/status`: JSON `DaemonStatus` (non-blocking, secrets redacted).
- `/_internal/stop`: Authenticated by `X-Yaw-Control-Token` matching `.yaw/control.token` (`0o600`).

### `4 + 4` Librarian MCP Surface

| Kind | Name / URI | Contract |
| --- | --- | --- |
| Tool | `recall(query, top_k=5)` | Zero-LLM `M_EPIC4_KEFF` recall returning verified disk slips + `ToolResult` (`structured_content`). |
| Tool | `expand_neighbors(chunk_id, top_k=6)` | Expands citation, PMI, lexical, semantic, and same-AST-island neighbors for `chunk_id`. |
| Tool | `read_chunk(chunk_id)` | Hydrates exact verified `[start_line, end_line]` slice for `chunk_id`. |
| Tool | `write_wiki(slug, title, body, source_chunk_ids=None, kind="note", wait_for_sync=True)` | Atomically writes a provenance-linked Markdown card under `wiki_root`, validates source fingerprints against disk, and optionally waits for CocoIndex reload. |
| Resource | `yaw://status` | Live `DaemonStatus` JSON snapshot. |
| Resource | `yaw://wiki` | Sorted index of all valid wiki cards under `wiki_root`. |
| Resource | `yaw://wiki/{slug*}` | Raw Markdown card with YAML provenance frontmatter. |
| Resource | `yaw://chunk/{chunk_id}` | Verified exact JSON chunk slip for `chunk_id`. |

`qa` and `lint` are CLI-only (`yaw qa`, `yaw lint`). Setting `qa_model = ""` runs the daemon in strict Tier-0 zero-SLM mode (`0` chat completion calls; background wiki scouting disabled).

## 2. Provenance-Verified Markdown Wiki (`yaw/wiki/`)

- **Card Format (`yaw/wiki/cards.py`):** Plain UTF-8 Markdown files under `wiki_root` with YAML frontmatter (`kind`, `stale`, `sources: [{rel_path, start_line, end_line, source_hash}]`) and `# <Title>` H1 heading parsed natively by CocoIndex `CodeSource` + `render_match`.
- **Collision-Safe Indexing:** Indexed alongside `corpus_root` under `wiki:<rel_path>` so wiki filenames can never collide with repository files. `_is_wiki_card_synced` queries `chunks` by `rel_path` cleanly during live updates.
- **Read-Only Linter (`yaw/wiki/lint.py` / `yaw lint`):** Parses frontmatter strictly (`pyyaml` failures raise `INVALID_CARD`), verifies every `source_hash` against disk via `verify_source_fingerprint` (`STALE_SOURCE` on drift, `CARD_MARKED_STALE` if `stale: true`), exits `1` on drift, and **never mutates cards or SQLite**.

## 3. External Session-Log Projection Boundary

`yaw` stays strictly a filesystem + SQLite + MCP Librarian and does **not** import or couple to any specific agent harness plugin. Persistent session memory works through clean data-mutation composition:

1. An external harness `Stop` hook projects completed session logs into clean, redacted Markdown files (`decision` / `dead-end` / `postmortem`, never raw JSONL dumps) inside a watched directory.
2. CocoIndex's incremental file watcher indexes those projected notes naturally without special-case ingestion code in `yaw/`.
3. Corpus source files on disk remain authoritative ground truth; historical session notes never override `source_hash`-verified disk code or docs.
