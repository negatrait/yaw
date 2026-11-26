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
| Tool | `recall(query, top_k=5)` | Zero-LLM `M_EPIC4_KEFF` recall returning verified disk slips, stale drift flags on drifted `wiki:` cards, `card_queued` (`scout: queued`), and `ToolResult` (`structured_content`). |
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
- **Read-Time Drift & `yaw lint` (`yaw/wiki/lint.py`):** Both `yaw lint` and every read surface (`arecall_payload`, `recall_once_payload`, `aexpand_neighbors_payload`, `aread_chunk_payload`, and `yaw/qa.py` `make_qa_tools` / `ask_question`) share `find_stale_card_sources` / `verify_wiki_passages_freshness` to check `wiki:` card `sources` against physical disk via `verify_source_fingerprint`. Read surfaces flag drifted `wiki:` cards `stale_on_disk=True` (`text=""`, `[STALE ON DISK]`) even in Tier-0 (`qa_model = ""`), `ask_question` rejects citations to drifted `wiki:` cards (`CONSISTENCY_ERROR`), and `yaw lint` exits `1` on drift (`INVALID_CARD` on malformed YAML) while **never mutating cards or SQLite**.
- **Lazy Background Scout (`yaw/wiki/scout.py` + `yaw/runtime.py`):** When `live=True`, `wiki_root` is active, and `qa_model != ""`, `arecall_payload` deduplicates queries per `index_generation` and queues background scouting on low `log_bf`, incomplete `coverage < 0.5` with hydrated `next_candidates`, or stale `wiki:` hits accompanied by fresh evidence. The worker passes `existing_slugs`, validates inline `[chunk_id=<int>]` citations strictly against fresh context (rejecting hallucinated IDs), binds cited sources, and refuses to overwrite fresh existing cards on slug collision (refreshing only stale cards).

## 3. External Session-Log Projection Boundary

`yaw` stays strictly a filesystem + SQLite + MCP Librarian and does **not** import or couple to any specific agent harness plugin. Persistent session memory works through clean data-mutation composition:

1. An external harness `Stop` hook projects completed session logs into clean, redacted Markdown files (`decision` / `dead-end` / `postmortem`, never raw JSONL dumps) inside a watched directory.
2. CocoIndex's incremental file watcher indexes those projected notes naturally without special-case ingestion code in `yaw/`.
3. Corpus source files on disk remain authoritative ground truth; historical session notes never override `source_hash`-verified disk code or docs.
