# MCP Transport, Librarian Wiki & External Hook Boundary

| Relation | Links |
| --- | --- |
| Owns code | `yaw/mcp_server.py`, `yaw/wiki/*.py` |
| Rules | [FOUNDATIONAL.md](../FOUNDATIONAL.md), [AGENTS.md](../AGENTS.md) |
| Peers | [architecture.md](architecture.md), [retrieval-math.md](retrieval-math.md), [roadmap.md](roadmap.md) |

## 1. Streamable HTTP MCP Contract (`yaw/mcp_server.py`)

`yaw daemon` runs `FastMCP("yaw", instructions=...)` on loopback (`http_host = "127.0.0.1"`, `http_port = 13306`, `http_path = "/mcp"`). `_LoopbackGuardMiddleware` validates `Host` and `Origin` headers prior to dispatch (rejecting non-loopback or duplicate headers with HTTP `403`).

### Operational & Internal Control Routes
- `/healthz`: Process liveness probe (`200`).
- `/readyz?wait=<sec>`: Blocks up to `<sec>` until initial indexing completes or fails (`200` ready / `503` booting/error).
- `/status`: JSON `DaemonStatus` (non-blocking, secrets redacted); both `GET /status` and `yaw://status` also report in-RAM `wiki_cards` and `raw_docs` counts and compact redacted `optimization` status when `dspy_status.json` is present.
- `POST /_internal/stop`, `POST /_internal/recall`, `POST /_internal/qa`: Loopback internal control/CLI routes authenticated by `X-Yaw-Control-Token` matching `.yaw/control.token` (`0o600`) via `hmac.compare_digest` (HTTP `403` on missing/mismatch; `YawRuntimeError` codes mapped to HTTP `400`/`409`/`503` JSON `{code, error}`). `/_internal/recall` delegates `{"query", "top_k"}` (`1..MAX_RECALL_TOP_K`, `20`) to `arecall_payload`; `/_internal/qa` delegates `{"question"}` to `aask_runtime` (`{question, answer, turns, citations}`).

### `4 + 4` Librarian MCP Surface

| Kind | Name / URI | Contract |
| --- | --- | --- |
| Tool | `recall(query, top_k=5)` | Zero-LLM `M_EPIC4_KEFF` recall returning verified disk slips, stale drift flags on drifted `wiki:` cards, `card_queued` (`scout: queued`), and `ToolResult` (`structured_content`). |
| Tool | `expand_neighbors(chunk_id, top_k=6)` | Expands citation, PMI, lexical, semantic, and same-AST-island neighbors for `chunk_id`. |
| Tool | `read_chunk(chunk_id)` | Hydrates exact verified `[start_line, end_line]` slice for `chunk_id`. |
| Tool | `write(slug, title, body, target="wiki", source_chunk_ids=None, kind="note", wait_for_sync=True)` | Atomically writes a Markdown note under `wiki_root` (`target="wiki"`, validating `source_chunk_ids` fingerprints against disk) or `raw_root` (`target="raw"`, rejecting non-empty `source_chunk_ids`), and optionally waits for CocoIndex reload. |
| Resource | `yaw://status` | Live `DaemonStatus` JSON snapshot. |
| Resource | `yaw://wiki` | Sorted index of all valid wiki cards under `wiki_root`. |
| Resource | `yaw://wiki/{slug*}` | Raw Markdown card with YAML provenance frontmatter. |
| Resource | `yaw://chunk/{chunk_id}` | Verified exact JSON chunk slip for `chunk_id`. |

`qa` and `lint` remain CLI-only (`yaw qa`, `yaw lint`; `qa` is intentionally absent from the public `4 + 4` MCP surface). Setting `qa_model = ""` runs the daemon in strict Tier-0 zero-SLM mode (`0` chat completion calls; background wiki scouting disabled, and `/_internal/qa` raises `[MODEL_ERROR]`).

## 2. Provenance-Verified SKOS-Bridging Markdown Wiki (`yaw/wiki/`)

- **Card Format (`yaw/wiki/cards.py`):** Plain UTF-8 Markdown files under `wiki_root` with YAML frontmatter (`kind`, `stale`, `updated_at`, `sources: [{rel_path, start_line, end_line, source_hash}]`) and `# <Title>` H1 heading parsed natively by CocoIndex `CodeSource` + `render_match`. Raw notes under `raw_root` use plain Markdown + optional `kind` metadata via `write_raw_note`.
- **Collision-Safe Indexing:** Indexed alongside `corpus_root` under `wiki:<rel_path>` and `raw:<rel_path>` so wiki and raw filenames can never collide with repository files. `is_wiki_card_synced` (`yaw/runtime/scout.py`) queries `chunks` by `rel_path` cleanly during live updates.
- **Read-Time Drift & `yaw lint` (`yaw/wiki/lint.py`):** Both `yaw lint` and every read surface (`arecall_payload`, `alexical_grep_payload`, `aexpand_neighbors_payload`, `aread_chunk_payload`, `write_wiki_and_sync`, and `YawRuntime`-delegated `yaw/qa.py` `make_qa_tools` / `ask_question` / `aask_runtime`) share `find_stale_card_sources` / `verify_wiki_passages_freshness` to check `wiki:` card `sources` against physical disk via `verify_source_fingerprint`. Read surfaces flag drifted `wiki:` cards `stale_on_disk=True` (`text=""`, `[STALE ON DISK]`) even in Tier-0 (`qa_model = ""`), `ask_question` rejects citations to drifted `wiki:` cards (`CONSISTENCY_ERROR`), and `yaw lint` exits `1` on drift (`INVALID_CARD` on malformed YAML) while **never mutating cards or SQLite**.
- **Lazy SKOS-Bridging Background Scout (`yaw/wiki/scout.py` + `yaw/runtime/`):**
  - When `live=True`, `wiki_root` is active, `qa_model != ""`, and `enable_scout` is not `False`, `arecall_payload` (unless `allow_scout=False`) deduplicates queries per `index_generation` and enqueues non-blocking background scouting (`rt.scout_queue`) on weak `log_bf <= 0.0`, incomplete `coverage < 0.5` with `next_candidates`, or stale `wiki:` hits accompanied by fresh evidence.
  - `build_scout_predictor` constructs bare `dspy.Predict(ScoutCardSignature)`, optionally loading a validated `.yaw/compiled_scout.json` (`compiled_scout_path`) and decoupling its LM (`set_lm(None)`). `ScoutCardSignature` outputs `slug`, `pref_label` (`# <pref_label>`), `alt_labels` (`**Aliases (\`skos:altLabel\`):** ...`), `related_titles` (`**Related (\`skos:related\`):** ...`), `kind` (`concept | synthesis | contradiction`), and `[chunk_id=<int>]`-grounded `body` (or `ABSTAIN`) — zero new SQLite tables or retired ontology dependencies (`rdflib`, `OWL 2 RL`).
  - `prepare_scout_context` hydrates fresh passages + `next_candidates`, collects `existing_slugs`, and grounds `source_titles` strictly from `index.doc_titles`. `evaluate_scout_prediction` rejects hallucinated `[chunk_id=<int>]` spans and restricts `related_titles` strictly to verified H1 titles in `source_titles` (defaulting to cited doc H1s when non-empty) so `build_citation_graph` creates real `wiki: -> corpus` edges on reconciliation; fresh existing cards are never overwritten on slug collision (`is_wiki_card_stale_on_disk`).
  - `wait_for_scout_idle(rt, timeout=...)` drains `rt.scout_queue`, fails fast on worker errors, and awaits `rt.reconcile_waiters` until `is_wiki_card_synced` (`yaw/runtime/scout.py`) confirms every scout-written `rel_path` is live in `RetrievalIndex`; `reload_scout_predictor(rt, ...)` hot-swaps `.yaw/compiled_scout.json` on `rt`.

## 3. External Session-Log Projection Boundary

`yaw` stays strictly a filesystem + SQLite + MCP Librarian and does **not** import or couple to any specific agent harness plugin. Persistent session memory works through clean data-mutation composition:

1. An external harness `Stop` hook projects completed session logs into clean, redacted Markdown files (`decision` / `dead-end` / `postmortem`, never raw JSONL dumps) inside a watched directory.
2. CocoIndex's incremental file watcher indexes those projected notes naturally without special-case ingestion code in `yaw/`.
3. Corpus source files on disk remain authoritative ground truth; historical session notes never override `source_hash`-verified disk code or docs.
