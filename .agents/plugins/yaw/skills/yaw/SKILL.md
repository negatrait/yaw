---
name: yaw
description: >-
  Grounded codebase and corpus recall, multi-hop retrieval, and provenance-verified
  Markdown Librarian workflows via YAW's MCP surface and CLI. Use when searching
  indexed repos or docs without hallucinations, checking chunk provenance,
  reading or writing wiki notes, running yaw recall/qa/lint, or diagnosing
  YAW daemon readiness errors.
---

# YAW Librarian Workflow

YAW treats files on disk as the sole ground truth. `.yaw/yaw.db` stores only pointer spans, `source_hash` digests, vectors, lexical tokens, and graphs.

## Task Decision Matrix

| Need | Primary Interface | Fallback / CLI |
| :--- | :--- | :--- |
| Search codebase or indexed corpus | MCP tool `recall(query, top_k=5)` | `uv run --locked yaw recall "<query>" --top-k 5` |
| Follow citation / PMI / AST neighbors | MCP tool `expand_neighbors(chunk_id, top_k=6)` | `yaw` MCP or `yaw qa` |
| Read exact verified disk lines | MCP tool `read_chunk(chunk_id)` | Resource `yaw://chunk/{chunk_id}` |
| Record synthesis or raw session note | MCP tool `write(slug, title, body, target, source_chunk_ids, kind)` | Plain Markdown under `wiki_root` / `raw_root` |
| Check daemon health and chunk count | Resource `yaw://status` | `uv run --locked yaw daemon status` |
| List or inspect wiki cards | Resources `yaw://wiki`, `yaw://wiki/{slug*}` | `uv run --locked yaw lint` |
| Multi-hop ReAct QA with citations | `uv run --locked yaw qa "<question>"` | Tier-1 SLM only (`qa_model != ""`) |
| Inspect or update configuration | `uv run --locked yaw config show` | `uv run --locked yaw config set <key> <val>` |

## Core Verification Rules

1. **Verify Readiness First:** Check `yaw://status` or `uv run --locked yaw daemon status` before issuing retrieval queries. `yaw recall` and `yaw qa` fail fast with `[NOT_READY]` when the daemon is stopped; start it with `uv run --locked yaw daemon start`.
2. **Respect Disk Provenance:** Every retrieved slip carries `[chunk_id=<int>]`, line bounds, and a `source_hash`. If a result is flagged `stale_on_disk` (`[STALE ON DISK]`), re-read the physical file or refresh the wiki card rather than citing stale prose.
3. **Ground Wiki Notes:** When calling `write(..., target="wiki")`, pass exact `source_chunk_ids` from prior `recall`, `expand_neighbors`, or `read_chunk` results so the card stores verifiable `source_hash` receipts and clears `uv run --locked yaw lint` (use `target="raw"` without `source_chunk_ids` for raw/session notes).
4. **Tier-0 vs Tier-1:** Setting `qa_model = ""` runs zero-LLM retrieval (`recall`, `expand_neighbors`, `read_chunk`, `write`, and MCP resources all work with zero chat model calls). `yaw qa` and background wiki scouting require a configured chat endpoint.

## Error Recovery

| Code | Cause | Recovery Action |
| :--- | :--- | :--- |
| `[NOT_READY]` | Daemon stopped or initial sync incomplete | Start with `uv run --locked yaw daemon start`; poll `/readyz?wait=30` |
| `[BUSY]` | Workspace lock held or query queue full | Check `yaw daemon status` for existing process or retry after queue drains |
| `[MODEL_ERROR]` | `qa_model` unset, unreachable, or ungrounded citation | Check `[inference]` in `yaw.toml` and endpoint auth (`YAW_API_KEY`) |
| `INVALID_CARD` | Malformed YAML frontmatter in `wiki_root` card | Fix frontmatter fields (`kind`, `sources`) and re-run `uv run --locked yaw lint` |
