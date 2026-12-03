# YAW Architecture

| Relation | Links |
| --- | --- |
| Owns code | `yaw/__init__.py`, `yaw/__main__.py`, `yaw/core/*.py`, `yaw/pipeline/*.py`, `yaw/runtime/*.py`, `yaw/cli/*.py` |
| Rules | [FOUNDATIONAL.md](../FOUNDATIONAL.md), [AGENTS.md](../AGENTS.md) |
| Peers | [retrieval-math.md](retrieval-math.md), [mcp-and-wiki.md](mcp-and-wiki.md), [benchmarks.md](benchmarks.md), [roadmap.md](roadmap.md) |

## 1. Layer DAG (`L0`–`L7`)

`yaw` enforces a strict monotonic package containment DAG verified statically by AST checks plus a fresh-clone-safe monotonic Sentrux quality ratchet (`test_sentrux_quality_ratchet` via `shutil.which("sentrux")`, `_SENTRUX_MIN_REPO_QUALITY = 7018`, `_SENTRUX_MIN_YAW_QUALITY = 7216`, `0` cycles, `0` god files) in `tests/core/test_architecture.py`:

| Layer | Modules | Role & Dependency Ceiling |
| --- | --- | --- |
| `L0` | `yaw/core/` (`config.py`, `types.py`, `logger.py`, `toml_io.py`) | Python stdlib only (`0` third-party/DB/HTTP imports); frozen dataclasses, TOML/env config (`YawConfig`), atomic I/O, `FIFOLineRotatingHandler` (500-line FIFO with lock + atomic rotation). |
| `L1` | `yaw/datasets/`, `yaw/retrieval/` | NumPy/`rabitqlib`/SciPy/`sqlite3` read-only retrieval kernel + v2 dataset bundles and singleton disjoint slicing (`select_disjoint_dev_indices`). |
| `L2` | `yaw/pipeline/`, `yaw/wiki/` | CocoIndex 1.2.0 SQLite/FTS5 indexer and AST/Markdown citation extractor (`yaw/pipeline/code_graph.py` alongside `flow.py`, `targets.py`, `embedder.py`, `session.py`, `watch.py`) plus provenance-verified SKOS-bridging Markdown Librarian cards, `create_lm`, and `ScoutCardSignature` (`yaw/wiki/`). |
| `L3` | `yaw/runtime/` | Single canonical engine: async-only `runtime_lifespan` lifecycle (`lifecycle.py`), `aupdate_pipeline_once`, `FileLock` + `0o600` control token, lock-free `RetrievalIndex` reload (`state.py`, `status.py`), unified `active_queries` admission (`queue_maxsize = 32`), direct worker-thread `recall_payload_sync`/`recall_core_sync` (`recall_ops.py`), separated `queries.py`, `wiki_ops.py`, `harvest.py`, `scout.py`, `wiki_heal.py`, `tools.py`, `hook_mcp.py`, `hook_transcript.py`, lazy `run_session_hook`, Tier-0 (`qa_model = ""`). |
| `L4` | `yaw/qa.py` | Thin bare `dspy.ReAct` over shared `yrt.build_dspy_tools` (`search_passages` calls `recall_payload_sync` on worker thread; `read_react_dspy_artifact`) with inline `[chunk_id=<int>]` + `is_abstain_reply` + `wiki:` drift enforcement (`MAX_RECALL_TOP_K = 20`). |
| `L5` | `yaw/mcp_server/`, `yaw/optimize/` | FastMCP Streamable HTTP adapter (native `YawErrorMiddleware` + `HttpSecurityMiddleware`, public `4+4` MCP with `recall(..., fast=False)`, opt-in non-loopback `allowed_hosts` + Bearer auth on `/mcp` & `/status`, token-authenticated `/_internal/*` incl. `/_internal/heal` & `/_internal/consolidate`) and 4-stage `dspy.GEPA` optimizer using native `InstructionProposalSignature` over `runtime_lifespan`. |
| `L6` | `yaw/cli/` | Thin CLI dispatcher and daemon HTTP client (`--version`, `init`, `doctor`, `hooks install\|run`, `daemon`, `recall`, `qa`, `lint [--fix]`, `consolidate`, `ingest`, `optimize`, `config`), lazy-importing `yaw.optimize`, `yaw.datasets`, `yaw.mcp_server`, and `yaw.wiki`. |
| `L7` | `yaw/__main__.py` | Entrypoint (`python -m yaw`). |

Intermediate `yaw/__init__.py` stays strictly `0`-statement empty; leaf packages export explicit `_PUBLIC_API` lazy-import tables without `_`-private exports.

## 2. Plain SQLite Schema (`.yaw/yaw.db`)

CocoIndex `sqlite.mount_table_target` + custom `_FtsTableHandler` + `reconcile_index_tables` own all persistent writes across 5 plain SQLite tables (WAL mode, `0` SQLite extensions):

1. **`chunks`:** `chunk_id` ROWID PK, `rel_path`, `start_line`, `end_line`, `char_start`, `char_end`, `ast_island_start`, `ast_island_end`, `title`, CocoIndex `fingerprint_str` `source_hash`, and little-endian `<f2>` `embedding_f16 BLOB`. Stores **zero raw corpus text**.
2. **`chunk_fts`:** Contentless `FTS5` (`unicode61 remove_diacritics 1`) indexing `(title, body)` pairs in `1:1` lockstep with `chunks`.
3. **`chunk_vocab`:** Virtual `fts5vocab` (`row` mode) providing exact corpus token document counts (`df`).
4. **`rabitq_index`:** Single-row (`id = 1`) serialized 1-bit SoA `codes_blob`, `ip_norm_blob`, `mean_blob`, `d_eff_shannon`, `vec_sha256`, `source_sha256`.
5. **`citation_graph`:** Single-row (`id = 1`) `zlib`-compressed `YCG1` binary CSR graph (`graph_blob`) + `doc_titles_blob`.

## 3. Declarative Ingestion & `< 2 GiB` Streaming Build

- **Three-Root Live Watch (`yaw/pipeline/flow.py`):** `localfs.walk_dir(..., live=live)` watches `corpus_root` (a single directory or array of workspace-relative directories/files via `corpus_subpaths`, with checked-in [yaw.toml](../yaw.toml) indexing this repo's source, docs, `.agents`, and scripts), optional `wiki_root` (`wiki:`), and optional `raw_root` (`raw:`) (`wiki_root = ".yaw/wiki"` and `raw_root = ".yaw/raw"` enabled in checked-in [yaw.toml](../yaw.toml); programmatic `YawConfig.wiki_root` and `YawConfig.raw_root` default to `None`), mapping wiki cards and raw notes onto collision-safe `wiki:` and `raw:` prefixes with dir+subtree pruning (`DEFAULT_EXCLUDED_PATTERNS`) and strictly file-level `.yaw/coco_lmdb` memoization (`@coco.fn(memo=True)` returning `int` only—storing zero raw prose and zero duplicate `embedding_f16` BLOBs). Ingestion (`PipelineEmbedder`) and async query paths share `OpenAIBatchEmbedder.acall` natively.
- **Native AST Chunking:** `@coco.fn chunk_file_content` (offloaded off-loop via `await chunk_file_content.as_async(...)`) uses CocoIndex `CodeSource` + `RecursiveSplitter` + `render_match` to resolve `(ast_island_start, ast_island_end)` and walk up enclosing declarations/headings, formatting embeddings with `"title: <ast-title> | text: ..."` (configured by `embedding_task_mode`).
- **Bounded-Memory Reconciliation (`yaw/pipeline/targets.py`):**
  - Clean no-op checks verify table schemas, `COUNT(*)`, metadata, and streaming hashes with zero `ChunkColumns` allocation.
  - Dirty builds reuse `pass1` digests across in-place edits so `chunks` is scanned at most twice (`batch_size = 16_384`), building exact Gram `eigvalsh` `d_eff`, SoA `codes_blob`, and 64-way disk-spilled radix PMI + COO `np.lexsort` citation CSRs under a `512 MiB` pre-flight SQLite BLOB guard.
  - **AST Code & Markdown Edge Injection (`yaw/pipeline/code_graph.py` -> `yaw/retrieval/graph.py`):** `reconcile_index_tables` (`_plan_index_reconcile_on_conn`) injects `CodeEdgeFn` (`build_code_edge_extractor(conn)`) from `L2` into `L1` (`compute_index_artifacts` -> `build_citation_graph`). During doc-streaming (`_stream_doc_citation_targets`), `build_code_edge_extractor` parses Python/JS/TS/Rust/Go imports via CocoIndex `CodeSource` + `CodePattern`, selective symbol references (`1 <= files <= 2` via `index_terms`), and Markdown relative/backtick links (skipping fenced code blocks and `wiki:`/`raw:`/data files), while `_merge_capped_code_edges` discards self-loops, `wiki:` targets, and hub targets cited by more than `db_code = max(4, math.ceil(math.sqrt(max(1, nd))))` distinct docs so AST edges populate `CitationGraph` (`YCG1`) without touching the 5-table SQLite SSOT, `YCG1` header, or `L1`'s Rule 12 dependency ceiling.
  - Transient runtime and compiled DSPy artifacts stay under ignored `.yaw/` (`db_path`, `lock_path`, `control.token`, `state_dir`, `log_path`, `status_path`, `compiled_program_path`, `compiled_scout_path`).
  - For corpora reaching `N >= 4` and `dim >= 64` (`IVF_MIN_CHUNKS = 4`), `reconcile_index_tables` maintains an optional derived write-once generation cache (`<stem>.ivf.<gen>.rabitq`, `<stem>.ivf.<gen>.meta` `YIV1`, and `<stem>.ivf.current`) beside `yaw.db` via incremental `IvfIndex.remove`/`add` deltas and parameter-free compaction triggers (`0` files below threshold or `dim < 64`; read-only `load_or_build_coarse_ivf` never writes on load).

## 4. Runtime Snapshot Isolation & CLI Lifecycle

- **Single Canonical Engine:** Every live query, MCP call, CLI `recall`/`qa`, benchmark run, and GEPA optimization executes through `L3 yaw/runtime/` (`runtime_lifespan(..., live=True)`), isolated solely by `YawConfig` paths. There are zero offline SQLite `recall` or QA bypasses.
- **Lock-Free Index Swap:** `YawRuntime` rebuilds `RetrievalIndex` over `?mode=ro` URI connections (`busy_timeout=30000`, `query_only=ON`) outside `index_lock` on CocoIndex `SinkMutationTracker` reconciliation without polling `PRAGMA data_version`, then swaps `rt.retrieval_index` atomically inside `index_lock`.
- **Snapshot Consistency:** All SQLite read paths enter `snapshot_tx(conn, require_fts=...)` (`BEGIN DEFERRED` under a per-connection `RLock`). If a prior live `RetrievalIndex` snapshot outlives deleted/replaced `chunks` rows mid-reindex, `hydrate_ranked_passages(..., strict=False)` returns `stale_on_disk=True` (`text=""`) cleanly instead of raising mid-query.
- **Daemon-Only CLI & Signals:** `yaw daemon` coordinates startup via `YAW_LISTENING`, `/readyz?wait=30`, `FileLock`, `0o600` `.yaw/control.token`, and authenticated `/_internal/stop`. `yaw recall`, `yaw qa`, `yaw lint --fix`, and `yaw consolidate` call `/_internal/recall`, `/_internal/qa`, `/_internal/heal`, and `/_internal/consolidate` on the running daemon and fail fast with `[NOT_READY]` when stopped (keeping plain `yaw lint` 100% read-only). `yaw init` auto-detects reachable Ollama (`11434`), `llama.cpp` (`8888`), or `OPENAI_API_KEY` and writes `yaw.toml` atomically alongside `.yaw/raw` and `.yaw/wiki`; `yaw doctor` verifies inference, embedding dimensions, SQLite WAL/FTS5, daemon readiness, and MCP `initialize`; `yaw hooks install --target <claude-code|cursor|codex|opencode|generic>` writes thin harness manifests pointing to `yaw hooks run` (which delegates lazily via `yaw.runtime.run_session_hook` to stdlib-only `yaw/runtime/session_hook.py`); `yaw ingest <file|url>` converts Markdown/text/HTML (and optional `pypdf`) into `.yaw/raw/<slug>.md` with a source/SHA-256 header. During optimization, the first `SIGINT` / `SIGTERM` / `SIGBREAK` triggers clean shutdown; a second signal exits immediately.
