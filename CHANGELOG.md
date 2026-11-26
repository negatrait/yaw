# Changelog

All notable changes to YAW are documented in this file. Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-11-26

### Added
- **Zero-LLM Hybrid Multi-Hop Retrieval (`yaw/retrieval/`):** 1-bit rotated SoA RaBitQ quantization (`rabitq_index`), L1-blocked byte-LUT scoring, exact Gram Shannon effective dimension (`d_eff`), cached 16,384-bin spherical-null Beta surprisal LUT, multilingual `unicode61` FTS5 + `fts5vocab` lexical retrieval, `L4f` Hop-0 `<f2>` frontier sharpening, `L4c` tangent-steered cyclic citation + 64-way radix PMI diffusion with Noisy-OR, Shannon `Keff` sentence MaxSim rescoring, rank-1 Cholesky 1-bit DPP reranking, and MaxP AST-island disk hydration verified on read via CocoIndex `fingerprint_str`.
- **Streaming `< 2 GiB` Scale:** Two-pass bounded-RAM `compute_rabitq_streaming` with `pass1` reuse, columnar `RetrievalIndex` with `O(log N)` binary search and zero-copy read-only `codes`, `hydrate_doc_chunks_iter` batched pointer lookups, pre-flight `512 MiB` SQLite BLOB guard, and `65,536`-row streamed DPR baseline scoring (`scripts/benchmark.py`).
- **Declarative CocoIndex 1.2.0 Ingestion (`yaw/pipeline/`):** Live and catch-up filesystem watcher with `.yaw/coco_lmdb` memoization, AST-island + declaration title extraction, dir+subtree repo pruning (`DEFAULT_EXCLUDED_PATTERNS`), and lock-free `RetrievalIndex` snapshot reload (`snapshot_tx` + `strict=False` catch-up hydration).
- **Librarian Markdown Wiki (`yaw/wiki/`):** Dual-root `wiki:` indexing alongside `corpus_root`, atomic `write_wiki` card creation with YAML provenance frontmatter (`sources`, `source_hash`), and strictly read-only `yaw lint`.
- **Streamable HTTP MCP & CLI (`yaw/mcp_server.py`, `yaw/cli.py`):** Loopback `FastMCP` server (`127.0.0.1:13306/mcp`) with pre-dispatch `Host`/`Origin` `403` validation, `/healthz`, `/readyz`, `/status`, token-authenticated `/_internal/stop`, `4` MCP tools (`recall`, `expand_neighbors`, `read_chunk`, `write_wiki`), `4` resources (`yaw://status`, `yaw://wiki`, `yaw://wiki/{slug*}`, `yaw://chunk/{chunk_id}`), Tier-0 zero-SLM mode (`qa_model = ""`), and `yaw --version`.
- **Bare DSPy 3.2+ QA & GEPA Optimization (`yaw/qa.py`, `yaw/optimize.py`):** Native `dspy.lm15` tool calling (`temperature = 1.0`) over 4 read-only disk-hydration tools with strict inline `[chunk_id=<int>]` provenance verification.
- **Public Launch & CI Hygiene:** Cross-platform GitHub Actions CI (`ubuntu-latest` + `windows-latest`), vendor-neutral `YAW_API_KEY` / `OPENAI_API_KEY` env defaults, clean canonical `docs/` suite, and zero-personal-path ratchet.

[1.0.0]: https://github.com/negatrait/yaw/releases/tag/v1.0.0
