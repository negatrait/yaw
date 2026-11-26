# YAW

**YAW** is a local-first retrieval engine, provenance-verified Markdown wiki Librarian, and DSPy QA runtime backed by a single plain SQLite database (`.yaw/yaw.db`).

Corpus files on disk remain the single source of truth. `yaw.db` stores only pointer coordinates (`rel_path`, line/char/AST-island spans), CocoIndex `fingerprint_str` content hashes, `<f2>` `embedding_f16` vectors, contentless `FTS5` / `fts5vocab` (`chunk_fts`, `chunk_vocab`), and single-row serialized SoA `rabitq_index` + `citation_graph` artifacts (`< 2 GiB` streaming build and load). Every hydrated passage is re-verified directly against disk on read.

See [FOUNDATIONAL.md](FOUNDATIONAL.md) for the authoritative contract and layer DAG (`L0`–`L7`), and the [Epic 1](docs/epic-1-hipporag-daemon.md), [Epic 2](docs/epic-2-fastmcp-http.md), [Epic 3](docs/epic-3-performance.md), and [Epic 4](docs/epic-4-retrieval-refinements.md) specs for design details.

## Requirements & Setup

Requires Python `>=3.14` (`.python-version` `3.14.9`) and `uv`:

```powershell
uv sync --locked
```

## CLI & Quickstart

```powershell
uv run yaw --version
uv run yaw daemon {run|start|stop|status} [--config PATH] [--json]
uv run yaw recall <query> [--top-k 5] [--config PATH] [--json]
uv run yaw qa <question> [--config PATH] [--json]
uv run yaw lint [--config PATH] [--json]
uv run yaw optimize dspy [--dataset ...] [--max-queries N] [--query-offset M] [--threads N] [--fresh]
uv run yaw config {show|get [key]|set <key> <value>} [--config PATH] [--json]
```

Research and verification harnesses under `scripts/`:

```powershell
uv run python -m scripts.watchdog --once [--artifact-dir PATH]
uv run python -m scripts.download_datasets [--dataset all]
uv run python -m scripts.benchmark --dataset sample --mode retrieval
uv run python -m scripts.verify_paper_parity_gate --mode eval
```

Guarded tier-2 benchmark datasets (`2wikimultihopqa`, `hotpotqa`, `musique`, `popqa`, `nq`, `lveval`, `narrativeqa`) reserve slice `[0, 10)` for held-out evaluation; pass `--query-offset 10` or set `[optimization].query_offset >= 10` in [yaw.toml](yaw.toml) when optimizing against them.

During optimization, the first `SIGINT` / `SIGTERM` / `SIGBREAK` initiates clean shutdown and state persistence; a second signal exits immediately.

## Architecture

- **Declarative Live Indexing (`yaw/pipeline/`):** Event-driven `CocoIndex` (`localfs.walk_dir(..., live=live)`) watches `corpus_root` and optional `wiki_root` (under the collision-safe `wiki:` prefix) with `.yaw/coco_lmdb` memoization. `CodeSource` / `RecursiveSplitter` / `render_match` extract AST-island spans and enclosing declaration/heading titles (`"title: <ast-title> | text: ..."`). Bounded streaming (`reconcile_index_tables`) materializes 1-bit rotated SoA `rabitq_index` (`compute_rabitq_streaming` + exact Gram `d_eff`) and 64-way radix `citation_graph` (`build_citation_graph`) under a `512 MiB` pre-flight BLOB guard.
- **Zero-LLM Hybrid Retrieval (`yaw/retrieval/`, `yaw/runtime.py`):** Lock-free snapshot swap (`get_retrieval_index`, `reload_retrieval_index`) over `?mode=ro` WAL SQLite connections combining L1-blocked 1-bit SoA RaBitQ + cached Beta-tail LUT surprisal, `chunk_fts` / `chunk_vocab` lexical matching (umlaut folding, prefix stemming, compound splitting, CJK bigrams), `L4f` Hop-0 frontier sharpening, `L4c` tangent-steered cyclic citation + PMI diffusion, Shannon `Keff` sentence rescoring, rank-1 Cholesky 1-bit DPP reranking, and MaxP island hydration.
- **Bare `dspy.ReAct` QA & `dspy.GEPA` (`yaw/qa.py`, `yaw/optimize.py`):** Tier-1 multi-hop QA over 4 read-only disk-hydration tools (`search_passages`, `lexical_grep`, `expand_neighbors`, `read_chunk`), with `temperature = 1.0` sampling and strict `[chunk_id=<int>]` provenance validation.
- **Streamable HTTP MCP (`yaw/mcp_server.py`):** Loopback `FastMCP("yaw")` on `http://127.0.0.1:13306/mcp` with `Host`/`Origin` `403` guards, `/healthz`, `/readyz`, `/status`, token-authenticated `/_internal/stop`, `4` tools (`recall`, `expand_neighbors`, `read_chunk`, `write_wiki`), and `4` resources (`yaw://status`, `yaw://wiki`, `yaw://wiki/{slug*}`, `yaw://chunk/{chunk_id}`). Setting `qa_model = ""` runs strictly in Tier-0 zero-SLM mode.

### Local Inference Defaults ([yaw.toml](yaw.toml))

- **Embeddings:** `embeddinggemma-2` (`distinct-titled`, 768-dim unit-norm) at `http://127.0.0.1:8888/v1`.
- **QA & Reflection LLM:** `gemma-4-e4b` (`temperature = 1.0`, `react_max_iters = 6`).

## Benchmarks & Quality Gates

See [docs/evaluation.md](docs/evaluation.md) and [docs/coverage-plan.md](docs/coverage-plan.md). Upstream HippoRAG 2 (`outputs/benchmarks/consolidated_historical_baselines.json` and published `Llama-3.3-70B` + `NV-Embed-v2` scores from [arXiv:2502.14802](https://arxiv.org/abs/2502.14802)) serves strictly as external comparison baselines.

```powershell
uv run --locked ty check
uv run --locked ruff check --fix
uv run --locked ruff format
uv run --locked pytest -o addopts=""
git diff --check
```
