# YAW

[![CI](https://github.com/negatrait/yaw/actions/workflows/ci.yml/badge.svg)](https://github.com/negatrait/yaw/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**A local, zero-hallucination persistent memory and multi-hop Librarian for coding and research agents — backed by a single plain SQLite file, re-verified against disk on every read.**

Most agent "memory" stores duplicate prose in an append-only vector log or extra database stack that silently drifts out of date. **YAW** separates derived geometry from truth:

- **Disk is Ground Truth:** `.yaw/yaw.db` stores only pointer coordinates (`rel_path`, 1-indexed lines, AST islands), CocoIndex `fingerprint_str` hashes, `<f2>` vectors, `FTS5` lexical tokens, 1-bit rotated SoA RaBitQ codes, and sparse citation/PMI graphs — **zero authoritative copies of your files**. Every retrieved snippet is hashed and verified against physical disk on read.
- **Zero-LLM Hybrid Multi-Hop Recall (`M_EPIC4_KEFF`):** Combines 1-bit SoA RaBitQ + spherical-null Beta surprisal, multilingual `FTS5` + `fts5vocab`, `L4f` Hop-0 sharpening, tangent-steered cyclic citation + 64-way PMI diffusion, Shannon `Keff` sentence rescoring, rank-1 Cholesky 1-bit DPP, and AST-island hydration — with no hand-tuned scalar magic weights.
- **Standalone Tier-0 or Lazy SKOS Librarian:** Run local embeddings only (`qa_model = ""`) for pure zero-SLM retrieval + MCP tools, or attach a local/remote OpenAI-compatible chat model for multi-hop `yaw qa` and non-blocking SKOS-bridging `wiki_root` card synthesis.
- **Single-File Portable Stack:** No Qdrant/Milvus/Neo4j sidecars, no Docker Compose; bounded-RAM `16,384`-row streaming index build (`tracemalloc`-verified on `N = 1,500` under a `512 MiB` BLOB guard) with a synthetic `N = 2,083,651, D = 768` SoA scoring probe (`250.8 ms` p50) — full end-to-end multi-million-chunk indexing is tracked in [roadmap.md](docs/roadmap.md).

---

## 60-Second Quickstart

Requires **Python `>=3.14`** and [`uv`](https://docs.astral.sh/uv/):

```powershell
uv sync --locked
uv run --locked yaw --version
```

1. **Point at your embedding endpoint** in [yaw.toml](yaw.toml) (works with Ollama, `llama.cpp`, vLLM, or any OpenAI-compatible server; set `YAW_API_KEY` or `OPENAI_API_KEY` if your endpoint requires bearer auth):

```toml
[paths]
corpus_root = "corpus"
wiki_root = "wiki"     # provenance-verified Markdown cards (programmatic YawConfig.wiki_root defaults to None)

[inference]
base_url = "http://127.0.0.1:8888/v1"
embedding_model = "embeddinggemma-2"
qa_model = ""          # leave "" for pure zero-SLM Tier-0 retrieval + MCP
```

2. **Start the local Librarian daemon** (live CocoIndex watcher + Streamable HTTP MCP on `http://127.0.0.1:13306/mcp`):

```powershell
uv run --locked yaw daemon start
```

3. **Query the running daemon & verify from CLI** (`yaw recall` and `yaw qa` require an active daemon and fail fast with `[NOT_READY]` when stopped):

```powershell
uv run --locked yaw recall "how does snapshot isolation handle mid-reindex replacement" --top-k 5
uv run --locked yaw lint
uv run --locked yaw daemon stop
```

---

## Connect Your Coding Agent via MCP

YAW exposes a Streamable HTTP FastMCP endpoint (`http://127.0.0.1:13306/mcp`, guarded cleanly against non-loopback `Host`/`Origin` headers):

### Claude Code / Generic Streamable HTTP Client

```json
{
  "mcpServers": {
    "yaw": {
      "type": "http",
      "url": "http://127.0.0.1:13306/mcp"
    }
  }
}
```

### Tools & Resources (`4 + 4` Contract)

| Surface | Name / URI | Purpose |
| --- | --- | --- |
| **Tool** | `recall(query, top_k=5)` | Zero-LLM hybrid multi-hop search returning disk-verified slips, evidence links, and `card_queued` status |
| **Tool** | `expand_neighbors(chunk_id, top_k=6)` | Expand citation, PMI, lexical, semantic, and same-AST-island neighbors |
| **Tool** | `read_chunk(chunk_id)` | Read exact verified `[start_line, end_line]` slice for `chunk_id` |
| **Tool** | `write_wiki(slug, title, body, source_chunk_ids=None, kind="note", wait_for_sync=True)` | Write a `source_hash`-verified Markdown Librarian card into `wiki_root` |
| **Resource** | `yaw://status` | Live daemon lifecycle, sync state, and chunk counts |
| **Resource** | `yaw://wiki` / `yaw://wiki/{slug*}` | Wiki card index and raw provenance Markdown cards |
| **Resource** | `yaw://chunk/{chunk_id}` | Verified exact JSON slip for a single chunk |

Read-only `yaw lint` verifies all `wiki_root` cards against physical disk hashes without mutating files or SQLite. See [mcp-and-wiki.md](docs/mcp-and-wiki.md) for the full contract and external `Stop`-hook session-log projection boundary.

---

## Benchmarks & Scale Telemetry

See [benchmarks.md](docs/benchmarks.md) for full methodology, explicit limits, and raw probe measurements:

- **5-Dataset Sealed Holdout (`[325, 625)`, `n = 1,500` across `NQ` + `PopQA` + `MuSiQue` + `2WikiMultiHopQA` + `HotpotQA`):** `M_EPIC4_KEFF` `Pool Recall@5 = 0.8044` (`49.8 ms` p50, `embeddinggemma-2`, clearing published `HippoRAG 2` 5-DS mean `Recall@5 = 0.7822`; `[0, 25)` parity gate 5-DS mean `Recall@{1, 2, 5} = 0.4074 / 0.6786 / 0.8282`).
- **Synthetic `N = 2,083,651, D = 768` SoA Scale Probe:** `1T` L1-blocked `rabitq_dot_lut` runs in **`250.8 ms` p50** (`4.06×` speedup over naive gather at `1,017.9 ms`; RSS `264.9 -> 296.9 MiB`, `46.1 ms` Beta LUT). *Full `512k`-doc ERB end-to-end indexing and C/SIMD sub-20ms kernel optimization are tracked in [roadmap.md](docs/roadmap.md).*

---

## Documentation

- [FOUNDATIONAL.md](FOUNDATIONAL.md) — Core invariants, epistemic hierarchy, fail-fast policy, layer DAG (`L0`–`L7`)
- [docs/architecture.md](docs/architecture.md) — Package layout, 5-table SQLite schema, CocoIndex ingestion, `< 2 GiB` streaming builds
- [docs/retrieval-math.md](docs/retrieval-math.md) — `M_EPIC4_KEFF` mathematical specification and sparse slip contracts
- [docs/mcp-and-wiki.md](docs/mcp-and-wiki.md) — Streamable HTTP MCP schema, SKOS-bridging Librarian wiki, `yaw lint`
- [docs/benchmarks.md](docs/benchmarks.md) — Live-engine evaluation harness, 4-stage `dspy.GEPA` compilation, and scale telemetry
- [docs/roadmap.md](docs/roadmap.md) — Zero-Theater Dogfood, external session projector, autonomous Librarian triage, SIMD FastScan
- [CHANGELOG.md](CHANGELOG.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md)

## Quality Gates

```powershell
uv run --locked ty check
uv run --locked ruff check
uv run --locked ruff format --check
uv run --locked pytest -o addopts=""
git diff --check
```
