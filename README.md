# YAW (`0.9.0` -> `1.0.0-rc1` on `dev`)

[![CI](https://github.com/negatrait/yaw/actions/workflows/ci.yml/badge.svg)](https://github.com/negatrait/yaw/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**A local-first, provenance-verified persistent memory and multi-hop Librarian for coding and research agents — backed by a single plain SQLite file (`1.2 KB/chunk`) and re-verified against disk on every read.**

YAW separates derived retrieval geometry from authoritative truth on disk:

- **Disk Is Ground Truth:** `.yaw/yaw.db` stores only pointer spans (`rel_path`, 1-indexed lines, AST islands), CocoIndex `fingerprint_str` hashes, `<f2>` vectors, `FTS5` lexical tokens, 1-bit rotated SoA RaBitQ codes, and sparse citation/PMI graphs — **zero authoritative copies of your files**. Every read re-verifies physical bytes on disk.
- **Zero-LLM Hybrid Multi-Hop Recall (`M_EPIC4_KEFF` + `C6a_ALPHA2` / `KF1a_LEX_UNCOV`):** Combines 1-bit SoA RaBitQ + spherical-null Beta surprisal, multilingual `FTS5` + `fts5vocab`, `L4f` Hop-0 sharpening, tangent-steered cyclic citation + 64-way PMI diffusion, Shannon `Keff` sentence rescoring (or sub-30ms `fast=True`), two-space orthogonal-residual pursuit with uncovered `fts5vocab` RSJ nats, and AST-island hydration — zero hand-tuned scalar weights.
- **Dual-Root Memory + Off-Thread Gold Digger Scout:** Watch `corpus_root`, `.yaw/raw` (`raw:`), and `.yaw/wiki` (`wiki:`) in one reactive CocoIndex `>=1.2.0` pipeline. Run pure Tier-0 retrieval (`qa_model = ""`) or attach an OpenAI-compatible SLM for `yaw qa`, off-thread `dspy.ReAct` SKOS-bridging wiki synthesis (preferring local `.yaw/compiled_scout.json` over bundled package weights when present), typed provenance-locked wiki `relations` (`implements`, `supersedes`, `contradicts`), and `yaw lint [--heal]`.
- **Portable Stack + Optional Containerization:** Zero external database sidecars (`L0`–`L7` monotonic layer DAG, bounded `< 2 GiB` streaming builds), with [Dockerfile](Dockerfile) and [docker-compose.yml](docker-compose.yml) ready for network-bound deployments (`YAW_AUTH_TOKEN` + `YAW_ALLOWED_HOSTS`).

---

## Quickstart

Requires **Python `>=3.12,<3.15`** and [`uv`](https://docs.astral.sh/uv/):

```powershell
uv sync --locked
uv run --locked yaw init --corpus .      # auto-detects Ollama/llama.cpp/OPENAI_API_KEY and writes yaw.toml
uv run --locked yaw daemon start
uv run --locked yaw doctor               # verifies inference, embeddings, SQLite health, daemon, and MCP
```

```powershell
uv run --locked yaw recall "how does snapshot isolation handle mid-reindex replacement" --top-k 5
uv run --locked yaw lint --json          # read-only disk fingerprint verification (--heal queues stale re-scouts)
uv run --locked yaw ingest path/or/url   # convert files or web pages into .yaw/raw Markdown notes
uv run --locked yaw daemon stop
```

Optional Docker stack: configure `YAW_AUTH_TOKEN`, `YAW_API_KEY` / `OPENAI_API_KEY`, and `docker compose up -d`.

---

## Connect Your Coding Agent (`4 + 4` MCP + Multi-Harness Hooks)

YAW serves Streamable HTTP MCP at `http://127.0.0.1:13306/mcp` (pre-dispatch `Host`/`Origin` `403` guard; set `YAW_AUTH_TOKEN` and `allowed_hosts` for non-loopback Bearer authentication):

| Surface | Name / URI | Contract |
| --- | --- | --- |
| **Tool** | `recall(query, top_k=5, fast=False)` | Zero-LLM `M_EPIC4_KEFF` search returning verified slips, `cite`/`pmi` links, drift flags, and `card_queued` |
| **Tool** | `expand_neighbors(chunk_id, top_k=6)` | Expand citation, PMI, lexical, semantic, and same-AST-island neighbors |
| **Tool** | `read_chunk(chunk_id)` | Hydrate exact verified `[start_line, end_line]` slice for `chunk_id` |
| **Tool** | `write(slug, title, body, target="wiki", source_chunk_ids=None, relations=None, kind="note", wait_for_sync=True)` | Persist a `source_hash`-verified card with optional primary-corpus `relations` (`target="wiki"`) or unstructured note (`target="raw"`) |
| **Resource** | `yaw://status` | Live `DaemonStatus`, `wiki_cards`, `raw_docs`, and redacted optimization state |
| **Resource** | `yaw://wiki` / `yaw://wiki/{slug*}` | Active wiki card index and raw YAML-provenance Markdown cards |
| **Resource** | `yaw://chunk/{chunk_id}` | Verified exact JSON chunk slip for `chunk_id` |

- **Fail-Open Session Hooks (`yaw hooks install`):** Thin JSON-RPC `2.0` Streamable HTTP hook runner (`SessionStart`, `PreInvocation`, `Stop`) supporting `--target {claude-code,cursor,codex,opencode,generic}`. See [docs/mcp-and-wiki.md](docs/mcp-and-wiki.md).

---

## Benchmarks & Current `dev` Status

![YAW Retrieval Benchmarks](docs/assets/retrieval_benchmarks.svg)

Macro averages across `2WikiMultiHopQA`, `HotpotQA`, `PopQA`, `NQ`, and `MuSiQue` (`994` gold-doc-disjoint queries/dataset = `4,970` total, `embeddinggemma-2` 768-dim; see [docs/benchmarks.md](docs/benchmarks.md)):

| Milestone / Rung | Scope | `Recall@5` | `Recall@10` | `MRR` | `p50` (ms) |
| --- | --- | --- | --- | --- | --- |
| `0.9.0` `FTS5` only | `4,970` Qs (5 DS) | `0.5374` | `0.6426` | `0.7137` | `29.40` |
| `0.9.0` `DPR f16` | `4,970` Qs (5 DS) | `0.6704` | `0.7638` | `0.8249` | `6.06` |
| `0.9.0` `M_EPIC4_KEFF` | `4,970` Qs (5 DS) | `0.7921` | `0.8933` | `0.8980` | `169.23` |
| `1.0.0-rc1` `KF1a_LEX_UNCOV` | `3,720` confirmatory Qs | `0.8017` | `0.9003` | — | `+0.07 ms` vs base |

- Clears published `HippoRAG 2` (`7B NV-Embed-v2` + `70B Llama-3.3`, `Recall@5 = 0.7822` 5-DS mean) using zero-LLM indexing. On the `2WikiMultiHopQA` (`994`-Q) production parity check, `KF1a_LEX_UNCOV` measures `Recall@5 = 0.9512` (`21.36 ms` p50) and pre-`Keff` `F1a_LEX_UNCOV` measures `Recall@5 = 0.9499` (`59.12 ms` p50). Full `0.9.0` 7-dataset `dspy.GEPA` / QA / token tables and scale telemetry live in [docs/benchmarks.md](docs/benchmarks.md).
- **`dev` Pre-Release Status (`1.0.0-rc1`):** Gates 1–8 code, tests (`619 passed, 3 skipped`), containers, and hooks are landed on `dev`. Remaining post-push items tracked in [docs/roadmap.md](docs/roadmap.md#L112-L115): full RC1 swarm debugging round, Gate 2 live `yaw optimize dspy` Scout training (`yaw/compiled_scout.json`), and Gate 8 live cold-session coding-agent A/B verification.

---

## Documentation & Quality Gates

- [FOUNDATIONAL.md](FOUNDATIONAL.md) — Core invariants, epistemic hierarchy, fail-fast policy, layer DAG (`L0`–`L7`)
- [docs/architecture.md](docs/architecture.md) — Package layout, 5-table SQLite schema, CocoIndex ingestion, `< 2 GiB` streaming builds
- [docs/retrieval-math.md](docs/retrieval-math.md) — `M_EPIC4_KEFF` + `C6a_ALPHA2` / `KF1a_LEX_UNCOV` mathematical specification
- [docs/mcp-and-wiki.md](docs/mcp-and-wiki.md) — Streamable HTTP MCP schema, SKOS-bridging Librarian wiki, `yaw lint`
- [docs/benchmarks.md](docs/benchmarks.md) — Live-engine evaluation harness, 4-stage `dspy.GEPA` compilation, and scale telemetry
- [docs/roadmap.md](docs/roadmap.md) — `1.0.0-rc1` gates, post-push swarm debugging & live-gate checklist, and post-`1.0` research
- [CHANGELOG.md](CHANGELOG.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md)

```powershell
uv run --locked ty check
uv run --locked ruff check
uv run --locked ruff format --check
uv run --locked pytest -o addopts=""
git diff --check
```
