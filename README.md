# YAW (`0.9.0`)

[![CI](https://github.com/negatrait/yaw/actions/workflows/ci.yml/badge.svg)](https://github.com/negatrait/yaw/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**A local-first, provenance-verified persistent memory and multi-hop Librarian for coding and research agents — backed by a single plain SQLite file (`1.2 KB/chunk`) and re-verified against disk on every read.**

YAW separates derived retrieval geometry from authoritative truth on disk:

- **Disk Is Ground Truth:** `.yaw/yaw.db` stores only pointer spans (`rel_path`, 1-indexed lines, AST islands), CocoIndex `fingerprint_str` hashes, `<f2>` vectors, `FTS5` lexical tokens, 1-bit rotated SoA RaBitQ codes, and sparse citation/PMI graphs — **zero authoritative copies of your files**. Every read re-verifies physical bytes on disk.
- **Zero-LLM Hybrid Multi-Hop Recall (`M_EPIC4_KEFF`):** Combines 1-bit SoA RaBitQ + spherical-null Beta surprisal, multilingual `FTS5` + `fts5vocab`, `L4f` Hop-0 sharpening, tangent-steered cyclic citation + 64-way PMI diffusion, Shannon `Keff` sentence rescoring, rank-1 Cholesky 1-bit DPP, and AST-island hydration — zero hand-tuned scalar weights.
- **Karpathy Dual-Root Memory + Off-Thread Gold Digger Scout:** Watch `corpus_root`, `.yaw/raw` (`raw:`), and `.yaw/wiki` (`wiki:`) in one reactive CocoIndex `1.2.0` pipeline. Run pure Tier-0 retrieval (`qa_model = ""`) or attach a local/OpenAI-compatible SLM for `yaw qa` and off-thread `dspy.ReAct` SKOS-bridging wiki synthesis (`yaw lint --json` verifies all cards against disk without mutating files or SQLite).
- **Single-File Portable Stack:** No Qdrant/Milvus/Neo4j sidecars, no Docker required (`L0`–`L7` monotonic layer DAG, bounded `< 2 GiB` streaming index builds).

---

## 60-Second Quickstart

Requires **Python `>=3.14`** and [`uv`](https://docs.astral.sh/uv/):

```powershell
uv sync --locked
uv run --locked yaw --version
```

1. **Configure your workspace & OpenAI-compatible endpoint** in [yaw.toml](yaw.toml) (Ollama, `llama.cpp`, vLLM, or remote; set `YAW_API_KEY` or `OPENAI_API_KEY` if bearer auth is required):

```toml
[paths]
corpus_root = "corpus"
wiki_root = ".yaw/wiki"   # provenance-verified Markdown cards (wiki:)
raw_root = ".yaw/raw"     # unstructured Markdown notes & session logs (raw:)

[inference]
base_url = "http://127.0.0.1:8888/v1"
embedding_model = "embeddinggemma-2"
qa_model = ""             # set "" for pure Tier-0 zero-SLM retrieval + MCP
```

2. **Start the local Librarian daemon** (live CocoIndex watcher + Streamable HTTP MCP on `http://127.0.0.1:13306/mcp`):

```powershell
uv run --locked yaw daemon start
```

3. **Recall, verify provenance, and stop cleanly** (`yaw recall` and `yaw qa` require an active daemon and fail fast with `[NOT_READY]` when stopped):

```powershell
uv run --locked yaw recall "how does snapshot isolation handle mid-reindex replacement" --top-k 5
uv run --locked yaw lint --json
uv run --locked yaw daemon stop
```

---

## Connect Your Coding Agent (`4 + 4` MCP + Fail-Open Hooks)

YAW serves Streamable HTTP MCP at `http://127.0.0.1:13306/mcp` (pre-dispatch `Host`/`Origin` `403` guard):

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

| Surface | Name / URI | Contract |
| --- | --- | --- |
| **Tool** | `recall(query, top_k=5)` | Zero-LLM `M_EPIC4_KEFF` search returning verified slips, `cite`/`pmi` links, drift flags, and `card_queued` |
| **Tool** | `expand_neighbors(chunk_id, top_k=6)` | Expand citation, PMI, lexical, semantic, and same-AST-island neighbors |
| **Tool** | `read_chunk(chunk_id)` | Hydrate exact verified `[start_line, end_line]` slice for `chunk_id` |
| **Tool** | `write(slug, title, body, target="wiki", source_chunk_ids=None, kind="note", wait_for_sync=True)` | Persist a `source_hash`-verified card (`target="wiki"`) or unstructured note (`target="raw"`) |
| **Resource** | `yaw://status` | Live `DaemonStatus`, `wiki_cards`, `raw_docs`, and redacted optimization state |
| **Resource** | `yaw://wiki` / `yaw://wiki/{slug*}` | Active wiki card index and raw YAML-provenance Markdown cards |
| **Resource** | `yaw://chunk/{chunk_id}` | Verified exact JSON slip for `chunk_id` |

- **Fail-Open JSON-RPC `2.0` Session Hooks (`.agents/plugins/yaw/`):** Stdlib hook runner (`SessionStart`, `PreInvocation`, `Stop`) communicating strictly over Streamable HTTP MCP (`recall` on prompt turns, redacted `write(..., target="raw")` on `Stop`). See [mcp-and-wiki.md](docs/mcp-and-wiki.md).

---

## Benchmarks (`0.9.0`)

![YAW 0.9.0 Tier-0 Retrieval Benchmarks](docs/assets/retrieval_benchmarks.svg)

### 1. Tier-0 5-Rung Retrieval Ablation (`4,970` Disjoint Queries; `1.2 KB/chunk`)

Macro mean across `2WikiMultiHopQA`, `HotpotQA`, `PopQA`, `NQ`, and `MuSiQue` (`994` gold-doc-disjoint queries each, `embeddinggemma-2` 768-dim; see [benchmarks.md](docs/benchmarks.md)):

| Rung | `Recall@1` | `Recall@2` | `Recall@5` | `Recall@10` | `Recall@20` | `MRR` | `p50` (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `FTS5` only | `0.2548` | `0.3822` | `0.5374` | `0.6426` | `0.7016` | `0.7137` | `29.40` |
| `DPR f16` | `0.3198` | `0.5171` | `0.6704` | `0.7638` | `0.8059` | `0.8249` | `6.06` |
| `FTS+DPR` | `0.3449` | `0.5511` | `0.6885` | `0.7829` | `0.8212` | `0.8715` | `9.69` |
| `FTS+Graph-f16` | `0.3457` | `0.5908` | `0.7900` | `0.8974` | `0.9297` | `0.8678` | `26.35` |
| `FTS+Graph Diffusion (pre-Keff)` | `0.3551` | `0.5950` | `0.7882` | `0.8947` | `0.9277` | `0.8799` | `26.19` |
| **`M_EPIC4_KEFF` (Full)** | **`0.3698`** | **`0.6063`** | **`0.7921`** | **`0.8933`** | **`0.9277`** | **`0.8980`** | `169.23` |

- Clears published **`HippoRAG 2`** (`7B NV-Embed-v2` + `70B Llama-3.3`, `Recall@5 = 0.7822` 5-DS mean) using pure zero-LLM Tier-0 indexing.
- On the 5-DS gold-doc split (`500` queries), Pass-2 `+Wiki Slips` lifts `Recall@5` from `0.7835` to **`0.7925`** (`+0.0090` over Pass-1; `DPR f16 = 0.6546`).

### 2. 4-Stage `dspy.GEPA`, 7-Dataset Pass-1 -> Pass-2 QA & Step D

![YAW 0.9.0 GEPA and QA Lift](docs/assets/gepa_and_qa_lift.svg)

Compiled with `gemma-4-e4b` on the singleton-disjoint mix (`165 train + 33 val`): Gold Digger Scout val score improves **`0.4065 -> 0.5785` (`+42.3%`)** and `dspy.ReAct` QA val score improves **`0.4328 -> 0.5198` (`+20.1%`)**. Across `700` evaluation queries (`100`/DS, `119` wiki cards), Pass-2 reduces total episode tokens by **`-5.0%`** (`5,714,602 -> 5,429,045`):

| Dataset (`100` Qs) | Wiki Cards | `P1 -> P2` `R@5` | `P1 -> P2` `EM` | `P1 -> P2` `F1` | `ΔTokens` |
| --- | --- | --- | --- | --- | --- |
| `2WikiMultiHopQA` | `12` | `0.9475 -> 0.9525` (`+0.0050`) | `0.3300 -> 0.3500` (`+0.0200`) | `0.4425 -> 0.4886` (`+0.0461`) | `-0.5%` |
| `HotpotQA` | `4` | `0.9550 -> 0.9600` (`+0.0050`) | `0.4400 -> 0.4500` (`+0.0100`) | `0.5784 -> 0.6080` (`+0.0296`) | `-16.5%` |
| `PopQA` | `7` | `0.6850 -> 0.6900` (`+0.0050`) | `0.0000 -> 0.0100` (`+0.0100`) | `0.2352 -> 0.2364` (`+0.0012`) | `+2.6%` |
| `NQ` | `4` | `0.6940 -> 0.7000` (`+0.0060`) | `0.2100 -> 0.2000` (`-0.0100`) | `0.3303 -> 0.3361` (`+0.0058`) | `+14.4%` |
| `MuSiQue` | `44` | `0.6358 -> 0.6600` (`+0.0242`) | `0.2700 -> 0.2600` (`-0.0100`) | `0.3740 -> 0.3685` (`-0.0055`) | `-6.4%` |
| `NarrativeQA` | `39` | `qa-only` | `0.0400 -> 0.0500` (`+0.0100`) | `0.1724 -> 0.1502` (`-0.0222`) | `-12.5%` |
| `LVEval` | `9` | `qa-only` | `0.0400 -> 0.0300` (`-0.0100`) | `0.0955 -> 0.1158` (`+0.0203`) | `-9.5%` |

- **Step D (Uncompiled vs. Compiled, First `50` Qs):** `MuSiQue` gains **`+0.0800 EM / +0.0679 F1`** (`0.2800 -> 0.3600 EM`, `0.3614 -> 0.4293 F1`, `-2,509` tokens), while `2WikiMultiHopQA` shows `-0.0200 EM / -0.0477 F1` (`0.3800 -> 0.3600 EM`).
- **Honest `0.9.0` Headroom Disclosure:** `0.9.0` Scout Pass-1 -> Pass-2 retrieval/QA deltas (`+0.0050` to `+0.0242` `R@5`) leave substantial headroom relative to `R@20` (`0.9382`); closing the cold-query `R@5`/`R@20` gap, full-stack end-to-end Scout training, and `<= 125 ms` `Keff` latency are the core `1.0.0-rc1` Gates 1–3 in [roadmap.md](docs/roadmap.md).

---

## Documentation & Quality Gates

- [FOUNDATIONAL.md](FOUNDATIONAL.md) — Core invariants, epistemic hierarchy, fail-fast policy, layer DAG (`L0`–`L7`)
- [docs/architecture.md](docs/architecture.md) — Package layout, 5-table SQLite schema, CocoIndex ingestion, `< 2 GiB` streaming builds
- [docs/retrieval-math.md](docs/retrieval-math.md) — `M_EPIC4_KEFF` mathematical specification and sparse slip contracts
- [docs/mcp-and-wiki.md](docs/mcp-and-wiki.md) — Streamable HTTP MCP schema, SKOS-bridging Librarian wiki, `yaw lint`
- [docs/benchmarks.md](docs/benchmarks.md) — Live-engine evaluation harness, 4-stage `dspy.GEPA` compilation, and scale telemetry
- [docs/roadmap.md](docs/roadmap.md) — `1.0.0-rc1` release gates, persistent-memory guardrails, and post-`1.0` research
- [CHANGELOG.md](CHANGELOG.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md)

```powershell
uv run --locked ty check
uv run --locked ruff check
uv run --locked ruff format --check
uv run --locked pytest -o addopts=""
git diff --check
```
