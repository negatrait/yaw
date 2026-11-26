# YAW Foundations

## 1. Purpose

`yaw` is a local-first persistent memory and multi-hop retrieval Librarian built on one plain SQLite database (`.yaw/yaw.db` with 5 tables: `chunks`, `chunk_fts`, `chunk_vocab`, `rabitq_index`, `citation_graph`).

- **Tier 0 — Primary Librarian Surface (`recall`, MCP):** Queries local corpora with **zero generative LLM dependency** (`yaw/retrieval/`), returning disk-verified spans, multi-hop citation/PMI evidence routes, and CocoIndex `fingerprint_str` staleness checks (`"sha256:..."` slip `content_hash`).
- **Tier 1 — Benchmark QA & Optimization Harness (`qa`, `optimize dspy`):** Optional local SLM reader (`dspy.ReAct` + `dspy.GEPA`, `temperature=1.0` unconditionally) over read-only disk-hydration tools (`yaw/qa.py`, `yaw/optimize.py`).

## 2. Epistemic Hierarchy (Zero-Theater Persistent Memory Contract)

1. **Corpus Files on Disk Are Ground Truth:** `yaw.db` stores only pointer spans (`rel_path`, 1-indexed lines, byte/char offsets, AST islands), `source_hash` digests, `<f2>` `embedding_f16` vectors, `FTS5` lexical tokens, and compact `rabitq_index` / `citation_graph` artifacts—never authoritative copies of corpus prose. Every hydrated passage re-verifies physical bytes on disk.
2. **Librarian Wiki Cards Carry Receipts (`yaw/wiki/`):** Any human- or agent-curated synthesis written under `wiki_root` carries explicit YAML provenance (`sources`, `source_hash`) indexed under `wiki:` prefixes. All read surfaces lazily verify returned `wiki:` cards against physical disk via the same provenance helper as read-only `yaw lint` (flagging drifted cards `stale_on_disk=True`, `text=""` even in Tier-0), and live Tier-1 scouting never clobbers fresh existing cards or fabricates `[chunk_id=<int>]` citations.
3. **External Hook Separation:** `yaw` exposes filesystem watching + Streamable HTTP MCP and never couples to a specific agent harness plugin. Projected session logs or external hooks write Markdown into a watched folder cleanly outside `yaw/`.

## 3. Non-Goals & Retired Stack

`yaw` does **not** ship backward-compatibility shims, multi-backend storage abstractions, imperative SQLite bypass writers, speculative config knobs, wrapper subclasses (`dspy.Module`, `dspy.BaseLM`, `dspy.Adapter`), or silent fallback retrieval paths.

The following remain retired unless controlled real-corpus benchmarks prove material gains justifying their complexity:
`rdflib`, OWL 2 RL, `pySHACL`, LLM OpenIE triple extraction, GBNF grammars, `skos:ConceptScheme`, `dspy.RLM` / Deno WASM REPL, and legacy `yaw/daemon/**`.

## 4. Modular Layer Boundaries (`L0`–`L7`)

All production code obeys a strict monotonic layer DAG enforced by [test_architecture.py](tests/core/test_architecture.py) (`0` horizontal sibling imports, `0` cycles, `0` `# noqa`/`C901` suppressions):

```text
yaw/
├── core/        # L0: stdlib-only config, types, atomic I/O, 500-line FIFO logger
├── retrieval/   # L1: Read-only WAL RaBitQ, FTS5, cyclic diffusion, Keff, DPP, disk hydration
├── datasets.py  # L1: Content-addressed v2 dataset bundles & evaluation metrics
├── pipeline/    # L2: CocoIndex 1.2.0 AST chunking, LMDB memo, SQLite/FTS5/artifact reconciliation
├── wiki/        # L2: Provenance-verified Markdown cards & read-only yaw lint
├── qa.py        # L3: Bare dspy.ReAct over 4 read-only disk-hydration tools + wiki drift verification
├── runtime.py   # L4: Lifecycle orchestration, semaphore admission, lock-free snapshot reload
├── mcp_server.py# L5: Loopback FastMCP Streamable HTTP adapter (4+4 surface, Host/Origin 403)
├── optimize.py  # L5: Offline dspy.GEPA prompt compilation
├── cli.py       # L6: CLI entrypoint (lazy-importing yaw.optimize)
└── __main__.py  # L7: `python -m yaw` entrypoint
```

- Modules never import another module's `_private` symbols or access foreign `_` attributes.
- Intermediate `yaw/__init__.py` remains empty (`0` statements); leaf packages (`core`, `pipeline`, `retrieval`, `wiki`) export declarative `_PUBLIC_API` lazy facades.

## 5. System Invariants & Failure Policy

1. **Declarative Ingestion (`yaw/pipeline/`):** Event-driven `localfs.walk_dir` over `corpus_root` and optional `wiki_root` with dir+subtree exclusions (`DEFAULT_EXCLUDED_PATTERNS`), AST-island parsing, bounded `16,384`-row streaming index/graph builds under a `512 MiB` pre-flight BLOB guard.
2. **Snapshot-Isolated Hydration (`yaw/retrieval/`):** Read paths use `?mode=ro` WAL connections wrapped in `snapshot_tx`; direct `fetch_chunk_pointers(..., strict=True)` fails fast on missing chunks, while `hydrate_ranked_passages(..., strict=False)` degrades live mid-reindex chunk replacement cleanly to `stale_on_disk=True` (`text=""`).
3. **Fail-Fast Semantics:** Transient model retries use `dspy.LM(num_retries=...)` exclusively. Exhausted retries, SQLite errors, invalid TOML config, or invariant violations raise the original exception or typed `YawRuntimeError("[CODE]", ...)` immediately.
4. **Zero-SLM Mode & Native Tool Calling:** `qa_model = ""` runs strictly in Tier-0 zero-LLM mode (`0` LM calls). QA and GEPA enforce native `dspy.lm15` tool calling (`temperature=1.0`, `tool_choice="required"`) and verify inline `[chunk_id=<int>]` citations against tool observations.

## 6. Authoritative Documentation

- Architecture & schema: [architecture.md](docs/architecture.md)
- Retrieval math & slip contracts: [retrieval-math.md](docs/retrieval-math.md)
- MCP server, Librarian wiki & external hook boundary: [mcp-and-wiki.md](docs/mcp-and-wiki.md)
- Benchmarks, QA harness & scale telemetry: [benchmarks.md](docs/benchmarks.md)
- Zero-Theater roadmap: [roadmap.md](docs/roadmap.md)
