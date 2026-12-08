# YAW Foundations

## 1. Purpose

`yaw` is a local-first persistent memory and multi-hop retrieval Librarian built on one plain SQLite database (`.yaw/yaw.db` with 5 tables: `chunks`, `chunk_fts`, `chunk_vocab`, `embedding_meta`, `citation_graph`).

- **Tier 0 — Primary Librarian Surface (`recall`, MCP):** Queries local corpora with **zero generative LLM dependency** (`yaw/retrieval/`, `yaw/runtime/`), returning disk-verified spans, multi-hop citation/PMI evidence routes, and CocoIndex `fingerprint_str` staleness checks (`"sha256:..."` slip `content_hash`).
- **Tier 1 — Daemon QA, Lazy SKOS Scouting & Optimization Harness (`qa`, `optimize dspy`):** Optional local SLM reader (`dspy.ReAct` + `dspy.GEPA`, `temperature=1.0` unconditionally) over `YawRuntime`-delegated disk-hydration tools (`yaw/qa.py`, `yaw/optimize/`), plus non-blocking SKOS-bridging `wiki_root` card synthesis (`yaw/wiki/`).
- **Daemon-Only Live Query Model:** `yaw recall` and `yaw qa` are thin HTTP clients hitting the running `yaw daemon` over loopback `/_internal/recall` and `/_internal/qa`, failing fast with `[NOT_READY]` when the daemon is stopped (`0` offline SQLite query bypasses).

## 2. Epistemic Hierarchy (Zero-Theater Persistent Memory Contract)

1. **Corpus Files on Disk Are Ground Truth:** `yaw.db` stores only pointer spans (`rel_path`, 1-indexed lines, byte/char offsets, AST islands), `source_hash` digests, `<f2>` `embedding_f16` vectors, `FTS5` lexical tokens, and compact `embedding_meta` / `citation_graph` artifacts (paired with derived 4-bit `.ivf.<gen>.rabitq` sidecars for full-corpus Stage I/II geometry, with zero 1-bit `rabitq_index` double-storage)—never authoritative copies of corpus prose. Every hydrated passage re-verifies physical bytes on disk.
2. **Librarian Wiki Cards Carry Receipts (`yaw/wiki/`):** Human- or scout-curated Markdown cards under `wiki_root` carry explicit flow-YAML provenance (`sources`, `source_hash`) indexed under `wiki:` prefixes alongside high-density structured SKOS-bridging Markdown (`scope` disambiguation, `## Facts` `[chunk_id=<int>]` bullets compiled to CommonMark `[n]` footnotes + `## Sources` excluded from embeddings/FTS5, and `## Aliases` `skos:altLabel` terms grounded in verified `sources` / `index.doc_titles`, optionally compiled into `yaw/compiled_scout.json` or `.yaw/compiled_scout.json` with zero new SQLite tables). All read surfaces lazily verify returned `wiki:` cards against physical disk via the same provenance helper as read-only `yaw lint` (flagging drifted cards `stale_on_disk=True`, `text=""` even in Tier-0), and live Tier-1 scouting never clobbers fresh existing cards or fabricates `[chunk_id=<int>]` citations.
3. **External Hook Separation:** `yaw` exposes filesystem watching + Streamable HTTP MCP and never couples to a specific agent harness plugin. Projected session logs or external hooks write Markdown into a watched folder cleanly outside `yaw/`.

## 3. Non-Goals & Retired Stack

`yaw` does **not** ship backward-compatibility shims, multi-backend storage abstractions, imperative SQLite bypass writers, standalone offline query bypasses, speculative config knobs, wrapper subclasses (`dspy.Module`, `dspy.BaseLM`, `dspy.Adapter`), or silent fallback retrieval paths.

- **Truthful, Self-Describing Naming & Idiomatic Libraries:** Name every module, class, function, and variable after what it actually is and does so its role is obvious from the name alone—rename atomically whenever an implementation changes (never leave stale library or pattern prefixes such as `Dspy*` on a direct OpenAI client). Always prefer native `cocoindex`, `dspy`, and `fastmcp` idioms (`@coco.fn` / `.as_async`, `build_dspy_tools`, `YawErrorMiddleware`, native `dspy.GEPA` `InstructionProposalSignature`) over hand-rolled abstractions.

The following remain retired unless controlled real-corpus benchmarks prove material gains justifying their complexity:
`rdflib`, OWL 2 RL, `pySHACL`, LLM OpenIE triple extraction, GBNF grammars, `skos:ConceptScheme`, `dspy.RLM` / Deno WASM REPL, and legacy `yaw/daemon/**`.

## 4. Modular Layer Boundaries (`L0`–`L7`)

All production code obeys a strict monotonic layer DAG enforced by [test_architecture.py](tests/core/test_architecture.py) (`0` horizontal sibling imports, `0` cycles, `0` `# noqa`/`C901` suppressions):

```text
yaw/
├── core/        # L0: stdlib-only config, types, atomic I/O, 500-line FIFO logger
├── retrieval/   # L1: Read-only WAL 4-bit IVF, FTS5, Beta-tail surprisal, F1a phrase/NEAR spans, tangent-steered cyclic diffusion + Noisy-OR, D1 residual, H_hyper, E1e Boolean-lattice pursuit, disk hydration (1-HTTP query recall; 0 1-bit RaBitQ/Keff)
├── datasets/    # L1: Content-addressed v2 dataset bundles, singleton disjoint slicing, & evaluation metrics
├── pipeline/    # L2: CocoIndex 1.2.0 AST chunking, LMDB memo, SQLite/FTS5/artifact reconciliation
├── wiki/        # L2: Provenance-verified SKOS-bridging Markdown cards, create_lm, compiled_scout.json loader, & yaw lint
├── runtime/     # L3: Single-engine runtime_lifespan orchestration, semaphore admission, lock-free reload, & lazy scouting
├── qa.py        # L4: Thin bare dspy.ReAct over 4 tools delegating through YawRuntime + wiki drift enforcement
├── mcp_server/  # L5: FastMCP Streamable HTTP adapter (YawErrorMiddleware, HttpSecurityMiddleware, 4+4 public MCP, non-loopback Bearer /mcp & /status, /_internal/*)
├── optimize/    # L5: 4-stage sequential dspy.GEPA compilation over runtime_lifespan (native InstructionProposalSignature)
├── cli/         # L6: Daemon HTTP client & CLI (init, doctor, daemon, recall, qa, lint, consolidate, ingest, optimize, config; lazy-imports yaw.optimize)
└── __main__.py  # L7: `python -m yaw` entrypoint
```

- Modules never import another module's `_private` symbols or access foreign `_` attributes.
- Intermediate `yaw/__init__.py` remains empty (`0` statements); leaf packages (`cli`, `core`, `datasets`, `mcp_server`, `optimize`, `pipeline`, `retrieval`, `runtime`, `wiki`) export declarative `_PUBLIC_API` lazy facades.

## 5. System Invariants & Failure Policy

1. **Declarative Ingestion (`yaw/pipeline/`):** Event-driven `localfs.walk_dir` over `corpus_root` and optional `wiki_root` / `raw_root` (`wiki:`, `raw:`) with dir+subtree exclusions (`DEFAULT_EXCLUDED_PATTERNS`), AST-island parsing, bounded `16,384`-row streaming index/graph builds under a `512 MiB` pre-flight BLOB guard.
2. **Snapshot-Isolated Hydration (`yaw/retrieval/`):** Read paths use `?mode=ro` WAL connections wrapped in `snapshot_tx`; direct `fetch_chunk_pointers(..., strict=True)` fails fast on missing chunks, while `hydrate_ranked_passages(..., strict=False)` degrades live mid-reindex chunk replacement cleanly to `stale_on_disk=True` (`text=""`).
3. **Fail-Fast Semantics:** Transient model retries use `dspy.LM(num_retries=...)` exclusively. Exhausted retries, SQLite errors, invalid TOML config, stopped daemon queries (`[NOT_READY]`), or invariant violations raise the original exception or typed `YawRuntimeError("[CODE]", ...)` immediately.
4. **Zero-SLM Mode & Native Tool Calling:** `qa_model = ""` runs strictly in Tier-0 zero-LLM mode (`0` LM calls; background scouting disabled). QA and GEPA enforce native `dspy.lm15` tool calling (`temperature=1.0`, `tool_choice="required"`) and verify inline `[chunk_id=<int>]` citations against tool observations.

## 6. Authoritative Documentation

- Architecture & schema: [architecture.md](docs/architecture.md)
- Retrieval math & slip contracts: [retrieval-math.md](docs/retrieval-math.md)
- MCP server, Librarian wiki & external hook boundary: [mcp-and-wiki.md](docs/mcp-and-wiki.md)
- Benchmarks, QA harness & scale telemetry: [benchmarks.md](docs/benchmarks.md)
- Zero-Theater roadmap: [roadmap.md](docs/roadmap.md)
- Architectural review & research backlog: [review-backlog.md](docs/review-backlog.md)
