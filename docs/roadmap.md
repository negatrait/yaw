# YAW Post-1.0 Roadmap (Zero-Theater Phase)

| Relation | Links |
| --- | --- |
| Owns code | None |
| Rules | [FOUNDATIONAL.md](../FOUNDATIONAL.md), [AGENTS.md](../AGENTS.md) |
| Peers | [architecture.md](architecture.md), [mcp-and-wiki.md](mcp-and-wiki.md), [benchmarks.md](benchmarks.md) |

Now that `yaw 1.0.0` ships a clean, streaming, zero-fallback engine on plain SQLite, post-1.0 work shifts strictly to **real-world epistemic usefulness and hardware throughput**, gated by empirical evidence rather than synthetic benchmark theater.

## 1. Dogfood Phase 1 — Repo-Self-Indexing & Live MCP Validation
- Point `yaw.toml` at a real multi-module codebase (starting with `yaw` itself using dir+subtree exclusions in `DEFAULT_EXCLUDED_PATTERNS`), start `yaw daemon`, connect via Streamable HTTP MCP, and measure live ingestion speed, incremental update latency on git checkouts/edits, AST-island span precision, and multi-hop code+doc recall friction.

## 2. Dogfood Phase 2 — External Session-Log Projector & Cold-Session Amnesia Eval
- Build a standalone external hook/script (`Stop` event) outside `yaw/` that projects raw harness logs into scrubbed Markdown `decision` / `dead-end` / `postmortem` notes with explicit repo `source_hash` / commit anchors.
- Measure cold-session recall on real historical engineering decisions and dead ends under strict zero-theater grading: **zero ungrounded claims**, **current truth wins on superseded edits**, and **measurable turn/token reduction** vs. unindexed exploration.

## 3. Autonomous Librarian Triage & Provenance-Locked Relations
- Turn `yaw lint` `STALE_SOURCE` drift reports into bounded, reviewable wiki card maintenance (re-anchoring valid claims to new `source_hash` spans, recording `superseded_by` links, or retiring invalidated cards).
- Extend plain-Markdown SKOS-bridging wiki cards (`skos:altLabel`, `skos:related`) with typed provenance-locked cross-document relations (`implements`, `supersedes`, `contradicts`) where **every edge requires a physical `source_hash` receipt** so terminology drift across code and RFCs connects without ungrounded LLM hallucination or extra ontology libraries.

## 4. Sub-20ms `2M+` Recall Kernel & Full-Corpus ERB Verification
- Pure Python/NumPy hits a `~237–251 ms` GIL wall at `N = 2,083,651, D = 768`.
- Next performance gear: evaluate a zero-sidecar SIMD 4-bit nibble FastScan (`vpshufb`) or C extension over the existing SQLite `codes_blob` to push `2M+` dense scoring under `< 20 ms`, followed by full `512k`-doc / `5,755`-query Enterprise RAG Benchmark verification.
