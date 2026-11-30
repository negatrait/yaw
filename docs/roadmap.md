# YAW Roadmap (1.0.0 Gates & Post-1.0)

| Relation | Links |
| --- | --- |
| Owns code | None |
| Rules | [FOUNDATIONAL.md](../FOUNDATIONAL.md), [AGENTS.md](../AGENTS.md) |
| Peers | [architecture.md](architecture.md), [mcp-and-wiki.md](mcp-and-wiki.md), [benchmarks.md](benchmarks.md) |

YAW's core retrieval math, streaming SQLite/FTS5 store, CocoIndex `1.2.0` ingestion, dual `raw/` + `wiki/` roots, fail-open MCP hooks, and `dspy.ReAct` Gold Digger Scout are in place. Before tagging a general-purpose `1.0.0` release aimed at broad engineering adoption, the remaining software-engineering release gates below must be closed; longer-horizon kernel and DSPy optimization research follows post-`1.0.0`.

### Release Track
- **`0.9.0` (current milestone):** Verified core engine (`yaw/retrieval/`, CocoIndex `1.2.0` streaming store, dual `.yaw/raw` + `.yaw/wiki` roots, unified `4 + 4` MCP `write(target="wiki"|"raw")`, fail-open JSON-RPC hooks, and baseline GEPA Gold Digger Scout + 5-rung/7-dataset benchmarks).
- **`1.0.0-rc1`:** Tagged once Part I (Gates 1–8) is cleared; enters a dedicated **swarm bughunt** (adversarial fault injection, container/network/hook edge cases, concurrency, recovery, and cross-platform packaging stress tests).
- **`1.0.0` (GA):** Tagged only after `1.0.0-rc1` clears the swarm bughunt with zero open high/critical defects.

## Part I — 1.0.0 Release Gates (Recall-Only Lift, Adoption & Production Readiness)

### 1. Recall-Only Closed-Loop Wiki Lift & Provenance Graph Wiring
- Production MCP exposes retrieval and write tools only (`recall`, `read_chunk`, `expand_neighbors`, `lexical_grep`, `write` — no `yaw qa`), so self-improving memory must close the loop strictly on `recall` and MCP navigation telemetry.
- **Verified `sources:` Graph Wiring:** In `yaw/retrieval/graph.py` (`_build_citation_csr_streaming`), emit exact directed citation edges `(wiki_chunk -> primary_doc)` directly from verified YAML `sources[].rel_path` rather than relying solely on title-string matches; enforce primary-corpus-only provenance (forbidding `wiki:`-to-`wiki:` loops) and route diffusion/provenance expansion to cited primary docs without displacing primary rank slots.
- **Recall-Only Miss Triggers & Passive MCP Navigation Harvesting:** Replace the overly conservative `log_bf`-only gate (`should_queue_scout`) with parameter-free query-facet Shannon IDF coverage deficit and rank-6..20 `K_eff`/tail dispersion signals; implement passive navigation harvesting at **`L3` (`yaw/runtime/queries.py`)** across `arecall_payload`, `aexpand_neighbors_payload`, `aread_chunk_payload`, and `alexical_grep_payload`—recording `(query, top5, discovered_chunk_ids)` whenever follow-up navigation lands outside top-5—so both `L5` MCP clients (`recall`, `expand_neighbors`, `read_chunk`) and `L4` `yaw/qa.py` share the exact same closed loop with zero `L4 <-> L5` circularity or HTTP loopback overhead.
- **Rank-6..20 Scout Visibility & Hard Admission Gate:** Surface compact previews of ranks `1–5` and `6–20` to the Scout (covering the empirically observed `83.4%` (`121/145`) of `Recall@5` misses already present in ranks `6–20` across `2wiki`, `hotpotqa`, `popqa`, and `nq`) to synthesize reusable entity/concept hubs; enforce a deterministic novelty invariant (must cite >=1 primary chunk outside Pass-1 top-5 or bridge >=2 unconnected primary docs in `CitationGraph`, else `ABSTAIN` at `0 B`) plus an in-memory counterfactual re-rank check before writing to disk (commit only if newly bridged sources move toward top-5 without evicting covered query facets).
- **Cold-Query Tier-0 Precision Audit (`R@5` vs. `R@20` Gap):** Audit and close the cold-query `R@5` vs. `R@20` gap (`nq`: `0.694 -> 0.989`, `popqa`: `0.685 -> 0.915`) before any wiki cards exist (comparing 1-bit RaBitQ quantization against exact `f16` top-20 rescoring and lexical/graph weighting).

### 2. End-to-End Full-Stack Gold Digger Scout (Recall@N + EM + F1) & Bundled Weights
- **Why `0.9.0` Is Not Enough:** On `0.9.0` (`4–44` slips), proxy-trained zero-shot Scout lifts are too small (`+0.0050` to `+0.0242` `R@5`; `-0.0055` to `+0.0461` `F1`) to justify the storage and background compute of wiki slips.
- **End-to-End Full-Stack Training Objective:** Train the Gold Digger Scout directly against the full **Pass-1 -> Pass-2 `Recall@1/@2/@5/@10/@20` + `EM` + `F1` stack**—inserting candidate slips into an isolated live/overlay index and measuring actual Pass-2 retrieval + compiled QA deltas on `missing_gold` and multi-hop joins (penalizing any top-5 eviction or zero-lift bloat)—rather than static local proxies (`gold_doc_f1 + vocab_bridge`).
- **Un-Starved Compute, Few-Shot Demos & Frontier Reflection:** Because the Scout runs asynchronously off the hot path, grant ample turn budget (`max_iters = 8–12`), token budget, and background compute whenever it moves end-to-end metrics. Enable **bootstrapped few-shot demonstrations** (verified multi-hop bridge + `ABSTAIN` traces alongside rich instructions), add decoupled `reflection_model`/`reflection_base_url` (frontier reflection LM rather than 4B reflecting on 4B), remove brevity bias in `ProposeInstruction`, and balance multi-hop + `popqa`/`nq` + ERB splits.
- **Hard `1.0.0-rc1` Quantitative Exit Targets (Must Beat `0.9.0` Decisively, Zero Regressions):**

| Dataset Profile | `0.9.0` Measured P1->P2 Baseline | `1.0.0-rc1` Gate Floor |
| --- | --- | --- |
| Hard multi-hop (`musique`) | `ΔR@5 +0.0242`, `ΔEM -0.0100`, `ΔF1 -0.0055` | `ΔR@5 >= +0.08`, `ΔEM >= +0.04`, `ΔF1 >= +0.06` |
| Entity/single-hop (`popqa`, `nq`) | `ΔR@5 +0.0050` / `+0.0060`, `ΔF1 +0.0012` / `+0.0058` | `ΔR@5 >= +0.10`, `ΔF1 >= +0.05` |
| Near-ceiling multi-hop (`2wiki`, `hotpotqa`) | `ΔR@5 +0.0050`, `ΔEM +0.02` / `+0.01`, `ΔF1 +0.0461` / `+0.0296` | `ΔR@5 >= +0.015` (zero eviction drops), `ΔEM >= +0.05`, `ΔF1 >= +0.08`, `>= 15%` QA turn/token cut |

- **Zero-Regression & Bundle Contract:** Enforce `ΔR@5 >= 0`, `ΔEM >= 0`, `ΔF1 >= 0`, and `0%` ungrounded citations across all evaluated datasets, and bundle verified compiled Scout weights as default package data alongside `yaw/baselines.json` in `pyproject.toml` (keeping `.yaw/compiled_scout.json` as an automatic local override).

### 3. Sub-125ms Full Recall Latency (Zero Regressions) & Sub-50ms Hook Hot Path
- **0.9.0 Disjoint 5-Corpus Baseline (`4,970` queries):** `+Graph Diffusion` (`diffuse_citation`, pre-`Keff`) delivers `0.7882` `Recall@5` / `0.8799` `MRR` at **`26.19 ms` p50** (`39.86 ms` p95), whereas full sentence-level `Keff` reaches `0.3698 / 0.6063 / 0.7921 / 0.8933 / 0.9277` (`R@1/@2/@5/@10/@20`) and `0.8980` `MRR` at **`169.23 ms` p50** (`335.30 ms` p95).
- **Eliminate Redundant Serde & Hot-Path Roundtrips (Zero Math Drift):**
  - **Binary `base64` Embeddings & Zero Pydantic Overhead:** Switch `DspyBatchEmbedder` (`yaw/pipeline/embedder.py:135, 162`) from ASCII float JSON (`encoding_format="float"`) + Pydantic `CreateEmbeddingResponse` parsing (and LiteLLM sync wrapper) to binary `encoding_format="base64"` decoded directly via `np.frombuffer(..., dtype="<f4")` over raw pooled HTTP (with capability fallback only if an endpoint rejects `base64`).
  - **Single-Pass Disk/SQLite Hydration Across `Keff`:** Carry `file_cache` and `ptr_by_pos` from `_prepare` (`yaw/runtime/queries.py:115-136`, `yaw/retrieval/rescore.py:87-118`) into `_finalize` (`yaw/runtime/queries.py:140-149`) to eliminate duplicate `fetch_chunk_pointers` SQLite queries, duplicate file reads, and duplicate `SHA-256` hashing on every `Keff` query.
  - **Remove Wasted Internal Serde:** Eliminate build-dict-then-format-text churn on internal tool paths (`yaw/runtime/queries.py:325-332`) and duplicate `doc_titles` JSON+zlib serialization across `doc_titles_blob` and `citation_graph.graph_blob` (`yaw/retrieval/graph.py:609`, `yaw/retrieval/hydration.py:95`).
- **Eliminate Repeated Disk I/O Churn (P1 Hotspots):**
  - `yaw/runtime/scout.py:99` (`prepare_scout_context`): derive existing slugs via `iter_wiki_card_paths(wiki_root)` instead of reading/YAML-parsing every card via `list_wiki_cards`.
  - `yaw/wiki/lint.py:49-115`: pass a per-run `{rel_path: lines}` file cache through `find_stale_card_sources` and defer `Path.resolve()` syscalls in `verify_wiki_passages_freshness` until a `wiki:` passage is present.
  - `.agents/plugins/yaw/hooks/yaw_session_hook.py`: tail-seek `transcriptPath` (`max(0, size - 65536)`) instead of $O(\text{session\_length})$ byte-0 scans (`:347-363, 426-440`), and use one `hook_state.db` connection per turn while deferring DDL/retention writes to write paths (`:228-285, 386-417`).
  - `yaw/datasets/` & `yaw/optimize.py`: avoid double `manifest.json` parses and full-corpus SHA-256 re-hashes on normal `load_dataset_bundle` (`bundles.py:328-438`), hydrate only `needed_ids` via `content_hash` in `build_bundle_benchmark_slice` (`slicing.py:483-544, 678-727`), and scan/normalize corpus files once across `train+val` in `_precompute_corpus_gold_chunks` (`optimize.py:919-953`, `metrics.py:75-103`).
  - `yaw/qa.py:121-142, 230-254`, `yaw/pipeline/targets.py:150-250`, & `yaw/runtime/state.py:348`: cache stateless `dspy.ReAct` (`load_state(payload)` without double JSON read), skip redundant FTS5 `DELETE` on pure inserts and empty no-op write transactions, and keep `status.json` writes off the event loop.
- **Eliminate Concurrency, Socket & Thread-Pool Bottlenecks (P1 Hotspots):**
  - `yaw/runtime/state.py:260` (`get_ro_conn`) & `yaw/optimize.py:609-644`: replace the single shared `rt.ro_conn` mutex (and per-eval SQLite open/close) with per-thread `?mode=ro` WAL connections via `threading.local()` to restore true SQLite WAL multi-reader concurrency.
  - `.agents/plugins/yaw/hooks/yaw_session_hook.py:107-191`: reuse one keep-alive `http.client.HTTPConnection` across all 4 MCP hook requests instead of 4 separate `urllib` sockets.
  - `yaw/runtime/queries.py:325` & `yaw/runtime/scout.py:227`: execute sync sparse tools directly on the calling worker thread (eliminating `call_on_loop` -> `asyncio.to_thread` double-thread ping-pong) and cache the tool-bound Scout predictor on `rt` (plus skip double normalization in `yaw/pipeline/embedder.py:226`).
- **Eliminate Retrieval Vectorization & Algorithmic Waste (P1/P2 Hotspots):**
  - `yaw/retrieval/lexical.py:106-194` & `yaw/retrieval/search.py:598-600`: keep postings as sorted `NDArray[np.int32]` (killing `.tolist()` / 3× Python `set` copies / `np.fromiter`) and pass `max_df_filter` from `expand_citation_neighbors`.
  - `yaw/retrieval/search.py:274-323, 414-425` & `yaw/retrieval/graph.py:110-135, 846-931`: reuse cached `edge_beta_lut` / row-masked operators on filtered queries, reuse `cg.cpmi_*`/`cg.pmi_*` + `np.add.reduceat` in `_build_pmi_buffers`, iterate `range(nd)` in `build_title_index`, and replace the full-`N` fallback sort in `_distinct_pool` with geometric `4×` `k_pool` growth or vectorized per-doc scatter.
  - `yaw/retrieval/diffusion.py:165-207`, `yaw/retrieval/search.py:72-381`, & `yaw/core/types.py:219-251`: keep `l_pos`/`l_buf` in `float32`, skip `el_f` multiplies and redundant `eligible` scans when `all_elig=True`, and pass `frontmatter_end` to eliminate $O(L^2)$ heading rescans.
- **Full-Precision `recall()` Gate (`<= 125 ms` Cold p50, `~28 ms` Warm, Zero Regressions):**
  - Parallelize multi-batch `Embedder.acall()` via `asyncio.gather` under `_async_slot()` (`yaw/pipeline/embedder.py:159-167`).
  - Skip single-sentence chunks in `hydrate_keff_sentences` (`yaw/retrieval/rescore.py:115`, exact identity `delta_sent == 0`) and prune provably rank-inert low-`a0_sub` candidates via exact Hop-0 mass bounds before HTTP.
  - Cache normalized `<f2>` sentence matrices in memory inside `RetrievalIndex` keyed by `(chunk_id, source_hash)` (bounded FIFO, auto-cleared on reload).
- **Zero-HTTP Cold `Keff` Path (`~25–30 ms` Total Full-`Keff` Recall) & `< 50 ms` Hook Gate:**
  - Evaluate ingest-time pre-computed quantized (1-bit/4-bit) sentence codes for multi-sentence chunks (`len(sents) >= 2`) to eliminate query-time `Keff` HTTP calls completely (`< 2 ms` cold `Keff`), gated strictly on zero `Recall@N`/`MRR` regression and index-footprint budget.
  - Expose a fast hook recall mode (`PreInvocation`) keeping involuntary context injection `< 50 ms` p50 while explicit `recall()` retains full `Keff` precision at `<= 125 ms` p50.

### 4. Container-to-Container MCP Networking, Auth & OCI Packaging
- Currently `_validate_loopback_bind` and `_LoopbackGuardMiddleware` in `yaw/mcp_server.py` strictly reject non-loopback binds (`0.0.0.0`) and non-loopback `Host` headers (`403 Forbidden`), which blocks sibling Docker containers calling `http://yaw:13306/mcp`.
- Gate: add opt-in non-loopback binding gated by an explicit bearer token (`YAW_AUTH_TOKEN`) and `allowed_hosts` (preserving zero-config loopback safety by default), plus an official `Dockerfile`, `docker-compose.yml` (with a local inference sidecar profile), and automated PyPI / GHCR release workflows.

### 5. Zero-Friction Install & Onboarding (`>=3.12,<3.15`, `yaw init`, `yaw doctor`)
- `pyproject.toml` currently pins `requires-python = ">=3.14"` and over-pins several scientific/utility libraries to recent snapshot versions, creating an immediate adoption cliff on standard `3.12`/`3.13` Linux containers and laptops, while `yaw.toml` assumes a pre-configured `http://127.0.0.1:8888/v1` endpoint.
- Gate: target **`requires-python = ">=3.12,<3.15"`** (parenthesizing the 12 PEP 758 `except (...)` handlers across `yaw/`, `tests/`, and `scripts/` for `>=3.13`, and replacing `PurePosixPath.full_match` in `yaw/retrieval/lexical.py:59` for `>=3.12`) alongside prebuilt OCI images and `uvx yaw`; loosen over-pinned core bounds per the compatibility envelope below; add `yaw init` (auto-detecting reachable Ollama, `llama.cpp`, or `OPENAI_API_KEY` endpoints, creating `.yaw/raw` + `.yaw/wiki`, and writing a working `yaw.toml`); and add `yaw doctor` (one-shot check of endpoint reachability, embedding dimensions, SQLite WAL/FTS5 health, daemon status, and MCP JSON-RPC handshake).

| Dependency | Current Pin | Safe Floor | Upper Ceiling | Verified Basis |
| --- | --- | --- | --- | --- |
| **Python** | `>=3.14` | `>=3.12` | `<3.15` | `>=3.13`: 12 PEP 758 `except` handlers; `>=3.12`: `PurePosixPath.full_match` (`yaw/retrieval/lexical.py:59`), `<3.12` breaks PEP 695 generics, `typing.override`, & NumPy/SciPy; `<3.15` required by `dspy`'s `gepa` marker (`python_version < "3.15"`) |
| `cocoindex` | `>=1.2.0` | `>=1.2.0` | `<2.0` | Requires v1 APIs (`TargetHandler`, `mount_table_target`, `statediff`, `CodeSource`, `fingerprint_str`); supports Python `>=3.11` |
| `dspy[openai]` | `>=3.5.0` | `>=3.5.0` | `<4.0` | Requires bundled `dspy.lm15` + `register_provider`, `ReAct` `termination_reason`/`tool_choice`, and `dspy.GEPA`; supports Python `>=3.10,<3.16` |
| `fastmcp` | `>=4.2.0` | `>=4.0.0` | `<5.0` | Requires `FastMCP(..., strict_input_validation=True)`, `ToolResult`, and `http_app` (which also exposes native `allowed_hosts`/`auth`); supports Python `>=3.11` |
| `numpy` | `>=2.5.4` | `>=2.0.0` | `<3.0` | Uses `np.bitwise_count` (added in `2.0`); `2.5+` requires Python `>=3.12`, while `scipy 1.18.1` caps `numpy<2.8` |
| `scipy` | `>=1.18.1` | `>=1.15.0` | `<2.0` | Requires `sp.csr_array` 1D/2D indexing, `get_blas_funcs`, `special.betainc`/`betaln`, NumPy `2.x`, and Python `3.13` wheels (`1.14.0` bare minimum) |
| `filelock` | `>=3.32.7` | `>=3.13.0` | `<5.0` | Uses only basic `FileLock`/`Timeout`; `4.3.0` already verified (Python `>=3.11`) |
| `pyyaml` | `>=6.0.4` | `>=6.0.1` | `<7.0` | Uses only `safe_load`/`YAMLError`; `6.0.1` matches `dspy`'s floor (Python `>=3.10`) |

### 6. Multi-Harness Hook & Plugin Distribution
- Keep `.agents/plugins/yaw/hooks/yaw_session_hook.py` as a single stdlib fail-open JSON-RPC `2.0` Streamable HTTP MCP client, and ship thin manifest adapters (e.g., `yaw hooks install --target <harness>`) covering Claude Code, Cursor, Codex CLI, OpenCode, and generic MCP harnesses.

### 7. Self-Healing Cron Loop (`yaw lint --heal`) & Raw Ingestion Ergonomics
- Turn `yaw lint` `STALE_SOURCE` drift reports into bounded, automated Scout re-queuing (`yaw lint --heal`) suitable for unattended container/systemd cron, archiving retired/invalidated claims cleanly.
- Extend plain-Markdown SKOS-bridging wiki cards (`skos:altLabel`, `skos:related`) with typed provenance-locked cross-document relations (`implements`, `supersedes`, `contradicts`), where **every edge requires a physical `source_hash` receipt**.
- Add an optional `yaw ingest <file|url>` command to convert PDF/HTML articles and external notes into `.yaw/raw` Markdown without bloating core runtime dependencies.

### 8. Dogfooding, Temporal Evolution & Cold-Session Agent A/B Proof
- Point `yaw.toml` at a real multi-module codebase (starting with `yaw` itself using dir+subtree exclusions in `DEFAULT_EXCLUDED_PATTERNS`), connect live MCP + fail-open `PreInvocation`/`Stop` session-log projection hooks into `.yaw/raw`, and measure incremental update latency and AST-island span precision.
- Add a deterministic live-CocoIndex evolution harness in `tests/test_temporal_evolution.py` (`<= 110 LOC`, `0` prod LOC in `yaw/` or `yaw/datasets/`, zero `LongMemEval`/LLM-judge bloat) running a 3-phase protocol: `t0` baseline -> `t1` Gate 1 wiki bridge `Recall@5` lift -> `t2` direct corpus disk edit + `write_raw_and_sync` overwrite with an explicit `rt.index_generation`/`reconcile_waiters` sync barrier and `top_k=5` co-occurrence, asserting `0%` stale ghost prose, `stale=True` + `text=""` on drifted `wiki:` hits, `STALE_SOURCE` in `lint_wiki`, and Tier-1 re-scout self-heal recovery.
- Measure cold-session recall on identical frontier agents with YAW hooks ON vs. OFF under strict zero-theater grading: **zero ungrounded claims**, **current truth wins over superseded edits**, and **measurable turn, input-token, and wall-time reduction** vs. unindexed exploration.

### Persistent-Memory Anti-Spaghetti Guardrails (Rejected Complexity)
Swarm red-teaming established that the following persistent-memory additions add negative or zero net value over YAW's `SHA-256` `fingerprint_str` provenance and 5-table SQLite SSOT, and remain **explicitly rejected**:

| Rejected / Deferred Proposal | Verdict | Why Rejected / Existing Alternative |
| --- | --- | --- |
| Bi-temporal YAML (`valid_from`, `valid_until`, `supersedes`) | **KILLED (`0 LOC`)** | `<= 0` `Recall@5` lift; risks 4B SLM false tombstoning and `wiki:`-to-`wiki:` supersession cycles (violating Gate 1); redundant with disk `SHA-256` `fingerprint_str` + `kind="contradiction"` + Git history. |
| Fresh-card LLM merge/patch evolution | **KILLED (`0 LOC`)** | Keep `yaw/runtime/scout.py` never-clobber on fresh cards (atomic overwrite only when stale); patching risks provenance laundering, embedding dilution, `max_body_bytes` oscillation, and LMDB churn. |
| `.yaw/raw` compaction & zero-hit card pruning | **KILLED (`0 LOC`)** | Hit counters violate 5-table SQLite SSOT (`FOUNDATIONAL.md` §1) and `?mode=ro` reads (§5.2); TTL/decay knobs violate `AGENTS.md`; pruning harms long-tail entity recall; lossy compaction destroys `.yaw/raw` ground truth (use deterministic `STALE_SOURCE` in `yaw lint` / Gate 7 `--heal`). |
| `authored_by` / `status` trust tiers | **KILLED (`0 LOC`)** | `0.000` Recall/Temporal lift; scalar trust boosts corrupt calibrated `log_bf`/`Keff`; MCP callers can spoof `authored_by="human"`; only `source_hash` verification is unfalsifiable. |
| `LongMemEval` / LLM-judge datasets | **KILLED (`0` `yaw/datasets/` LOC)** | Replaced by the deterministic `tests/test_temporal_evolution.py` (`<= 110 LOC`) + Gate 8 cold-session coding-agent A/B proof. |

## Part II — Post-1.0 Scale & Research

### 9. `1.0.0-rc1` Swarm Debugging & Live Gate Verification Round (First Post-Push Work Item)
- Run a dedicated blind Critic + swarm debugging sweep directly against the pushed `origin/dev` `1.0.0-rc1` snapshot (continuing from audit rounds `R1–R10`).
- Execute the remaining live-model/session gates on real inference endpoints: Gate 2 live `dspy.GEPA` Scout training (`yaw optimize dspy`) to produce verified bundled `yaw/compiled_scout.json` weights (and register them in `pyproject.toml` `[tool.setuptools.package-data]`) plus the Gate 8 live cold-session coding-agent A/B study.
- Re-run full multi-corpus benchmark parity and latency profiling on freshly rebuilt `1.0.0-rc1` SQLite indexes (`2-element` `YCG1` metadata).

### 10. Sub-20ms `2M+` Recall Kernel & Full-Corpus ERB Verification
- Pure Python/NumPy hits a `~237–251 ms` GIL wall at `N = 2,083,651, D = 768`.
- Next performance gear: evaluate a zero-sidecar SIMD 4-bit nibble FastScan (`vpshufb`) or C extension over the existing SQLite `codes_blob` to push `2M+` dense scoring under `< 20 ms`, followed by full `512k`-doc / `5,755`-query Enterprise RAG Benchmark verification.

### 11. Harness-Driven DSPy Optimization & Sleep-Time Graph Consolidation
- Off-thread async `dspy.ReAct` Gold Digger scouting (`search_passages`, `expand_neighbors`, `lexical_grep`, `read_chunk`, `SHA-256` provenance verification) is implemented cleanly on top of DSPy optimizers (`dspy.GEPA` + bootstrapped few-shot examples) without requiring weight updates.
- Because local RL/GRPO fine-tuning exceeds an `8 GiB` VRAM laptop GPU budget, post-`1.0.0` Scout and QA adaptation stays strictly within DSPy prompt/example optimization (`dspy.GEPA` and sibling DSPy teleprompters), hooking the coding-agent harness itself up as an external instruction proposer over failure traces, counterfactual `ΔRecall@5 / KB`, and `ABSTAIN` diagnostics.
- Pair this with deterministic offline "sleep-time" graph consolidation mining structural blind spots (high-PMI entity pairs lacking direct citation edges) so wiki cards lift cold, unseen queries as well.

### 12. Residual-FSM Pursuit Kernels & Residual-Steered `Keff`
- **Current Baseline & Bottleneck (`yaw/retrieval/diffusion.py` `rerank_twospace_orth`):** Greedy reranking already acts as a finite-state pursuit machine with state $s_t = (Q_t,\; \text{cov}_t,\; L_t)$ — orthonormal basis $Q_t$ (`_update_orth_basis`), uncovered `fts5vocab` RSJ bitmask $\text{cov}_t$ (`cov |= lex_b[best]`), and 1-bit Cholesky factor $L_t$ (`_update_1bit_chol`) — but currently re-projects `v_64` in $O(k^2 m D)$ and runs dense boolean lexical matrix products every step. Execute sub-stages sequentially (`12a -> 12b -> 12c -> 12d`) against exact parity and statistical exit gates:
- **`12a` — Exact Schur-Complement & `uint64` Bitmask Pursuit Kernel (Pure Speedup):**
  - Precompute $G_0 = V V^\top \in \mathbb{R}^{m \times m}$ and $c_0 = V q \in \mathbb{R}^m$ once before step `0` (preserving `G_ii` diagonal norms and $\alpha_0^2 = \|q\|_2^2$). At each step, normalize $u = G[:, \text{best}] / r_{\text{best}}$ and $\gamma = c[\text{best}] / r_{\text{best}}$ (skipping basis rank-1 update when $r_{\text{best}} \le 10^{-8}$), update $G \leftarrow G - u u^\top$, $c \leftarrow c - \gamma u$, $\alpha^2 \leftarrow \max(0, \alpha^2 - \gamma^2)$, and read $\rho_p(i) = \text{clip}(c_i / (\sqrt{\max(G_{ii}, 0)} \cdot \alpha), 0, 1)$ in $O(m)$ per step.
  - Pack query lexical features ($\le 64$ anchors/title-refs, keeping vectorized array fallback only if `n_feat > 64`) into `uint64[m]`, initialize `uncov_nats` once before step `0`, and subtract only newly covered bits (`newly = mask[best] & ~cov`), reducing saturated steps (`newly == 0` / `~cov == 0`) to $O(1)$ no-ops.
  - **Exit Gate:** `0` ranking diffs across all `4,970` disjoint benchmark queries vs `rerank_twospace_orth` (`rtol=0` order parity) and `< 1 ms` CPU rerank at `m = 50, k = 20, D = 768`.
- **`12b` — Residual-Steered `Keff` & Certified Saturation Halting (`yaw/retrieval/rescore.py`, `SearchResult`):**
  - After step `0` commits `pool[0]`, evaluate candidate sentences already hydrated and cached in `RetrievalIndex.sent_vec_cache` (`0` extra embedding HTTP roundtrips) against **both** raw $q$ and the normalized post-step-1 residual $q_\perp^{(1)} = q - (v_0^\top q) v_0$ calibrated in $d_{\text{eff}} - 1$ alongside $\neg\text{cov}_1$, targeting multi-hop bridges sitting just shy of top-2 that lose raw cosine mass to facet 1.
  - Expose terminal pursuit saturation telemetry $(\alpha_k^2,\; \text{cov\_frac}_k)$ on `SearchResult` so session hooks and Tier-1 QA (`yaw/qa.py`) can halt passage expansion early once unexplained energy and uncovered lexical anchors saturate.
  - **Exit Gate:** Paired-bootstrap significant `Recall@2` / `Recall@5` lift (`p < 0.01`, zero per-dataset regressions) on `musique` & `2wikimultihopqa`, `0` added embedding/SQLite I/O latency in `Keff`, and `>= 10%` hook/QA prompt token reduction at `>= 0` `EM`/`F1`.
- **`12c` — Lazy `Keff`-in-the-Loop & Pool Widening (`m = 20 -> 200`) via Branch-and-Bound Max-Heap:**
  - At `m = 20` in RAM, lazy heaps do not beat the $O(k m)$ Schur-complement kernel (`12a`); the real payoff is **Lazy `Keff`-in-the-loop** and widening the rerank pool `m = 20 -> 200`.
  - **Submodularity Boundary:** Uncovered lexical RSJ nats $I_{\text{lex,uncov}}(j \mid S_t)$ is exact monotone submodular (marginal gain only drops as $\text{cov}_t$ fills) and 1-bit Cholesky $d_{1\text{b},j}$ is strictly non-increasing, whereas normalized orthogonal cosine $\rho_\perp(j) = (v_\perp^\top q_\perp)/(\|v_\perp\|\|q_\perp\|)$ is non-monotone (projecting out a distractor can slightly raise a bridge passage's residual cosine — the classic OMP suppressor effect). Exact lazy pruning therefore uses a valid $\alpha_t^2$-bounded ceiling $\text{UB}(j) = \log p_j + (\alpha_t^2 I_{\text{null}}(\cdot) + I_{\text{lex,uncov}}(j \mid S_t)) / t_{\text{path}}$.
  - **Lazy `Keff` Dispatch:** Maintain a max-heap of cheap upper bounds $\text{UB}(j)$; pop top candidate $j^*$; only if its bound is stale, re-evaluate it or run expensive sentence-level `Keff` embedding on **just $j^*$**; if its refreshed score still beats `#2`'s $\text{UB}$, emit $j^*$ immediately without touching or embedding the rest of the pool.
  - **Exit Gate:** Exact parity with exhaustive `Keff` at significantly fewer sentence-embedding HTTP calls and/or statistically significant `Recall@5`/`Recall@10` lift from widening `m = 20 -> 200` with lower p50/p95 latency.
- **`12d` — Zero-Parameter Beam-$B$ Viterbi (`Premise -> Bridge -> Closure / HALT`) to Unlock `Recall@1`:**
  - **Greedy (`B = 1`) Structural Blind Spot:** `step = 0` locks Rank 1 (`pool[0]`) forever. If Rank 1 is a noisy distractor shouting Entity A slightly louder than the true Hop-1 doc at Rank 2, greedy commits to Rank 1, deflates the wrong subspace $Q_1$, and strands the real chain `(Rank 2 -> Rank 7)` — which is why `Recall@1` barely moved across greedy arms.
  - **3-State Latent Trajectory Decoding (`B = 3..4`, `~0.5 ms`):** Model the query as a 3-state latent chain — **Premise (anchor) -> Bridge (CSR/PMI + residual) -> Closure / HALT** — decoded with Beam-$B$ Viterbi over the compact `12a` Schur-complement state to compare joint trajectory scores `(Rank 1 -> best continuation)` against `(Rank 2 -> best continuation)`. When Rank 2 has a strong CSR citation/PMI transition to Rank 7 that together cover query RSJ terms and collapse $\alpha_t^2$, `(Rank 2, Rank 7)` outvotes a dead-end Rank 1 and lifts both into Top-2.
  - **Zero-Parameter Calibration:** Every emission and transition term is already calibrated in nats ($\log p_j$, CSR transition log-prob, uncovered RSJ nats, spherical-null Beta nats) — zero hand-tuned HMM probability tables and zero supervised training required.
  - **Exit Gate:** Must statistically outperform greedy `12a` on `4,970`-Q `Recall@1`, `Recall@2`, and `Recall@5` (paired bootstrap `p < 0.01`, zero per-dataset regressions) within `< 2 ms` added CPU rerank latency; otherwise discard cleanly (`FOUNDATIONAL.md` §3).
