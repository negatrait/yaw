# YAW Roadmap (1.0.0 Gates & Post-1.0)

| Relation | Links |
| --- | --- |
| Owns code | None |
| Rules | [FOUNDATIONAL.md](../FOUNDATIONAL.md), [AGENTS.md](../AGENTS.md) |
| Peers | [architecture.md](architecture.md), [mcp-and-wiki.md](mcp-and-wiki.md), [benchmarks.md](benchmarks.md) |

YAW's core retrieval math, streaming SQLite/FTS5 store, CocoIndex `1.2.0` ingestion, dual `raw/` + `wiki/` roots, fail-open MCP hooks, and `dspy.ReAct` Gold Digger Scout are in place. On `dev`, the software-engineering implementation of `1.0.0-rc1` (Part I, Gates 1–8) is largely complete; before tagging `1.0.0` GA for broad engineering adoption, the remaining open live-verification gates (live Gate 2 Scout compilation/bundling, live Gate 3 latency re-benchmarking, live Gate 8 cold-session agent A/B study) and the Section 9 RC1 swarm bughunt must clear. Longer-horizon kernel and DSPy optimization research follows post-`1.0.0`.

### Release Track
- **`0.9.0` (baseline):** Verified core engine (`yaw/retrieval/`, CocoIndex `1.2.0` streaming store, dual `.yaw/raw` + `.yaw/wiki` roots, unified `4 + 4` MCP `write(target="wiki"|"raw")`, fail-open JSON-RPC hooks, and baseline GEPA Gold Digger Scout + 5-rung/7-dataset benchmarks).
- **`1.0.0-rc1` (current `dev` milestone):** Code/test gates across Gates 1, 4, 5, 6, 7 and the engineering portions of Gates 2, 3, and 8 are implemented on `dev` (awaiting release version bump from `0.9.0` in `pyproject.toml`, remaining live inference/latency/A-B verification gates, and the dedicated **swarm bughunt** in Section 9).
- **`1.0.0` (GA):** Tagged only after `1.0.0-rc1` clears the remaining live-verification gates (Gates 2, 3, 8) and the Section 9 swarm bughunt with zero open high/critical defects.

## Part I — 1.0.0 Release Gates (Recall-Only Lift, Adoption & Production Readiness)

### 1. Recall-Only Closed-Loop Wiki Lift & Provenance Graph Wiring — **Implemented (`dev`)**
- Production MCP exposes retrieval and write tools only (`recall`, `read_chunk`, `expand_neighbors`, `lexical_grep` via tools/resources, `write` — no `yaw qa`), closing the self-improving memory loop strictly on `recall` and MCP navigation telemetry.
- **Verified `sources:` Graph Wiring (`yaw/retrieval/{graph,blob}.py`):** `build_citation_graph` emits exact directed citation edges `(wiki_chunk -> primary_doc)` directly from verified YAML `sources[].rel_path` rather than relying solely on title-string matches, enforces primary-corpus-only provenance (forbidding `wiki:`-to-`wiki:` loops), and routes diffusion/provenance expansion to cited primary docs without displacing primary rank slots.
- **Recall-Only Miss Triggers & Passive MCP Navigation Harvesting:** `should_queue_scout` (`yaw/wiki/scout.py`) combines `log_bf <= log(2)`, `top1_cosine < 1 / sqrt(max(2, d_eff))`, parameter-free query-facet Shannon IDF coverage deficit, and rank-6..20 `K_eff`/tail dispersion signals. Passive navigation harvesting lives at **`L3` (`yaw/runtime/{harvest,recall_ops,queries}.py`)** across `arecall_payload` / `recall_payload_sync`, `aexpand_neighbors_payload`, `aread_chunk_payload`, and `alexical_grep_payload`—recording session-scoped `nav_recent_recalls` (`(query, top5, discovered_chunk_ids)`) whenever follow-up navigation lands outside top-5 (`fast=True` isolated from scout/harvest side-effects), shared identically by `L5` MCP clients and `L4` `yaw/qa.py` with zero `L4 <-> L5` circularity.
- **Rank-6..20 Scout Visibility & Hard Admission Gate:** `ScoutCardSignature` and `prepare_scout_context` surface compact previews of Pass-1 ranks `1–5` and `6–20` (targeting the `83.4%` (`121/145`) of `Recall@5` misses observed in ranks `6–20` across `2wiki`, `hotpotqa`, `popqa`, and `nq`); `evaluate_scout_prediction` (`yaw/wiki/scout.py`) enforces the deterministic novelty invariant (must cite >=1 primary chunk outside Pass-1 top-5 or bridge >=2 unconnected primary docs in `CitationGraph`, else `ABSTAIN`), and `passes_counterfactual_rerank` (`yaw/runtime/scout.py` -> `eval_counterfactual_rerank` in `yaw/retrieval/search.py`) gates disk writes on counterfactual re-rank lift without evicting covered query facets.
- **Cold-Query Tier-0 Precision Audit (`R@5` vs. `R@20` Gap):** Quantized vs. exact `f16` rescoring and lexical/graph weighting parity across the `0.9.0` `R@5` vs. `R@20` headroom (`nq`: `0.694 -> 0.989`, `popqa`: `0.685 -> 0.915`) is queued alongside the live Gate 3 / Section 9 multi-corpus parity re-benchmark on `1.0.0-rc1` indexes.

### 2. End-to-End Full-Stack Gold Digger Scout (Recall@N + EM + F1) & Bundled Weights — **Code Implemented (`dev`); Live Compile Open**
- **Why `0.9.0` Was Not Enough:** On `0.9.0` (`4–44` slips), proxy-trained zero-shot Scout lifts were too small (`+0.0050` to `+0.0242` `R@5`; `-0.0055` to `+0.0461` `F1`) to justify the storage and background compute of wiki slips.
- **Implemented on `dev`:**
  - `yaw/optimize/` (`scout_gepa_metric` -> `evaluate_scout_pass2_delta`) trains the Gold Digger Scout directly against the full **Pass-1 -> Pass-2 `Recall@N` + compiled QA `EM` + `F1` stack** over an isolated overlay index, penalizing top-5 evictions and zero-lift bloat.
  - `SCOUT_MAX_ITERS = 10`, decoupled `reflection_model`/`reflection_base_url` in `YawConfig` (`yaw/core/config.py`) and `yaw/optimize/`, and native `dspy.GEPA` `InstructionProposalSignature` are wired into `optimize_dspy`.
  - `load_compiled_scout` (`yaw/wiki/scout.py`) loads bundled `importlib.resources.files("yaw").joinpath("compiled_scout.json")` with `.yaw/compiled_scout.json` (`compiled_scout_path`) as an automatic local override.
- **Remaining Open Live Gate (Before `1.0.0` GA):** Run live `yaw optimize dspy` against real inference endpoints to clear the `1.0.0-rc1` gate floors below (`ΔR@5 >= 0`, `ΔEM >= 0`, `ΔF1 >= 0`, `0%` ungrounded citations across all evaluated datasets), generate verified `yaw/compiled_scout.json`, and register it in `pyproject.toml` `[tool.setuptools.package-data]`.

| Dataset Profile | `0.9.0` Measured P1->P2 Baseline | `1.0.0-rc1` Gate Floor |
| --- | --- | --- |
| Hard multi-hop (`musique`) | `ΔR@5 +0.0242`, `ΔEM -0.0100`, `ΔF1 -0.0055` | `ΔR@5 >= +0.08`, `ΔEM >= +0.04`, `ΔF1 >= +0.06` |
| Entity/single-hop (`popqa`, `nq`) | `ΔR@5 +0.0050` / `+0.0060`, `ΔF1 +0.0012` / `+0.0058` | `ΔR@5 >= +0.10`, `ΔF1 >= +0.05` |
| Near-ceiling multi-hop (`2wiki`, `hotpotqa`) | `ΔR@5 +0.0050`, `ΔEM +0.02` / `+0.01`, `ΔF1 +0.0461` / `+0.0296` | `ΔR@5 >= +0.015` (zero eviction drops), `ΔEM >= +0.05`, `ΔF1 >= +0.08`, `>= 15%` QA turn/token cut |

### 3. Sub-125ms Full Recall Latency (Zero Regressions) & Sub-50ms Hook Hot Path — **Code Implemented (`dev`); Live Benchmark Open**
- **0.9.0 Disjoint 5-Corpus Baseline (`4,970` queries):** `+Graph Diffusion` (`diffuse_citation`, pre-`Keff`) delivered `0.7882` `Recall@5` / `0.8799` `MRR` at **`26.19 ms` p50** (`39.86 ms` p95), whereas full sentence-level `Keff` reached `0.3698 / 0.6063 / 0.7921 / 0.8933 / 0.9277` (`R@1/@2/@5/@10/@20`) and `0.8980` `MRR` at **`169.23 ms` p50** (`335.30 ms` p95).
- **Implemented on `dev` (Serde, Disk I/O, Concurrency & Vectorization Eliminated):**
  - **Binary `base64` & Concurrent Embedding Batches (`yaw/pipeline/embedder.py`):** `OpenAIBatchEmbedder` requests `encoding_format="base64"` decoded directly via `np.frombuffer(..., dtype="<f4")` (falling back to `"float"` only if rejected) and dispatches multi-batch `acall` requests concurrently via `asyncio.gather` under `_async_slot()`.
  - **Single-Pass Hydration & Cache Reuse (`yaw/retrieval/rescore.py`, `yaw/retrieval/graph.py`, `yaw/retrieval/slip.py`):** `SentenceRescorePlan` carries `ptr_by_pos`, `cand_vecs`, and `hydrated_files` from `prepare_search_rescore` to `finalize_search_rescore`; `doc_titles` is persisted solely in `doc_titles_blob`; `format_passages_text` in `yaw/retrieval/slip.py` eliminates duplicate formatting churn; single-sentence chunks are skipped (`delta_sent == 0`), inert low-`a0_sub` candidates are pruned via Hop-0 mass bounds, and `<f2>` sentence matrices are memoized in `RetrievalIndex.sent_vec_cache` keyed by `(chunk_id, source_hash)`.
  - **Hot-Path Disk I/O, Threading & Hook Keep-Alive:** `prepare_scout_context` (`yaw/runtime/scout.py`) uses `iter_wiki_card_paths`; `yaw/wiki/lint.py` threads per-run `file_cache` / `path_cache` and defers `Path.resolve()` in `verify_wiki_passages_freshness`; `yaw/runtime/session_hook.py` and `.agents/plugins/yaw/hooks/yaw_session_hook.py` tail-seek `65536` bytes and reuse persistent HTTP connections; `yaw/runtime/state.py` and `yaw/optimize/` use per-thread `?mode=ro` SQLite connections; `yaw/qa.py` caches stateless `dspy.ReAct` (`read_react_dspy_artifact`); and `recall(..., fast=True)` (`yaw/mcp_server/`, `yaw/runtime/recall_ops.py`) provides sub-30ms hook recall without `Keff` HTTP roundtrips.
  - **Vectorized Retrieval & Lexical Cleanup (`yaw/retrieval/`):** Sorted `int32` postings (`lexical.py`, `fts_query.py`), cached `edge_beta_lut`, `float32` diffusion buffers (`diffusion.py`), and `frontmatter_end` heading scan hints (`core/types.py`).
- **Remaining Open Live Gate (Before `1.0.0` GA):** Re-benchmark full-precision `recall()` on freshly rebuilt `1.0.0-rc1` indexes to verify `<= 125 ms` cold p50 (`~28 ms` warm) and `< 50 ms` hook hot-path p50 with zero `Recall@N`/`MRR` regression (evaluating ingest-time quantized sentence codes only if cold `Keff` HTTP still exceeds `125 ms`).

### 4. Container-to-Container MCP Networking, Auth & OCI Packaging — **Implemented (`dev`)**
- `yaw/mcp_server/` (`server.py`, `security.py`, `routes.py`) enforces `validate_bind_parts`, `validate_server_bind`, native `YawErrorMiddleware`, and `HttpSecurityMiddleware`: loopback binds (`127.0.0.1`, `localhost`, `::1`) remain zero-config safe by default, while non-loopback binds (e.g. `0.0.0.0` for sibling Docker containers) are permitted when both `auth_token` (or `YAW_AUTH_TOKEN`) and `allowed_hosts` are configured, enforcing `Host`/`Origin` `403` validation and constant-time `Authorization: Bearer` auth (`401`) on `/mcp` and non-loopback `/status`.
- Repository root ships `Dockerfile` (`python:3.13-slim`, non-root `yaw` user, `/healthz` healthcheck) and `docker-compose.yml` (`yaw` + `local-inference` Ollama profile); automated PyPI / GHCR release workflows can be added at release tagging alongside `.github/workflows/ci.yml`.

### 5. Zero-Friction Install & Onboarding (`>=3.12,<3.15`, `yaw init`, `yaw doctor`) — **Implemented (`dev`)**
- `pyproject.toml` pins **`requires-python = ">=3.12,<3.15"`** with loosened core dependency bounds matching the verified envelope below (`PEP 758` parenthesized `except (...)` handlers and `>=3.12`-compatible path matching).
- `yaw/cli/` (`app.py`, `commands.py`) implements `yaw init` (auto-detecting reachable Ollama `11434`, `llama.cpp` `8888`, or `OPENAI_API_KEY` endpoints, creating `.yaw/raw` + `.yaw/wiki`, and writing `yaw.toml` atomically) and `yaw doctor` (verifying `/models`, `/embeddings` dimensions, SQLite WAL/FTS5 health, daemon `/healthz`/`/readyz`, and MCP `initialize` handshake).

| Dependency | `pyproject.toml` Pin (`dev`) | Safe Floor | Upper Ceiling | Verified Basis |
| --- | --- | --- | --- | --- |
| **Python** | `>=3.12,<3.15` | `>=3.12` | `<3.15` | `>=3.13`: 12 PEP 758 `except` handlers; `<3.12` breaks PEP 695 generics, `typing.override`, & NumPy/SciPy; `<3.15` required by `dspy`'s `gepa` marker (`python_version < "3.15"`) |
| `cocoindex` | `>=1.2.0,<2.0` | `>=1.2.0` | `<2.0` | Requires v1 APIs (`TargetHandler`, `mount_table_target`, `statediff`, `CodeSource`, `fingerprint_str`); supports Python `>=3.11` |
| `dspy[openai]` | `>=3.5.0,<4.0` | `>=3.5.0` | `<4.0` | Requires bundled `dspy.lm15` + `register_provider`, `ReAct` `termination_reason`/`tool_choice`, and `dspy.GEPA`; supports Python `>=3.10,<3.16` |
| `fastmcp` | `>=4.0.0,<5.0` | `>=4.0.0` | `<5.0` | Requires `FastMCP(..., strict_input_validation=True)`, `ToolResult`, and `http_app`; supports Python `>=3.11` |
| `numpy` | `>=2.0.0,<3.0` | `>=2.0.0` | `<3.0` | Uses `np.bitwise_count` (added in `2.0`); `scipy 1.18.1` caps `numpy<2.8` |
| `scipy` | `>=1.15.0,<2.0` | `>=1.15.0` | `<2.0` | Requires `sp.csr_array` 1D/2D indexing, `get_blas_funcs`, `special.betainc`/`betaln`, NumPy `2.x`, and Python `3.13` wheels (`1.14.0` bare minimum) |
| `filelock` | `>=3.13.0,<5.0` | `>=3.13.0` | `<5.0` | Uses only basic `FileLock`/`Timeout`; `4.3.0` already verified (Python `>=3.11`) |
| `pyyaml` | `>=6.0.1,<7.0` | `>=6.0.1` | `<7.0` | Uses only `safe_load`/`YAMLError`; `6.0.1` matches `dspy`'s floor (Python `>=3.10`) |

### 6. Multi-Harness Hook & Plugin Distribution — **Implemented (`dev`)**
- `yaw/runtime/session_hook.py` (invoked lazily via `yaw.runtime.run_session_hook` in `yaw hooks run`) and `.agents/plugins/yaw/hooks/yaw_session_hook.py` implement the stdlib fail-open JSON-RPC `2.0` Streamable HTTP MCP client (`SessionStart`, `PreInvocation`, `Stop`).
- `yaw hooks install --target <claude-code|cursor|codex|opencode|generic>` (`yaw/cli/commands.py`) writes thin manifest adapters for Claude Code, Cursor, Codex CLI, OpenCode, and generic MCP harnesses.

### 7. Self-Healing Cron Loop (`yaw lint --heal`) & Raw Ingestion Ergonomics — **Implemented (`dev`)**
- `yaw lint --heal [--max-cards N]` (`yaw/cli/app.py` -> `POST /_internal/heal` -> `aheal_stale_wiki` in `yaw/runtime/wiki_heal.py`) turns `STALE_SOURCE` and `CARD_MARKED_STALE` reports into bounded Scout re-queuing while keeping plain `yaw lint` 100% read-only.
- Plain-Markdown SKOS-bridging wiki cards (`skos:altLabel`, `skos:related`) support typed primary-corpus provenance relations (`implements`, `supersedes`, `contradicts` via `VALID_RELATION_TYPES` in `yaw/wiki/cards.py`, `yaw/wiki/lint.py`, and `write(relations=...)` in `yaw/mcp_server/`), where every edge requires a physical `source_hash` receipt.
- `yaw ingest <file|url>` (`yaw/cli/ingest.py`) converts Markdown/text/HTML/PDF (with optional `pypdf`) files and `http(s)` URLs into `.yaw/raw/<slug>.md` with a source and `SHA-256` provenance header without adding core runtime dependencies.

### 8. Dogfooding, Temporal Evolution & Cold-Session Agent A/B Proof — **Harness Implemented (`dev`); Live Agent A/B Open**
- **Implemented on `dev`:**
  - `yaw.toml` dogfoods `yaw` itself (`wiki_root = ".yaw/wiki"`, `raw_root = ".yaw/raw"`, dir+subtree exclusions in `DEFAULT_EXCLUDED_PATTERNS`).
  - `tests/test_temporal_evolution.py` (`107 LOC <= 110 LOC`, `0` prod LOC bloat in `yaw/` or `yaw/datasets/`) runs the deterministic 3-phase live-CocoIndex protocol: `t0` baseline -> `t1` Gate 1 wiki bridge `Recall@5` lift -> `t2` direct corpus disk edit + `write_raw_and_sync` overwrite with `reconcile_waiters` sync barrier, asserting `0%` stale ghost prose, `stale=True` + `text=""` on drifted `wiki:` hits, `STALE_SOURCE` in `lint_wiki`, and `aheal_stale_wiki` recovery.
- **Remaining Open Live Gate (Before `1.0.0` GA):** Measure cold-session recall on identical frontier coding agents with YAW hooks ON vs. OFF under strict zero-theater grading (**zero ungrounded claims**, **current truth wins over superseded edits**, and **measurable turn, input-token, and wall-time reduction** vs. unindexed exploration).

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
- **Benchmark-Gated `apply_tangent_steer_ops` `c_qd` Normalization Experiment (`yaw/retrieval/diffusion.py`):** `pack_doc_1bit_codes` (`yaw/retrieval/rabitq.py`) computes unit hypercube centroids whereas `d_own.T @ all_q_cos` in `apply_tangent_steer_ops` computes sub-unit arithmetic means (`mean_vec_d`) across multi-chunk documents; normalizing `c_qd` by `1 / ||mean_vec_d||` must be benchmark-gated on the multi-corpus parity suite before modifying calibrated ranking math.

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
