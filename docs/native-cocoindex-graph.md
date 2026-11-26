# Native CocoIndex graph & `M_EPIC4_KEFF` retrieval engine (`yaw/retrieval/`)

Status: active (`M_EPIC4_KEFF` promoted in modular `L1` `yaw/retrieval/**/*.py`, `C901 <= 15`; `L4f` `<f2>` frontier sharpening + `L4c` `1/(h+1)` diffusion + Shannon `Keff` Bonferroni sentence `MaxSim` + `U4`/`U5` sparse slip, `(es-ee)` AST-island hydration, and dual-root `wiki:` routing).

| Relation | Links |
| --- | --- |
| Governed by | [FOUNDATIONAL.md](../FOUNDATIONAL.md), [AGENTS.md](../AGENTS.md), [epic-1-hipporag-daemon.md](epic-1-hipporag-daemon.md) |
| Rules | [retrieval.md](../.agents/rules/retrieval.md): `yaw/retrieval/**/*.py`; [tests.md](../.agents/rules/tests.md): `tests/**/*.py`; [docs.md](../.agents/rules/docs.md): `docs/**/*.md` |
| Owns code | `yaw/retrieval/**/*.py` |
| Peers | [epic-1-hipporag-daemon.md](epic-1-hipporag-daemon.md): owns `yaw/core/` (`ChunkPointer`, `HydratedPassage`, `resolve_corpus_path`, `YawRuntimeError`, `format_query_for_embedding`); [native-cocoindex-indexing.md](native-cocoindex-indexing.md): owns `yaw/pipeline/**/*.py` & `yaw/datasets.py` (writes `chunks`, `chunk_fts`, `chunk_vocab` and invokes `compute_db_fingerprints`, `compute_index_artifacts`, `normalize_fts_unicode61` to materialize `rabitq_index` and `citation_graph`); [dspy-improvements.md](dspy-improvements.md): owns `yaw/qa.py` & `yaw/optimize.py` consuming `RetrievalIndex`, `search_index`, `lexical_search`, `expand_citation_neighbors`, `hydrate_ranked_passages`, `hydrate_passage`, `build_recall_payload`, and `format_recall_text`; [epic-2-fastmcp-http.md](epic-2-fastmcp-http.md): owns `yaw/runtime.py`, `yaw/mcp_server.py` & `yaw/cli.py` (`get_retrieval_index`, `reload_retrieval_index` reactive swaps, `arecall_payload`/`arecall`/`recall`, `aask`/`qa`, re-exported `build_recall_payload`/`format_recall_text`/`dump_recall_json`); [enterprise-rag-bench-training-plan.md](enterprise-rag-bench-training-plan.md): owns `scripts/{benchmark,download_datasets,verify_paper_parity_gate,evaluation}.py` evaluating `build_retrieval_index` and `search_index` parity; [epic-3-performance.md](epic-3-performance.md): owns `scripts/watchdog.py` (`open_readonly_db`) & deferred `EVAL-6` (`SearchResult.completeness`, Graph Scout); [coverage-plan.md](coverage-plan.md): owns `tests/**/*.py` (`tests/test_retrieval.py`); [epic-4-retrieval-refinements.md](epic-4-retrieval-refinements.md): planned post-`U6` retrieval refinements targeting `yaw/retrieval/**/*.py` |
| References | [arxiv-2502.14802v1-hipporag2.md](arxiv-2502.14802v1-hipporag2.md): anchors HippoRAG 2 retrieval parity; [model-evaluation.md](model-evaluation.md): anchors local serving constraints |
| Supersedes / superseded by | Supersedes legacy OpenIE/W3C/SHACL/PPR/HMM graph storage ([archive/w3c-improvements.md](archive/w3c-improvements.md), [archive/epistemic-confidence-spec.md](archive/epistemic-confidence-spec.md)), `sqlite-vec` `vec0` virtual tables, `CandidateStageCache`, and `3cd3952` `VectorSearch` with `M_FINAL_1B` ([mdl-dag-sprint.md](reviews/mdl-dag-sprint.md), `5c4b115`) |
| Records | [mdl-dag-sprint.md](reviews/mdl-dag-sprint.md), [mdl-dag-experiment-report.md](reviews/mdl-dag-experiment-report.md), [epic-3-librarian-wiki-sprint.md](reviews/epic-3-librarian-wiki-sprint.md), [bare-bones-replacement-sprint.md](reviews/bare-bones-replacement-sprint.md), [incremental-publication-work.md](reviews/incremental-publication-work.md), [shacl-healer-publication.md](reviews/shacl-healer-publication.md), [evaluation-graph-storage.md](evaluation-graph-storage.md), [evaluation.md](evaluation.md) |

## 1. Scope & Pure Dependency Boundary

In scope: Read-only hybrid retrieval, 1-bit Extended SoA RaBitQ quantization, single-pass corpus hydration & fenced-immune H1 document title resolution (`_resolve_chunk_doc_h1`), compressed `CitationGraph` & `DiffusionOperators`, tangent-steered cyclic citation + 1-bit PMI diffusion, conditional Noisy-OR evidence aggregation, Rank-1 Cholesky 1-bit DPP reranking, decoupled `pool_k` with non-hydrating MaxP `dedup_ranked_positions(..., include_island=...)` (`(es-ee)` island coalescing & expansion), `SearchResult` (`coverage`, `next_candidates`, sparse cross-doc `links`), canonical sparse slip rendering/serialization (`yaw/retrieval/slip.py`: `build_recall_payload`, `format_recall_text`, `dump_recall_json`, `sanitize_slip_label`), `4,096`-entry bounded `vocab_doc_cache` & `resolved_path_cache`, multilingual lexical search (`unicode61`, umlaut folding, Koehn–Knight compound splitting, CJK bigrams/PMI), `?mode=ro` WAL `fingerprint_str` disk hydration, and strict `INDEX_NOT_READY` vs `CONSISTENCY_ERROR` failure contracts in `yaw/retrieval/`.

Non-goals: Persistent writes to `yaw.db` or `.yaw/coco_lmdb` (owned by `yaw/pipeline/` in [native-cocoindex-indexing.md](native-cocoindex-indexing.md)); runtime locking/polling orchestration (`yaw/runtime.py` in [epic-2-fastmcp-http.md](epic-2-fastmcp-http.md)); Librarian card synthesis & lint CLI (`yaw/wiki/` in [epic-3-performance.md](epic-3-performance.md)); `Sprint 3.4+` performance proposals ([epic-3-librarian-wiki-sprint.md](reviews/epic-3-librarian-wiki-sprint.md)).

- **Pure Kernel Containment (`Rule 12`):** `yaw/retrieval/` imports **only** Python `stdlib`, `numpy`, `scipy`, `sqlite3`, `yaw.core.*`, and **strictly** exact `cocoindex.connectorkits.fingerprint` (`fingerprint_str` — zero Tokio runtime, LMDB, or engine state); top-level `cocoindex` and every other `cocoindex.*` submodule (`Environment`, `App`, `connectors`, `ops`, `_internal`), `dspy`, HTTP clients, or retired stack dependencies (`sqlite-vec`, `spacy`, `optuna`, OpenIE/SHACL) remain strictly forbidden.

<a id="11-pipeline-order-extract-local-evidence-before-global-adjudication"></a>
<a id="evidence-backed-provenance-restoration"></a>
<a id="constraint-propagation-during-adjudication"></a>
<a id="2-problem-with-evidence"></a>
<a id="3-goals"></a>

## 2. Read-Only SQLite Artifacts & Index Materialization

- **`?mode=ro` WAL Snapshots (`open_readonly_db`, `_snapshot_tx`):** Opens SQLite in URI read-only mode (`?mode=ro`, `check_same_thread=False`, `isolation_level=None`) with `PRAGMA busy_timeout=30000`, `cache_size=-65536`, `temp_store=MEMORY`, `query_only=ON`, and zero extensions. `_snapshot_tx` acquires a per-connection `RLock` and wraps reads in a single `BEGIN` ... `ROLLBACK` snapshot transaction, validating `chunk_fts` and `chunk_vocab` presence (`CONSISTENCY_ERROR` when `require_fts=True` and absent).
- **Deterministic Streaming SHA-256 Fingerprints (`compute_db_fingerprints`):** Streams `chunks ORDER BY chunk_id ASC` via `cursor.fetchmany(batch_size=16_384)`, verifying even/uniform IEEE `<f2>` `float16` LE byte lengths (`CONSISTENCY_ERROR` on null or mismatched rows) and returning compact `ChunkColumns` + incremental streaming SHA-256 `vec_sha256` and `source_sha256` without retaining raw blobs or `title`/`source_hash` strings in RAM.
- **Bounded-RAM 2-Pass Graph & Streaming RaBitQ (`compute_index_artifacts`, `compute_rabitq_streaming`, `hydrate_doc_chunks_iter`, `build_citation_graph`):**
  - Materializes `IndexArtifacts` directly from `conn` (`compute_rabitq_streaming` 2-pass `B = 16_384` `float64` sum/`mean_vec` + pre-allocated SoA `codes`/`ip_norm` + exact Gram `eigvalsh` `d_eff`, followed by 2-pass `hydrate_doc_chunks_iter` streaming one document file at a time with `< 1 MiB` active text and 64-way `256 KiB`-buffered binary PMI spill inside `tempfile.TemporaryDirectory`, `int64` PMI support/lift evaluation, stable `np.argsort` `cpmi_*`, and Pass-2 COO `np.lexsort` CSR assembly), validating CRLF/CR normalization, UTF-8 decoding, line bounds, and `fingerprint_str` (`strict=True` -> `CONSISTENCY_ERROR`), resolving canonical Markdown H1 `doc_titles` across coordinate-ordered chunks (`_resolve_chunk_doc_h1`: `# <title>` or Setext `===` outside fenced blocks), and enforcing a `<= 512 MiB` pre-flight `validate_sqlite_blob_size` guard on every persisted BLOB (`CONSISTENCY_ERROR` above `512 MiB`). `build_title_index` keys strictly on canonical `doc_titles` (never subsection/declaration `title`), and `corpus_root: Path | str` is mandatory across `reconcile_index_tables`, `compute_index_artifacts`, and `build_citation_graph`.
  - Persists two single-row (`id = 1`) plain SQLite tables:
    1. `rabitq_index`: `n_chunks`, `dim`, `embedding_model`, `task_mode`, `vec_sha256`, `source_sha256`, `n_words`, `codes_blob`, `ip_norm_blob`, `mean_blob`, `d_eff_shannon`.
    2. `citation_graph`: `n_chunks`, `vec_sha256`, `source_sha256`, `doc_titles_blob` (zlib-compressed JSON map), `graph_blob` (`YCG1` binary header + little-endian `<i4` CSR arrays + UTF-8 `[pmi_terms, prop_nouns, doc_titles]` metadata under zlib compression).

## 3. 1-Bit Extended SoA RaBitQ & Tangent-Steered Cyclic Citation Diffusion

1. **1-Bit Extended SoA RaBitQ (`Rotator`, `pack_rabitq_soa`, `rabitq_dot_lut`, `compute_rabitq_streaming`):**
   - Decodes `<f2>` embeddings to `float32` in `16,384`-row batches, subtracts corpus `mean_vec` (`n >= 2`), L2-normalizes (`transform_vectors`), and computes exact full-corpus Shannon spectral entropy effective dimension $d_{\text{eff}} = \max(2.0, \exp(-\sum p_i \ln p_i))$ via Gram `np.linalg.eigvalsh(gram / n)` (`compute_shannon_d_eff_from_gram`, zero `_SPECTRUM_SAMPLE_CAP` striding).
   - Applies a deterministic 3-round orthogonal rotator (`_RABITQ_SEED + dim`): random `{-1, +1}` sign flips, coordinate permutations, `64`-dim Hadamard block transforms (`make_hadamard(64)`), plus a QR orthogonal tail block when `dim % 64 != 0`.
   - Packs signs into Structure-of-Arrays `uint8[n_words * 8, N]` (`bitorder="little"`, `n_words = (dim + 63) // 64`) and stores `ip_norm = max(<rotated, signed_vertex>, 0.5 / sqrt(dim))`. `build_retrieval_index` maps `codes_blob` as a zero-copy read-only `uint8` view and precomputes `sem_beta_lut` (`16,384`-bin `eval_pos_beta_nats_lut`). Query dot products accumulate via L1-blocked (`block = 8192`) zero-2D-allocation 256-entry byte LUTs (`rabitq_dot_lut`) divided by `ip_norm`, supporting QR orthogonal subspace deflation when `exclude_chunk_ids` are supplied (`prepare_query_vector`).
2. **Title-Reference & 1-Bit PMI Citation Graph (`_build_citation_graph`, `_build_diffusion_operators`):**
   - Extracts document title keys (`_extract_title_keys`, supporting parenthetical base acronyms when `prop_nouns` or multi-word) and matches title mentions in chunk prose (`df <= ceil(sqrt(n))`) to build forward (`fi`, `fx`) and reverse (`ri`, `rx`) chunk-to-document CSR adjacency alongside document ownership (`dc_indptr`, `dc_indices`).
   - Collects adjacent word and CJK bigram pairs satisfying Positive-PMI (`len(cl) * n >= 2 * w_df[a] * w_df[b]`, `2 <= len(cl) <= db`, cross-document `>= 2` paths) into symmetric chunk-term CSR matrices (`pmi_indptr`, `pmi_indices`, `cpmi_indptr`, `cpmi_indices`).
   - Packs per-document 1-bit centroids (`_pack_doc_1bit_codes`) and evaluates edge Hamming cosines $c_{ud} = \cos(\pi H(u, d) / \text{dim})$ via XOR + `np.bitwise_count`.
3. **Tangent-Steered Diffusion, `L4f` Frontier Sharpening, `L4c` Depth Tempering, Conditional Noisy-OR & `Keff` Sentence `MaxSim` (`_apply_tangent_steer_ops`, `_sharpen_hop0_frontier`, `diffuse_citation`, `prepare_search_rescore`, `finalize_search_rescore`, `search_index`):**
   - Transforms dense query cosines via exact Student-t / regularized incomplete Beta null nats (`parametric_null_nats_vec` over $d_{\text{eff}}$) and combines them with RSJ IDF lexical/title nats at temperature $t_{\text{path}} = \sqrt{\max(1, d_{\text{eff}}) / \max(1, \ln(n_{\text{eff}} + 1))}$ into stabilized initial prior $a_0$.
   - **`L4f` Eligible-Strict Hop-0 `<f2>` Frontier Sharpening (`_sharpen_hop0_frontier`):** Over top `m_f = min(20, max(5, ceil(2 * ln(n_eff + 1))), n_elig)` eligible chunks, batches `<f2>` point lookups (`fetch_point_vectors`), evaluates exact `<f2>` semantic null nats + closed-pool centered `Beta(ctil; d_pool)` corroboration, and renormalizes $a_0$ strictly within that eligible frontier mass (`0` masked leaks, pre-`L4f` `log_bf` preserved for reject calibration).
   - Computes tangent-steered partial correlations $\rho_{\text{fwd}} = (c_{qd} - c_{qu} c_{ud}) / \sqrt{(1 - c_{qu}^2)(1 - c_{ud}^2)}$ and symmetric $\rho_{\text{rev}}$, maps through a precomputed `16,384`-bin $z = \sqrt{-\ln(1 - \rho^2)}$ Beta-tail LUT (`build_beta_nats_lut`, `eval_signed_beta_nats_lut`), and normalizes per-source rows via `grouped_softmax`.
   - **`L4c` Depth-Tempered Cyclic Diffusion & Conditional Noisy-OR:** Each diffusion step blends active forward citation (`d_own @ m_fwd_t`), reverse citation (`r_rev @ d_id_t`), and self-loop-cancelled 1-bit PMI (`max(0, p2c @ c2p_t - self_pmi) * pmi_scale`) channels equally via `inv_m`, applying depth-tempered likelihood `l_vec ** (1 / (h + 1))` per hop `h >= 1` under geometric restart ($\rho_{\text{stop}} = 0.5$) until $w < 1 / \max(2, n_{\text{eff}})$ or $\|a_{\text{next}} - a_{\text{cur}}\|_\infty \le 10^{-9}$. When `len(q_trefs) >= 2`, applies **conditional Noisy-OR** across per-title-reference diffused posteriors $p_g$ with gate $w_g = \sigma(\max \text{sem\_n} - \ln(n_{\text{eff}} + 1))$: `post = 1 - prod(1 - wg * pg)`.
   - **Shannon-Perplexity `Keff` Sentence `MaxSim` (`SentenceRescorePlan`, `prepare_search_rescore`, `finalize_search_rescore`, `split_chunk_sentences`):** Computes perplexity budget $k_{\text{eff}} = \lceil \exp H(\text{post}_{\text{cand}}) \rceil$ (`<= 1` or `embed_fn=None` skips with `0` sentence embeds and `0` disk opens when `embed_fn=None`). Otherwise hydrates title-trimmed sentences (`split_chunk_sentences`, capped at `32`) for top `sub = cand[:k_eff]`, embeds via `embed_fn` (`acall` in async runtime), scores Bonferroni-adjusted lift `max(0, I_sent - ln(L_c) - I_chunk)`, and performs a mass-conserving Hop-0 replacement (`diff_part + 0.5 * a0_sent`) before distinct re-sorting and 1-bit DPP.
4. **Rank-1 Cholesky 1-Bit DPP, `pool_k` MaxP `dedup_ranked_positions`, `coverage`, `next_candidates`, & Sparse `links` (`rerank_dpp_1bit`, `search_index`, `dedup_ranked_positions`, `hydrate_ranked_passages`):**
   - Orders distinct-document top candidates (`_order_candidates_distinct_first`), reranks `m_pool = min(n_distinct_found, ceil(2 * log(n_eff + 1)))` via Rank-1 Cholesky greedy L-ensemble 1-bit DPP over unpacked signed binary vectors (`w = n_eff * post`, tie-broken by `-chunk_id`) with `dpp_k = pool_k if pool_k is not None else top_k`, and enforces strictly decreasing rank scores. Retrieval callers (`yaw/runtime.py`, `yaw/qa.py`, `scripts/benchmark.py`) pass `top_k=user_top_k, pool_k=max(user_top_k * 4, 50)`, preserving exact `M_FINAL_1B` scores (`0` diffs) while keeping `top_k` decoupled.
   - `dedup_ranked_positions(idx, ranked_chunks, *, limit=None, include_island: bool = False) -> tuple[tuple[int, int, float], ...]` resolves `(es, ee)` via SSOT `resolve_hydrated_line_span` when `include_island=True` and coalesces MaxP hits by `(rel_posix_path, es, ee)` (or 5-tuple `(rel_posix_path, start_line, end_line, char_start, char_end)` when `include_island=False`) in RAM (`0` disk opens). Inside `search_index`, `deduped = dedup_ranked_positions(idx, ranked_out, limit=top_k + 3, include_island=True)` partitions `top_entries = deduped[:top_k]` (`top_k_pos`) and `next_entries = deduped[top_k : top_k + 3]` (`next_pos`) so `coverage`, `next_candidates`, and `links` agree with MaxP island expansion:
     - `SearchResult.coverage: float = min(1.0, max(0.0, float(post[top_k_pos].sum() / max(float(post[eligible].sum()), 1e-12))))` (`0.0` if `top_k_pos` is empty).
     - `SearchResult.next_candidates: tuple[tuple[int, float], ...] = tuple((cid, sc) for _, cid, sc in next_entries)` (`<= 3` deduplicated tail candidates; `0` disk opens).
     - `SearchResult.links: tuple[tuple[Literal["cite", "pmi"], int, int, str], ...]` computes cross-doc evidence links strictly among `cand_pos = [*top_k_pos, *next_pos]` in RAM (`0` disk opens, `< 0.05 ms`): `_collect_cite_links` builds rank-ordered `doc_best_pos` (`setdefault(int(idx.path_idx[p]), p)`) to emit deduplicated cross-doc citation edges `("cite", src_cid, dst_cid, "")` from `cg.fi`/`cg.fx`, and `_find_rarest_pmi_link` selects at most `1` global rarest cross-doc shared PMI edge `("pmi", src_cid, dst_cid, clean_term)` from `cg.cpmi_*`/`cg.pmi_*` minimizing `(int(cg.pmi_indptr[eid + 1] - cg.pmi_indptr[eid]), clean_term, rank_u, rank_v)` (`sanitize_slip_label`).
   - `hydrate_ranked_passages(..., include_island: bool = True)` forwards `include_island` to `dedup_ranked_positions` and `hydrate_one` so only the returned `top_k` island-coalesced passages hydrate from disk (`0` tail opens; `max_chars=None` uncropped by default), while exact reads (`hydrate_passage`) default to `include_island=False` (`[start_line, end_line]`). `hydrate_one` verifies `ptr.source_hash` strictly on `raw_slice = "\n".join(lines[sl - 1 : el])` via `fingerprint_str(raw_slice).hex()`, guards `(1, 1)` sentinel non-expansion via `resolve_hydrated_line_span`, avoids duplicate `ptr.title\n` prepending when rendered lines already begin with `#` or `ptr.title\n`, populates `HydratedPassage(..., hydrated_start_line=es, hydrated_end_line=ee)`, emits `(path:es-ee)` in `format_evidence_route`, and returns `stale_on_disk=True` with `text=""` on missing, truncated, or `fingerprint_str`-mismatched files.

<a id="4-semantics-and-invariants"></a>
<a id="52-batch-independent-identity-and-candidate-discovery"></a>
<a id="53-resource-vocabulary-and-statement-boundary"></a>

## 4. Multilingual Lexical Search, Bounded Caches, Slip & Fail-Fast Contracts

- **Multilingual `unicode61` Search (`lexical_search`, `extract_multilingual_anchors`, `normalize_fts_unicode61`):**
  - Casefolds and expands CJK runs into overlapping bigrams at index and query time (`normalize_fts_unicode61`).
  - Queries `chunk_fts` and `chunk_vocab` with umlaut primary/reverse folding (`ä/ö/ü/ß` <-> `ae/oe/ue/ss`), `chunk_vocab`-backed left-prefix stemming (`len >= 6`, `df < 2`), Koehn–Knight compound splitting (`len >= 8` checking left/right `chunk_vocab` coverage), adjacent Positive-PMI word collocations, and CJK 1–4 char spans, scored via RSJ IDF.
- **Bounded `RetrievalIndex` Caches (`CACHE_MAX_ENTRIES = 4_096`):** `vocab_doc_cache` (`fetch_vocab_docs`) and `resolved_path_cache` (`_resolve_cached_path`) enforce FIFO eviction capped at `4,096` entries under `CACHE_LOCK`.
- **Canonical Sparse Slip (`yaw/retrieval/slip.py`):**
  - `sanitize_slip_label(raw)`: strips `"`, collapses C0/C1 control characters and whitespace (`[\x00-\x1f\x7f-\x9f\s]+ -> " "`), and truncates labels/PMI terms to `64` chars.
  - `build_recall_payload(...)`: returns sparse `{"results": [...]}` omitting empty/false/non-finite optional keys (`log_bf`, `coverage` omitted when `results == []`, `next: [{"chunk_id", "score", "label"}]` resolved via `fetch_chunk_titles` (`strict=False` SQLite batch lookup -> `next_titles`) with snapshot `idx.doc_titles.get(rel_posix_path, "") or rel_posix_path` fallback, `links: [{"kind": "cite", "src", "dst"} | {"kind": "pmi", "src", "dst", "term"}]`, `card_queued: True`), with item `"stale": True` (omitted if `False`), `source: {"rel_posix_path", "start_line": hp.resolved_start_line, "end_line": hp.resolved_end_line}` (adding `"title"` iff non-empty), and `"sha256:"` `content_hash`. `hydrate_ranked_passages` queries `fetch_chunk_pointers(..., strict=False)` so a prior live `RetrievalIndex` snapshot outliving replaced `chunks` rows degrades cleanly to `stale_on_disk=True` (`text=""`) while direct `fetch_chunk_pointers(..., strict=True)` still raises `CONSISTENCY_ERROR`.
  - `format_recall_text(payload)` & `dump_recall_json(payload)`: `format_recall_text` renders `NO_MATCHES_TEXT` when empty, or optional `certainty: log_bf=... coverage=...`, `[chunk_id=<int>] (path:es-ee) score=...:` blocks (`[STALE ON DISK] <rel_posix_path>` on drift), optional `next: <id> "<label>" (<score>)`, and `links: <src>-><dst>, <src>~pmi("<term>")~<dst>` with bare integer IDs; `dump_recall_json` serializes strictly per RFC 8259 via `json.dumps(..., allow_nan=False)`.
- **Explicit `INDEX_NOT_READY` vs `CONSISTENCY_ERROR` Semantics (`build_retrieval_index`, `search_index`, `expand_citation_neighbors`):**
  - `INDEX_NOT_READY`: missing DB file (`open_readonly_db`), missing `rabitq_index` or `citation_graph` table/row `id = 1`, `vec_sha256` / `source_sha256` / `n_chunks` / `dim` drift against `chunks`, or `embedding_model` / `task_mode` mismatch (allowing live `YawRuntime.get_retrieval_index` to keep serving its prior `RetrievalIndex` snapshot while indexing catches up, or failing immediately in one-shot `recall`/`qa`).
  - `CONSISTENCY_ERROR`: missing `chunk_fts` or `chunk_vocab`, `conn=None`, corrupt blob byte lengths, `n_words != (dim + 63) // 64`, non-finite or non-positive `ip_norm` / `d_eff_shannon`, invalid `YCG1` zlib/CSR/JSON payloads, or missing/unreadable UTF-8 files during `strict=True` index/neighbor hydration. Never silently degrades or falls back.

<a id="5-design-current-state"></a>

## 5. Design (current state)

```python
CACHE_MAX_ENTRIES = 4_096

@dataclass(frozen=True, slots=True)
class ChunkColumns:
    """Compact columnar chunk metadata arrays retained without raw blobs or per-chunk strings."""

    chunk_ids: NDArray[np.int64]
    path_idx: NDArray[np.uint32]
    distinct_paths: tuple[str, ...]
    start_line: NDArray[np.int32]
    end_line: NDArray[np.int32]
    char_start: NDArray[np.int32]
    char_end: NDArray[np.int32]
    ast_island_start: NDArray[np.int32]
    ast_island_end: NDArray[np.int32]

@dataclass(slots=True)
class RetrievalIndex:
    """Read-only M_EPIC4_KEFF retrieval index with columnar pointers, 1-bit SoA RaBitQ codes, and caches."""

    chunk_ids: NDArray[np.int64]
    path_idx: NDArray[np.uint32]
    distinct_paths: tuple[str, ...]
    start_line: NDArray[np.int32]
    end_line: NDArray[np.int32]
    char_start: NDArray[np.int32]
    char_end: NDArray[np.int32]
    ast_island_start: NDArray[np.int32]
    ast_island_end: NDArray[np.int32]
    dim: int
    mean_vec: NDArray[np.float32]
    d_eff: float
    codes: NDArray[np.uint8]
    ip_norm: NDArray[np.float32]
    rotator: Rotator | None
    doc_titles: dict[str, str]
    title_by_first_word: dict[str, tuple[int, dict[tuple[str, ...], tuple[int, ...]]]]
    citation_graph: CitationGraph | None
    diffusion_ops: DiffusionOperators | None
    sem_beta_lut: NDArray[np.float64] | None = None
    sem_beta_lut_diff: NDArray[np.float64] | None = None
    sem_beta_scale: float = 0.0
    vocab_doc_cache: dict[str, int] = field(default_factory=dict)
    resolved_path_cache: dict[tuple[Path, str], Path] = field(default_factory=dict)

@dataclass(frozen=True, slots=True)
class SearchResult:
    """Ranked chunk hits, certainty metrics, next candidates, and evidence links."""

    ranked: tuple[tuple[int, float], ...]
    log_bf: float
    max_chunk_score: float
    top1_cosine: float
    d_eff: float
    n_candidates: int
    coverage: float = 0.0
    next_candidates: tuple[tuple[int, float], ...] = ()
    links: tuple[tuple[Literal["cite", "pmi"], int, int, str], ...] = ()
@dataclass(frozen=True, slots=True)
class SentenceRescorePlan:
    """Prepared post-diffusion state and title-propagated sentences for Keff MaxSim rescoring."""

    q_hat: NDArray[np.float32]
    a0: NDArray[np.float32]
    post: NDArray[np.float32]
    all_q_cos: NDArray[np.float32]
    eligible: NDArray[np.bool_]
    order: tuple[int, ...]
    cand: tuple[int, ...]
    sub: tuple[int, ...]
    i_chunk: NDArray[np.float64]
    sent_offsets: tuple[int, ...]
    formatted_sentences: tuple[str, ...]
    m_pool: int
    top_k: int
    dpp_k: int
    n_eff: int
    t_path: float
    log_bf: float
```

Primary public exports in `yaw/retrieval/__init__.py` (`_PUBLIC_API`): `ChunkColumns`, `empty_retrieval_index()`, `open_readonly_db(db_path)`, `normalize_fts_unicode61(text)`, `compute_db_fingerprints(conn)`, `compute_rabitq_streaming(conn)`, `compute_index_artifacts(conn, corpus_root)`, `build_retrieval_index(conn, *, expected_embedding_model=None, expected_task_mode=None)`, `fetch_chunk_pointers(conn, idx, positions)`, `fetch_chunk_titles(conn, idx, chunk_ids)`, `lexical_search(...)`, `search_index(..., top_k=10, pool_k=None, embed_fn=None, corpus_root=None, wiki_root=None, embedding_task_mode="distinct-titled") -> SearchResult`, `prepare_search_rescore(...) -> SearchResult | SentenceRescorePlan`, `finalize_search_rescore(idx, plan, sentence_embeddings) -> SearchResult`, `split_chunk_sentences(raw_text)`, `expand_citation_neighbors(...)`, `dedup_ranked_positions(...)`, `hydrate_passage(...) -> HydratedPassage`, `hydrate_ranked_passages(..., conn=..., top_k=5) -> tuple[HydratedPassage, ...]`, `format_evidence_route(passages)`, `NO_MATCHES_TEXT`, `sanitize_slip_label(raw)`, `build_recall_payload(...)`, `format_recall_text(payload)`, `dump_recall_json(payload)`.

## 6. Capability Gates (`M_FINAL_1B` & `M_EPIC4_KEFF` Confirmatory Proof)

- **`M_EPIC4_KEFF` Sealed `[325, 625)` Holdout Proof (`1,500` queries across 5 HippoRAG datasets, [epic-4-retrieval-trials.md §Step 7](reviews/epic-4-retrieval-trials.md)):**
  - `0` tunable retrieval hyperparameters (`P0`), `0` schema changes, `0` leaks on `musique[325:625)` bridge-masked reject (`AUROC = 0.7979`, `20`-draw `B5-S` random controls `0.2060–0.2489`).
  - `PoolR@5 = 0.8044` vs `M0_BASE` `0.7876` (**`+1.68 pp`**, 10k paired bootstrap CI `[+0.92, +2.44 pp]`, `p_holm = 0.0004`), `MHAH@5 = 0.7256`, `MRR = 0.9057`, positive on `5/5` datasets (`nq 0.7077`, `popqa 0.7067` `+4.83 pp` `p_holm = 0.0005`, `musique 0.7017`, `2wiki 0.9608`, `hotpot 0.9450`), `p50/p95 = 49.8/88.4 ms` (`121.6 MiB` `peakTM`).
- **`P0`–`P4` Cleared on Untouched `Tier E` (Pre-`U4.5` `5c4b115` Confirmatory Baseline; `N = 400`, `n = 200` Live `gemma-4-e4b` QA at `temperature = 1.0`, [evaluation.md §EVAL-3f](evaluation.md#2026-11-22-eval-3beval-3f-addendum--frozen-m_final_1b-confirmatory-evaluation--approved-eval-5-cutover)):**
  - `0` tunable retrieval hyperparameters (`P0`); beats `B5S_RAND_SEEDS` / `B5A_RAND_WALK` (`p_holm = 0.0008`, `P1`); `MH AH@5 +0.3033` and `macro R@5 +0.1798` (`p_holm = 0.0004`, `P2`); paired `dspy.ReAct` QA `EM = 0.4500 vs 0.4100` and `F1 = 0.6219 vs 0.5569` (`p_perm = 0.0022`, `P3`); `3.78x` RAM reduction (`24.73 vs 93.55 MiB`), `p50 / p95 = 22.1 / 38.8 ms`, `Reject AUROC = 0.7068 > top1 0.6345`, `0` concurrency or masked errors (`P4`).
- **Refreshed `U4.5` 7-Dataset Parity Re-Baseline (`outputs/benchmarks/paper_parity_gate.json`, uncompiled `gemma-4-e4b` `ReAct`, `25` q/dataset, [evaluation.md §U4.5](evaluation.md#2026-11-25-sprint-33-u45-verification--live-m_final_1b-7-dataset-parity-re-baseline)):** `7/7` completed (`28,682` docs / `45,138` chunks, `0` errors), macro `R@1/2/5 = 0.3881 / 0.6399 / 0.8290` (`2wikimultihopqa` `R@5 = 0.9600`, `EM = 0.7200`, `F1 = 0.8033` `PASS`; `hotpotqa` `R@5 = 1.0000`; `musique` `R@5 = 0.7000`; `nq` `R@5 = 0.6051`; `popqa` `R@5 = 0.8800`), `EM = 0.3714`, `F1 = 0.4885`.
- **IEEE `<f2>` `float16` Storage Parity (`52,959` chunks, Pre-`U4.5` Baseline):** `0.01057%` 1-bit RaBitQ flips and `0.0000` `Tier E` `4-DS H4` / `MH AH@5` metric delta against `float32`.

<a id="7-removal-inventory"></a>
<a id="91-remaining-cleanup-after-the-614-line-retirement"></a>

## 7. Removal Summary

Retired legacy OpenIE/W3C/SHACL/PPR/HMM storage (`yaw/daemon/graph/**`), `sqlite-vec` / `vec0`, `CandidateStageCache`, `yaw_stage1`, `tokens_json`, `entities_json`, `SearchParams`, `resolve_retrieval_params`, and `VectorSearch` completely under [bare-bones-replacement-sprint.md](reviews/bare-bones-replacement-sprint.md) and `EVAL-5` ([mdl-dag-sprint.md](reviews/mdl-dag-sprint.md)).

<a id="8-checkpoints"></a>
<a id="92-performance-review-measured-implementation-units"></a>

## 8. Checkpoints

- `EVAL-5` (`5c4b115`): `M_FINAL_1B` shipped on `dev` with plain SQLite 5-table schema (`chunks`, `chunk_fts`, `chunk_vocab`, `rabitq_index`, `citation_graph`).
- Sprint `3.2`–`3.3` (`U3`–`U5`): `U3a` modularized `yaw/retrieval/**/*.py` (`C901 <= 15`, `0.0` `M_FINAL_1B` & `64+64==128` parity); `U4` landed `pool_k` decoupling, `dedup_ranked_positions`, `SearchResult` (`coverage`, `next_candidates`, `< 0.05 ms` sparse cross-doc `links`), `yaw/retrieval/slip.py`, and `4,096`-entry bounded caches; `U4.5` added exact `[sl, el]` `fingerprint_str` verification, fenced-immune H1 document-title resolution, and `(path:es-ee)` AST-island hydration; `U5` added dual-root Librarian `wiki_root`.
- **Epic 4 Port (`exp/epic4-retrieval-lift`, `M_EPIC4_KEFF`):** Promoted sealed-Holdout-verified `L4f` eligible-strict `<f2>` Hop-0 frontier sharpening, `L4c` `1/(h+1)` depth-tempered diffusion, and Shannon-perplexity `Keff` Bonferroni sentence `MaxSim` (`SentenceRescorePlan`, `prepare_search_rescore`, `finalize_search_rescore`, `split_chunk_sentences`) into `yaw/retrieval/`, `yaw/runtime.py`, `yaw/qa.py`, and `scripts/benchmark.py` ([epic-4-retrieval-trials.md](reviews/epic-4-retrieval-trials.md)).

<a id="9-verification"></a>

## 9. Verification

Real-substrate tests live in `tests/test_retrieval.py` and `tests/test_runtime.py` (unmocked SQLite WAL snapshots, batched `<f2>` point lookup + consistency errors, `1`-bit SoA RaBitQ packing, Beta-tail LUT parity, `L4f` eligible-strict frontier sharpening, `L4c` depth-tempered cyclic citation diffusion, conditional Noisy-OR, `Keff` skip / mass conservation / zero-disk without `embed_fn` / async `DspyBatchEmbedder.acall`, 1-bit DPP, `coverage`/`pool_k` parity, non-hydrating `dedup_ranked_positions`, `SearchResult.links`, `4,096`-cap caches, multilingual FTS5, and disk `fingerprint_str` hydration).

```powershell
uv run --offline --locked ty check
uv run --offline --locked ruff check
uv run --offline --locked ruff format --check
uv run --offline --locked pytest -o addopts="" tests/test_retrieval.py
git diff --check
```

Measurements recorded in: [evaluation-graph-storage.md](evaluation-graph-storage.md) and [evaluation.md](evaluation.md).

## Decisions

- 2026-11-06: "Should stay literals, NER is only allowed to capture skos:Concept and owl:NamedIndividual, triple extraction can point the rdf:Statement to rdf:object = rdfs:Literal but never rdf:subject = rdfs:Literal! This is why it's two stage. NER creates the allowed rdf:subject vocabulary, with predicates able to point towards literals but never the other way around - that's the W3C ontology rules and should be in our allowed SHACL shapes." (User). Enforced across GBNF grammars, extraction/repair parsers, and closed-world SQLite SHACL shapes (§4).
- 2026-11-06: "Step 4 should be included in this unit, but obviously, you can implement one unit at a time according to whichever spec you write into @[docs/native-cocoindex-graph.md] or @[docs/native-cocoindex-indexing.md] , also sounds like you'll need to update our rules and tests to prevent these kinds of failures surfacing again." (User). Specs are promoted into `docs/native-cocoindex-graph.md` and `docs/native-cocoindex-indexing.md` and executed `1` `[target]` checkpoint unit at a time with regression tests.
- 2026-11-07: "Audit and review for root cause for batch indexing regressing back to exponential time behavior. Incremental indexing and graph publication was designed and tested to be near-constant time for 64 + 64 chunk batches vs 128 chunk batchless indexing." / "It’s a SHACL Violation CONSISTENCY_ERROR" / "you will need to /spec first." (User). Supersedes the single-batch unconditional `canonicalize_fact_definitions` overwrite from [shacl-healer-publication.md](reviews/shacl-healer-publication.md) (`c6fa080`) with validity-ordered (`3`-tier `[target]`), repair-preserving `canonicalize_fact_definitions`, `"__healed__"` label provenance, focus-isolated `SHACLHealInput` memoization (`heal_shacl_violations` `version=4` `[observed: commit c6fa080]`, `publish_graph` `version=8` `[observed: commit c6fa080]`), single-pass post-canonicalization fact embedding, and delta-scoped table updates (§4, §5).
- 2026-11-07: "SHACL healing is taking extremely long - what is the performance bottleneck here?" / "/spec please spec the remedy for your debug audit above." (User). Routes pre-hydrated focus-isolated `SHACLHealInput` payloads directly to `YawProgram.shacl_repair` (`mode="direct"`, `ProposeSHACLRepairs` with GBNF; `heal_shacl_violations` `version=5` `[observed: yaw/daemon/graph/inference/components.py:309, 50be17d]`, `publish_graph` `version=9` `[observed: yaw/daemon/indexing.py:403, 50be17d]`), aligns `STAGE_RLM_DELEGATION_RULES["shacl_repair"]`, `build_rlm_action_demos()["shacl_repair"]`, and `HealSHACLViolations` with single-step zero-argument `propose_repairs()` delegation and bound `self._focus_context` reuse, and wires `OpenIEEndpoint.progress_callback` from `YawGraphEngine.emit_indexing_progress` for intra-batch semantic adjudication and SHACL healing progress telemetry (§4, §5).
- 2026-11-07: "/spec remedy gaps 1-5 in @[docs/native-cocoindex-indexing.md] and @[docs/native-cocoindex-graph.md] - remember the separation of concerns, one is for indexing and the other is for graphing. Use subagents to protect your own context from bloat." (User). Remedies Gaps 1–5 in the graph specification: (1) resolves the per-owner declaration vs. single-component atomicity contradiction by keeping `publish_graph` (`DatabaseSink.__call__`) as the sole atomic producer for all `15` `[target]` graph tables (including `chunk_vec` populated from `ChunkProcessOutput.vector_f32` with `0` `[target]` planner `embed_text` calls) while `plan_graph_publication` retires `clone_graph_to_memory` and full-table `SELECT *` survivor scans (`CG-GRAPH-2`); (2) keys `managed_sqlite.py:mount_table` by `TableKey(db_identity, name)` so shared `<state_dir>/coco_lmdb` never collides across candidate DBs; (3) retires `load_active_chunk_inferences` in favor of direct `Sequence[ChunkProcessOutput]` input from `publish_graph`; (4) specifies `sqlite-vec == 0.1.9` `[measured: uv.lock:2221-2222, 50be17d]` `vec0` virtual tables (`USING vec0(<pk_col> TEXT PRIMARY KEY, embedding float[N] distance_metric=cosine)`), `DELETE`+`INSERT` virtual-table upserts, and `WHERE embedding MATCH ? AND k = ?` KNN queries in `vectors.py` and `graph_ops.py` (`CG-GRAPH-1`); and (5) supersedes the `C3` exemption to retire `CandidateStageCache`, `candidate_stage_cache`, and `_text_vec_cache` completely (`C5`).
- 2026-11-07: "Plan doesn’t take subagent orchestration into account, should be explicitly defined." (User). Defines the mandatory subagent orchestration pipeline (`research` -> `ontologist` -> `simplifier` -> `critic (Model="flash")`) across §8 Checkpoints so the parent agent orchestrates slices without context bloat.
- 2026-11-08: W3C ontology simplification & deterministic statement canonicalization ([w3c-improvements.md §§12–13](archive/w3c-improvements.md#12-strict-judgelabels-identity-equivalence--canonical-gemma-4-3-stage-cascade-without-python-token-overrides-or-auto-merge-gates), [epistemic-confidence-spec.md §§1.3, 2.4](archive/epistemic-confidence-spec.md#13-empirical-bayes-1-hop-shacl-s27-resolution-zero-magic-thresholds-invariant-w5), [shacl-healer-publication.md](reviews/shacl-healer-publication.md), [incremental-publication-work.md](reviews/incremental-publication-work.md)): (a) retires cross-label auto-merge gates (`auto_merge_cosine_gate`, `auto_merge_difflib_gate`) and Python token overrides (`_is_acronym`, `is_modifier_head_specialization`, `_has_disjoint_non_acronym_tokens`) in `planner.py`, keeping only same-norm sense consolidation (`text_processing(name_a) == text_processing(name_b) and d_sim >= synonymy_threshold and not _is_active_fact_pole(ea, eb)`, Invariant `W2`) and strict `JudgeLabels` equivalence (`merge(A, B) <=> equivalent(A, B) = true`, Invariant `W1`); (b) supersedes the `2026-11-07` Tier 3 invalid-assertion `spo_def` fallback in `canonicalize_fact_definitions` with Tier 3 deterministic synthesis (`f"{subj_name} {pred} {obj_surface}."`, Invariant `W4`), reserving `heal_shacl_violations` for entity-level semantic violations; (c) enforces universal statement irreflexivity (`is_irreflexive_statement`, Invariant `W3`) across entity and literal objects; (d) enforces single-surface `skos:prefLabel` and `clean_surface_label`; and (e) enforces non-transitive `1`-hop `skos:broader` S27 disjointness + post-repair `auto_heal_deterministic_shacl` in `plan_graph_publication` (Invariant `W5`, bumping `judge_semantics` and `publish_graph` to `version=2` while keeping `extract_chunk` at `version=2`).
- 2026-11-09: "Review our cocoindex implementation against cocoindex skill and docs, are we inventing our own orchestration, caching, fingerprinting etc when cocoindex already provides it? Make a comprehensive audit." / "Please /spec these changes." (User). Remediates Anti-Pattern 6 (`ManagedTableTarget.delete_row(key)` in `yaw/daemon/graph/storage/managed_sqlite.py` replacing `target._provider.target_state(key, DELETE_ROW)` in `yaw/daemon/graph/storage/rows.py:333` at `28a1113`, plus the AST cross-object private attribute gate in `tests/core/test_architecture.py`) and updates `plan_graph_publication` (`yaw/daemon/graph/planner.py:854` at `28a1113`) to compute `input_fingerprints = {out.chunk_id: fingerprint_object((settings, out.pointer, out.text)).hex() for out in ordered_outputs}` in support of Anti-Pattern 1 ([native-cocoindex-indexing.md §5](native-cocoindex-indexing.md#5-design-current-state)).
- 2026-11-09: "Why exactly do we have the distinction between \"yaw_indexing\" and \"yaw_frozen_indexing\" - what's the point with having both instead of only \"yaw_indexing\"?" / "But why on earth is it indexing in memory instead of from the disk? Sounds super complex just to point the indexing pipeline at two different folders, production-ingestion/** and optimization-ingestion/**, and what happens when we want to optimize from the actual production corpus with GEPA?" / "Basically, the way I'd like to see this work, is that when uv run yaw dspy optimize is called, an optimize cocoindex app is launched, pointed into whatever was set up as the corpus, using the exact same pipeline as the production ingestion pipeline. The only difference, imo, should be the GEPA optimization and the corpus directory, to avoid polluting the production database... that's what the sandbox is supposed to mean." / "The point was to simply remove the hand rolled parallel ingestion path, and point the pipeline to a separate Target.optimize = F(Source.optimize) instead of Target.production = F(Source.production). The F stays the same." / "I don't understand this either. Why is there a separate benchmarking ingestion path?" (User). Unifies production ($\text{Target}_{\text{production}} = F(\text{Source}_{\text{production}})$), GEPA optimization ($\text{Target}_{\text{optimize}} = F(\text{Source}_{\text{optimize}})$), and benchmarking ($\text{Target}_{\text{benchmark}} = F(\text{Source}_{\text{benchmark}})$) onto the single `indexing_app_main` (`"yaw_indexing"`) pipeline in [native-cocoindex-indexing.md](native-cocoindex-indexing.md), retiring the parallel in-memory frozen pipeline (`frozen_indexing_app_main`, `process_frozen_chunk`, `frozen_chunk_metadata`, `partition_frozen_chunks`, `FrozenChunkStream`, `"yaw_frozen_indexing"`).

### P2 relation decision (2026-11-13)

The former hierarchy then related model cascade is replaced by one typed relation judgment after strict identity, with `skos:broader`, `skos:narrower`, `skos:related`, or `owl:differentFrom` relative to A and B. BroaderG, individual-to-class broaderI, and architectural-part broaderP remain eligible; causation, mitigation, protocol use and co-occurrence alone do not establish hierarchy. Direct facts bypass identity and direct/shared-role evidence establishes relatedness if no hierarchy is selected. Deterministic evidence adds no model vote. This is a target until the P2 review records implementation and gates.
