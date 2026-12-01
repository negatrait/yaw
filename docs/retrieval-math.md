# YAW Retrieval Mathematics (`M_EPIC4_KEFF`)

| Relation | Links |
| --- | --- |
| Owns code | `yaw/retrieval/*.py` |
| Rules | [FOUNDATIONAL.md](../FOUNDATIONAL.md), [AGENTS.md](../AGENTS.md) |
| Peers | [architecture.md](architecture.md), [mcp-and-wiki.md](mcp-and-wiki.md), [benchmarks.md](benchmarks.md) |

YAW performs multi-hop hybrid retrieval strictly without generative LLMs (`yaw/retrieval/` imports only stdlib, `numpy`, `scipy`, `sqlite3`, `yaw.core`, and `cocoindex.connectorkits.fingerprint.fingerprint_str`). All scoring formulas derive thresholds from corpus and query statistics (`log2 N`, `df`, Gram spectrum) without arbitrary scalar weights or hand-tuned stopword lists.

## 1. 1-Bit Extended SoA RaBitQ & Spherical-Null Beta Surprisal

- **Orthogonal Rotation & SoA Bit Packing (`yaw/retrieval/rabitq.py`):** Centered unit vectors are transformed via a deterministic 3-round Walsh-Hadamard + permutation orthogonal rotator (`_RABITQ_SEED + dim`) and packed column-major as `codes: uint8[W*8, N]` (`W = ceil(dim / 64)`) alongside float32 inner-product corrections `ip_norm[N]`.
- **L1-Blocked Byte-LUT Dot Product (`rabitq_dot_lut`):** Evaluates `<x_bar_i, rotated_q>` in cache-resident blocks of `8,192` columns using a `(active_bytes, 256)` float32 byte lookup table (`250.8 ms` p50 at `N = 2,083,651, D = 768` vs. `1,017.9 ms` for naive 2D gather).
- **Shannon Effective Dimension (`d_eff`):** Computed from the exact eigenvalues of the centered unit Gram matrix `eigvals(G) / N` (using `X @ X.T` when `N < D` and `X.T @ X` otherwise): $d_{\text{eff}} = \max(2.0, \exp(-\sum_k p_k \ln p_k))$.
- **Beta-Tail Surprisal LUT (`eval_pos_beta_nats_lut`):** Positive spherical cosines $c > 0$ map monotonically into $-\ln I_{1 - c^2}(\frac{d_{\text{eff}} - 1}{2}, \frac{1}{2}) \text{ (nats)}$ via a precomputed `16,384`-bin piecewise-linear LUT over $z = \sqrt{-\ln(1 - c^2)}$ on $[0, \text{TANGENT\_RHO\_CLIP}]$, falling back to exact `scipy.special.betainc` in the extreme upper tail.

## 2. Multilingual Lexical Search (`chunk_fts`, `chunk_vocab`)

- `normalize_fts_unicode61` casefolds text and emits overlapping CJK character bigrams into the contentless `unicode61` FTS5 index alongside normalized terms.
- Query matching (`yaw/retrieval/lexical.py`, `yaw/retrieval/fts_query.py`) combines direct term lookups, umlaut folding/reverse folding (`ä/ö/ü/ß` <-> `ae/oe/ue/ss`), `chunk_vocab`-backed left-prefix stemming, Koehn–Knight compound splitting verified against `chunk_vocab`, Positive-PMI adjacent word collocations, and CJK 1–4 character spans, scored via Robertson–Sparck Jones IDF and bounded in `vocab_doc_cache` (`CACHE_MAX_ENTRIES = 4_096`).

## 3. `M_EPIC4_KEFF` Graph Diffusion, `Keff` Rescoring & `C6a_ALPHA2` Two-Space Reranking

1. **`L4f` Hop-0 Frontier Sharpening (`yaw/retrieval/search.py`, `yaw/retrieval/diffusion.py`):** `prepare_query_vector` computes float64 norms and applies thin SVD (`np.linalg.svd`) for rank-safe orthogonal deflation of excluded vectors; Hop-0 candidates are re-scored against the raw `<f2>` `embedding_f16` query inner products (under `snapshot_tx`), computing local subspace effective dimension $d_{\text{pool}}$ and sharpening eligible seed probabilities cleanly.
2. **`L4c` Tangent-Steered Cyclic Citation & 1-Bit PMI Diffusion (`yaw/retrieval/graph.py`, `blob.py`, `titles.py`, `operators.py`):**
   - `CitationGraph` encodes forward chunk->doc references (`fi`, `fx`), reverse doc->chunk postings (`ri`, `rx`), doc-to-chunk spans (`dc_indptr`, `dc_indices`), and 64-way radix-spilled cross-document proper-noun/bigram PMI edges (`pmi_*`, `cpmi_*`) filtered by exact `int64` statistical support and lift bounds. Verified `wiki:` frontmatter `sources[].rel_path` entries emit exact `(wiki_chunk -> primary_doc)` edges while forbidding `wiki:`-to-`wiki:` loops, and `doc_titles` is persisted solely in `doc_titles_blob`.
   - `build_diffusion_operators` precomputes edge tangent projections clipped at `TANGENT_RHO_CLIP`, combining forward/reverse citation hops with non-self-loop PMI transitions tempered by `1 / (h + 1)` depth decay and Noisy-OR evidence aggregation.
3. **Shannon `Keff` Sentence MaxSim (`prepare_search_rescore` / `finalize_search_rescore`):** When `embed_fn` is active, multi-sentence candidates (`len(sents) > 1`) split via `SENT_SPLIT_RE` (skipping single-sentence chunks with exact `delta_sent == 0` and pruning provably rank-inert low-`a0_sub` candidates via exact Hop-0 mass bounds), memoizing `<f2>` sentence matrices in `RetrievalIndex.sent_vec_cache` keyed by `(chunk_id, source_hash)` and carrying `cand_vecs`, `ptr_by_pos`, and `hydrated_files` on `SentenceRescorePlan` so `finalize_search_rescore` remains strictly SQLite-free.
4. **Two-Space Orthogonal-Residual Greedy Reranking (`yaw/retrieval/diffusion.py`, `yaw/retrieval/ranking.py`: `rerank_twospace_orth`, `C6a_ALPHA2` + `KF1a_LEX_UNCOV` / `F1a_LEX_UNCOV`) & MaxP Dedup:** Diversifies `pool = order[:m_pool]` (`step=0` picks `pool[0]`) via incremental $O(k m D)$ `q_perp`/`v_perp` orthogonal projection updates (`CONSISTENCY_ERROR` on non-finite gains) and `score_t(j) = log(max(p_j, 1e-30)) + max(d1b_j * I_cor(j), I_part(j | S_{t-1})) / t_path`, where `I_part(j | S_{t-1}) = alpha^2 * I_part_vec(rho_p, d_rem) + sum_{w in Q, w not covered by S_{t-1}} I_RSJ(w) * 1[w in j]` adds parameter-free uncovered `fts5vocab` RSJ nats (`KF1a_LEX_UNCOV` post-`Keff`, `F1a_LEX_UNCOV` pre-`Keff`) to Double-Gram-Schmidt orthogonal-residual partial surprisal in `d_rem = max(2.0, d_eff - n_q)`, combining them with 1-bit Cholesky residual `d1b_j` corroboration against `pool[0]` before `dedup_ranked_positions(..., include_island=True)` collapses overlapping AST-island spans.

## 4. Zero-Copy Disk Hydration & Canonical Sparse Slip

- **Pointer-Only Hydration (`yaw/retrieval/hydration.py`):** `RetrievalIndex` keeps compact NumPy columnar arrays (`ChunkColumns`) and zero-copy read-only `codes`. `(source_hash, title)` is fetched on demand via `fetch_chunk_pointers` / `fetch_chunk_titles`. `hydrate_passage` reads `[start_line, end_line]` (`include_island=False`), while `hydrate_ranked_passages` expands to `[ast_island_start, ast_island_end]` (`(path:es-ee)`), verifies `[start_line, end_line]` against disk with `fingerprint_str`, and marks drifted or superseded snapshots `stale_on_disk=True` (`text=""`).
- **Sparse Wire Slip (`yaw/retrieval/slip.py`):** `build_recall_payload` omits empty/false/non-finite optional keys, attaches `"log_bf"`, `"coverage"`, `"next"` cues (`fetch_chunk_titles` with `idx.doc_titles` / `rel_path` fallback), `< 0.05 ms` cross-doc `"links"` (`cite` or global rarest `pmi`), and `"sha256:"` `content_hash`. `dump_recall_json` enforces RFC 8259 strict JSON (`allow_nan=False`).
