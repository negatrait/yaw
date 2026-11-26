# `E3-P8`: Tier-3 Performance & `< 2 GiB` Streaming Scale Specification

Status: deferred until after Epic 4 retrieval-lift schema freezes (`2026-11-25`, see [epic-4-retrieval-refinements.md](../epic-4-retrieval-refinements.md#4-decisions); originally triggered by `G6-B` Stop Rule on `dev`).

| Relation | Links |
| --- | --- |
| Governed by | [FOUNDATIONAL.md](../../FOUNDATIONAL.md), [AGENTS.md](../../AGENTS.md), [epic-3-performance.md](../epic-3-performance.md) |
| Rules | [docs.md](../../.agents/rules/docs.md), [retrieval.md](../../.agents/rules/retrieval.md), [pipeline.md](../../.agents/rules/pipeline.md), [tests.md](../../.agents/rules/tests.md) |
| Owns code | None (`Tier-3` design & execution spec; code belongs to [native-cocoindex-graph.md](../native-cocoindex-graph.md) for `yaw/retrieval/`, [native-cocoindex-indexing.md](../native-cocoindex-indexing.md) for `yaw/pipeline/`, and [enterprise-rag-bench-training-plan.md](../enterprise-rag-bench-training-plan.md) for `scripts/benchmark.py`) |
| Peers | [epic-3-librarian-wiki-sprint.md](epic-3-librarian-wiki-sprint.md) (`U6` & `G6` Stop Rule), [epic-3-performance.md](../epic-3-performance.md#34-goal-2--demoscene-execution-speed-msgspec-dis-bytecode--vectorized-csr) (`§3.4` Goal 2), [native-cocoindex-graph.md](../native-cocoindex-graph.md), [native-cocoindex-indexing.md](../native-cocoindex-indexing.md), [enterprise-rag-bench-training-plan.md](../enterprise-rag-bench-training-plan.md) |
| References | [mdl-dag-sprint.md](mdl-dag-sprint.md), [evaluation-ingestion.md §G6-A & G6-B](../evaluation-ingestion.md#2026-11-25-sprint-33-g6-a-rlm-bridge--g6-b-512k-doc-erb-scale-probe) |
| Records | [evaluation-ingestion.md](../evaluation-ingestion.md), [evaluation.md](../evaluation.md) |

---

## 1. Context, `G6-B` Empirical Baseline & Memory Bottlenecks

The `G6-B` scale probe (`probe_g6_erb_results.json` `[measured]`) quantified the full upstream `onyx-dot-app/EnterpriseRAG-Bench` (`ERB`) corpus and local silicon envelope, triggering the `G6` Stop Rule prior to any full-corpus `dspy.RLM` or `512k`-doc indexing run:

- **Upstream Corpus Scale & Deduplication (`[measured: probe_g6_erb_results.json]`):**
  - `documents/test.parquet` (`1,409,893,131 B` / `16.478s` download) contains `511,962` rows resolving to `511,958` unique `doc_id`s across `4` duplicate `doc_id`s (`dsid_f292876dbb47462d85997383af306490`, `dsid_8a0c5430bac64f8da21c2cee5a7f4df5`, `dsid_feb1e9063ebb4947bb4f935393c01f0f`, and gold `dsid_6df52fdb96ae4edcb76464738bca3340` — all `4` with distinct `title` and `content`), requiring deterministic upstream duplicate handling during shard hydration.
  - `questions/test.parquet` (`408,737 B` / `0.452s`, `500` rows, `722` unique `expected_doc_ids`, `0` missing) partitions cleanly at `seed = 42` across `489` connected components into disjoint `dev` (`162` questions = `135 train + 27 val`, `254` gold docs + `165,640` non-gold = `165,894` docs, `0.748 GiB`) and `bench` (`338` questions, `468` gold docs + `345,596` non-gold = `346,064` docs, `1.561 GiB`) with `0` shared gold docs and `0` shared corpus docs.
  - Combined `.md` footprint is `2,479,552,705 B` (`2.309 GiB`) across `256` 2-char SHA-256 shards (`1,880`–`2,138` files/shard; `mean = 4,843.27 B/doc`, `p50 = 4,347 B`, `p95 = 9,019 B`, `max = 42,343 B`).
  - At `1000`-char / `850`-stride chunking (`6.021` chunks/doc), the full corpus yields `~3,082,370` chunks: `~998,848` chunks in `dev` and `~2,083,651` chunks in `bench`.
- **Host RAM Envelope vs. Non-Streaming Peak (`[measured]` / `[target]`):**
  - Host physical RAM is `31.1 GiB` with `~5.0 GiB` available headroom under resident local inference servers (`embeddinggemma-2` at `80.45 chunks/s` `b=5, c=2` / `96.44 chunks/s` `b=16, c=4`; `gemma-4-e4b` at `2.957 s/call`).
  - Current non-streaming indexing ([yaw/pipeline/targets.py](../../yaw/pipeline/targets.py), [yaw/retrieval/db.py](../../yaw/retrieval/db.py), [yaw/retrieval/graph.py](../../yaw/retrieval/graph.py)) and DPR evaluation ([scripts/benchmark.py](../../scripts/benchmark.py)) materialize full-corpus dense matrices and Python text collections simultaneously (`~19–30+ GiB` peak at `N = 2.08M` `[target estimate]`):
    1. `compute_db_fingerprints` `.fetchall()` loads all `N` `embedding_f16` blobs + Python row tuples (`~3.2 GiB`).
    2. `compute_index_artifacts` stacks `raw` (`float32` `6.0 GiB` + `vstack` staging `6.0 GiB`), `transform_vectors` (`centered` + `unit` `~12 GiB`), and `rotate_vectors` (`~6.0 GiB` + `1.5 GiB` bit buffers).
    3. `hydrate_corpus_chunks` retains `ct: list[str]` (`~2.5 GiB`) while `_collect_corpus_vocab_stats` builds `bg_post: dict[tuple[str, str], list[int]]` (`~10–20+ GiB` Python tuple/list overhead).
    4. `scripts/benchmark.py` `_load_normalized_dpr_embeddings` materializes `b"".join(...)` (`~3.0 GiB`) + `dpr_f32` (`~6.0 GiB`) + normalized copy (`~6.0 GiB`).

**Mandate (`E3-P8`):** Redesign index materialization and DPR baseline scoring to stream within **`< 2 GiB` peak RAM** at `N = 2,083,651` (`dim = 768`), reeling in **`rabitqlib>=0.9.0`** (`VectorDB-NTU/RaBitQ-Library`, verified `cp314-win_amd64` CPython 3.14 wheel on PyPI; exposing `IvfIndex`, `HnswIndex`, `SymqgIndex`, `RaBitQKMeans`, `QGKMeans` with incremental `.add()` / `.save()` / `.load()`) alongside `stdlib` + `NumPy`/`SciPy` for the streaming `P8-2` 64-way radix PMI graph and `P8-3` chunked DPR scorer, while preserving **bit-identical `M_FINAL_1B` parity** on the zero-parameter SQLite baseline (`pyproject.toml` runtime dependency + `Rule 12` `"retrieval"` `"rabitqlib"` authorization apply when `E3-P8` implementation executes).

---

## 2. `< 2 GiB` Streaming Architecture

### 2.1 2-Pass Streaming RaBitQ (`compute_rabitq_streaming`) & `rabitqlib>=0.9.0` Streaming FastScan (`~302 MiB` Peak at `N = 2.08M`)

Reeling **`rabitqlib>=0.9.0`** into `E3-P8` (`[measured: PyPI rabitqlib-0.9.0-cp314-cp314-win_amd64.whl]` — verified `import rabitqlib` cleanly under Python `3.14.9` on Windows `AMD64`) gives two complementary low-memory paths that both eliminate `O(N · D)` full-matrix stacking:

1. **Streaming `rabitqlib>=0.9.0` C++ FastScan Path (`IvfIndex` / `HnswIndex` / `SymqgIndex` / `RaBitQKMeans`):**
   - `IvfIndex`, `HnswIndex`, and `SymqgIndex` natively support chunked batch `.add(batch_f32)` without materializing `(N, D)` `float32` matrices, plus `.save(path)`/`.load(path)` binary serialization and multi-threaded SIMD FastScan `.search(queries, k, ...)` (`nprobe` / `ef_search`).
   - **Verified Thin-Interface Caveat (`[measured: rabitqlib==0.9.0]`):** The Python surface exposes only trained stateful top-$k$ ANN indexes (`train` / `add` / `remove` / `search` / `save` / `load`) and k-means (`RaBitQKMeans`, `QGKMeans`) — it does **not** expose raw rotated bit codes, arbitrary subset or all-$N$ cosine scoring, 1-bit DPP unpacking, or single-row SQLite blob serialization.
   - Therefore `P8-0` evaluates `rabitqlib` strictly as an optional top-$M$ dense seed front-end (paired with on-demand `fetch_point_vectors` / SQLite citation-edge scoring or dual storage), benchmarked head-to-head against the zero-sidecar SoA baseline + `§2.5` query optimizations (`RSS`, recall parity, and query latency) rather than as a drop-in replacement for [yaw/retrieval/rabitq.py](../../yaw/retrieval/rabitq.py).
2. **Cursor-Driven 2-Pass SQLite SoA Reference (`compute_rabitq_streaming`, `B = 16_384`, `[target]`):**

1. **Pass 1 — Streaming Fingerprints, Validation & `float64` Mean (`~48 MiB` working batch, `0` raw `f16` blobs retained):**
   - Stream `SELECT chunk_id, embedding_f16, rel_path, source_hash, start_line, end_line, char_start, char_end, ast_island_start, ast_island_end, title FROM chunks ORDER BY chunk_id ASC` via `cursor.fetchmany(16_384)`.
   - Update incremental `vec_sha256` and `source_sha256` identically to `fingerprint_rows` ([yaw/retrieval/db.py](../../yaw/retrieval/db.py)).
   - Decode each batch to `batch_f32` (`(m, D)` `float32`, `16_384 × 768 × 4 B = 48.0 MiB`), fail fast with `YawRuntimeError("CONSISTENCY_ERROR", ...)` on mismatched byte length or `not np.all(np.isfinite(batch_f32))`, and accumulate exact `float64` `sum_vec += batch_f32.sum(axis=0, dtype=np.float64)`.
   - Append compact chunk pointer metadata (`chunk_ids`, `pointers`, `distinct_paths`, `path_idx_arr`) while discarding raw `embedding_f16` bytes after each batch.
   - Finalize `mean_vec = (sum_vec / float(n)).astype(np.float32)` for `n >= 2` (or `np.zeros(dim, dtype=np.float32)` for `n < 2`).
2. **Pass 2 — Pre-Allocated SoA Packing & Exact `D × D` Gram `d_eff` (`~302 MiB` peak at `N = 2,083,651, D = 768`):**
   - Pre-allocate exact final output arrays once (`W = (dim + 63) // 64 = 12`):
     - `codes = np.empty((W * 8, n), dtype=np.uint8)` (`96 × 2,083,651 B = 190.76 MiB`), with 3D view `codes_3d = codes.reshape(W, 8, n)` (`codes[:, off:off+m]`).
     - `ip_norm = np.empty(n, dtype=np.float32)` (`4 × 2,083,651 B = 7.95 MiB`).
     - `gram = np.zeros((dim, dim), dtype=np.float64)` (`768 × 768 × 8 B = 4.50 MiB`).
   - Build deterministic `rot = build_rotator(dim)` once. Stream `SELECT embedding_f16 FROM chunks ORDER BY chunk_id ASC` in `B = 16_384` batches:
     - `unit_b = transform_vectors(batch_f32, mean_vec)` (`~48 MiB`).
     - Accumulate exact centered-unit Gram matrix: `gram += unit_b.astype(np.float64).T @ unit_b.astype(np.float64)`.
     - Quantize slice `codes_b, ip_b = pack_rabitq_soa(unit_b, rot)` (`~48 MiB` rotated batch) and write directly into `codes[:, off:off+m] = codes_b` and `ip_norm[off:off+m] = ip_b`.
   - Compute exact full-corpus Shannon `d_eff` from `gram` in `< 15 ms` `[target]` without $O(N \cdot D^2)$ SVD:
     - If `n < 2`: `d_eff = float(max(2, dim))`.
     - Otherwise: `eigvals = np.linalg.eigvalsh(gram) / float(n)`, filter `pos = eigvals[eigvals > 1e-12]`, and evaluate $\exp(-\sum p_i \ln p_i)$ clamped at `>= 2.0`.
     - *Note on `_SPECTRUM_SAMPLE_CAP = 2048` ([yaw/retrieval/rabitq.py](../../yaw/retrieval/rabitq.py)):* Current `compute_shannon_d_eff` strides `N > 2048` down to `2048` rows; unifying both streaming and in-memory `compute_shannon_d_eff` onto exact `eigvalsh(gram / n)` removes subsampling variance while preserving exact `eigvalsh(X.T @ X / n) == (svdvals(X) ** 2) / n` mathematical equivalence (`atol <= 1e-6`).

| Buffer (`N = 2,083,651`, `D = 768`, `B = 16,384`) | Shape & Dtype | Peak RAM (`MiB`) |
| --- | --- | ---: |
| Final SoA codes (`codes_3d` `(12, 8, n)`) | `(96, 2_083_651) uint8` | `190.8` |
| Final inner-product norms (`ip_norm`) | `(2_083_651,) float32` | `7.9` |
| Exact Gram accumulator (`gram`) | `(768, 768) float64` | `4.5` |
| Streaming batch (`f16` + `f32` + `unit_b` + `rotated`) | `(16_384, 768)` working set | `~96.0` |
| **Streaming RaBitQ Kernel Peak** | **Total (`codes` + `ip_norm` + batch)** | **`~302 MiB`** |

### 2.2 Disk-Bounded 2-Pass Streaming `build_citation_graph` + 64-Way NumPy Radix PMI (`~450–750 MiB` Peak)

Eliminate both `ct: list[str]` (`~2.5 GiB`) and Python `bg_post: dict[tuple[str, str], list[int]]` (`~10–20+ GiB`) by streaming one file at a time and spilling deduplicated per-chunk integer bigram records to `K = 64` radix-partitioned binary temp files:

1. **Single-File Streaming Iterator (`hydrate_doc_chunks_iter`):**
   - Group `pointers` by `rel_posix_path` (using compact `path_idx` slices rather than duplicating strings).
   - For each distinct file, read once (`hydrate_one(..., strict=True)`), resolve `doc_titles` via `_resolve_chunk_doc_h1` for Markdown files, yield `(rel_path, doc_pos, list[(chunk_pos, chunk_text)])`, and drop the file's lines and strings immediately (`< 1 MiB` active file text in RAM).
2. **Pass 1 — Vocabulary, Proper Nouns & 64-Way Binary Bigram Spill:**
   - Maintain compact token interning `token_to_id: dict[str, int]` (`uint32` dense IDs `0..V-1`), `id_to_token: list[str]`, and `array('I')` / growable `uint32` counters `tot_cnt`, `cap_cnt`, `w_df`.
   - For each streamed chunk `(u, raw_chunk)`:
     - Run `norm_entity_text`, `_accum_sentence_cap_stats` (mapping `w` -> `wid`), and extract `cf_toks` + `CJK_RUN_RE` bigrams identically to `_collect_corpus_vocab_stats` ([yaw/retrieval/graph.py](../../yaw/retrieval/graph.py)).
     - Deduplicate `(wid_a, wid_b)` per chunk `u` (`seen_bg: set[int]` packed as `(wid_a << 32) | wid_b`) and write `struct.pack("<III", wid_a, wid_b, u)` (`12 B` record) into bucket `k = ((wid_a * 0x9E3779B1) ^ wid_b) & 63`.
     - Open `64` binary spill files inside `tempfile.TemporaryDirectory()` wrapped with `256 KiB` `io.BufferedWriter` buffers (`64 × 256 KiB = 16 MiB` total write-buffer RAM `[target]`; `~31 MiB`/bucket on disk for `~165M` per-chunk bigram records, `~2.0 GiB` total transient spill).
   - Finalize `prop_nouns = frozenset(id_to_token[wid] for wid in range(V) if 2 * cap_cnt[wid] > tot_cnt[wid])` and `w_df_arr = np.asarray(w_df, dtype=np.int64)`.
3. **Bucket-by-Bucket NumPy Radix Aggregation (`< 180 MiB` Transient Bucket Peak):**
   - Flush and close all `64` spill writers; delete temporary `seen_bg` / capitalization counters.
   - Process bucket `k = 0..63` sequentially (`1` bucket in RAM at a time):
     - Read via `recs = np.fromfile(bucket_path, dtype=np.dtype([("a", "<u4"), ("b", "<u4"), ("u", "<u4")]))` (`~31 MiB`), then immediately unlink `bucket_path` to reclaim disk.
     - Sort in-place (`recs.sort(order=("a", "b", "u"))`), extract run boundaries where `(a, b)` changes, and compute vectorized `counts = np.diff(starts)` (`int64`).
     - Apply vectorized `int64` PMI support & lift bounds (preventing `uint32` overflow on `w_df[a] * w_df[b]`):
       - `(counts >= 2) & (counts <= db)` where `db = max(4, math.ceil(math.sqrt(max(1, n))))`.
       - `counts * n >= 2 * w_df_arr[run_a] * w_df_arr[run_b]`.
     - For surviving candidate runs only, check `distinct_docs >= 2` in $O(\text{count})$ without set allocations: `d = path_idx_arr[u_slice]; bool(np.any(d[1:] != d[0]))`.
     - Retain surviving `(len(u_slice), term, u_slice.astype(np.int32))` and drop `recs` before loading bucket `k + 1`.
   - Sort surviving PMI items globally by `(count, term)` identically to `_build_pmi_csr`; assign `eid = 0..n_pmi-1`. Build `pmi_indptr`, `pmi_indices`, `pmi_terms` directly from concatenated `int32` arrays, and build `cpmi_indptr`, `cpmi_indices` via `np.argsort` on chunk ID `u` (preserving `(u, eid)` ascending order since `eid` is already sorted by `(count, term)` — zero per-chunk Python list sorting).
4. **Pass 2 — Streaming Title-Reference CSR (`array('i')` Buffers):**
   - Build `tbfw_clean = build_title_index(pointers, doc_titles_norm, prop_nouns=prop_nouns)` and `tk_to_docs` (`len(pos_tup) <= db`).
   - Stream corpus files once more via `hydrate_doc_chunks_iter` (`< 1 MiB` active text), match `tbfw_clean` titles per sentence (`_match_sent_title_targets`), and write edges directly into compact `array('i')` buffers (`fwd_counts`, `fwd_targets`, `rev_src_docs`, `rev_chunks`), converting to `int32` CSR `fi`, `fx`, `ri`, `rx` via `np.frombuffer` + `np.argsort` (avoiding `2.08M` Python `list[int]` containers).

### 2.3 Chunked DPR Scoring in `scripts/benchmark.py` (`~192 MiB` vs. `~15.6 GiB`)

Replace `_load_normalized_dpr_embeddings` and `_dpr_retrieve_passages` ([scripts/benchmark.py](../../scripts/benchmark.py)) so full-corpus `ERB bench` (`N = 2,083,651`) scores DPR baselines without full-matrix materialization:

- Pre-normalize and stack query vectors `q_vecs` `(Q, D)` `float32` (`338 × 768 × 4 B = 1.0 MiB` for `ERB bench`).
- Stream `SELECT embedding_f16 FROM chunks ORDER BY chunk_id ASC` via `fetchmany(B = 65_536)` (`96.0 MiB` `f16` -> `192.0 MiB` `f32` normalized in-place, enforcing identical `np.isfinite` and `norms > 1e-12` fail-fast guards).
- For each `65,536`-row block `off:off+m`, compute `scores_b = block_f32 @ q_vecs.T` (`(65_536, Q)` `float32`, `~84.5 MiB` at `Q = 338`; tile `Q` in slices of `<= 256` queries if `Q > 256` to cap score scratch `< 64 MiB`).
- Maintain per-query running top-`pool_k` `(score, pos)` heaps / `np.argpartition` merges across blocks (`< 2 MiB`), producing exact bit-for-bit top-`pool_k` chunk IDs in **one single SQLite streaming pass** (`~280 MiB` peak vs `~15.6 GiB` previously).

### 2.4 SQLite BLOB & Compression Budget (`SQLITE_MAX_LENGTH` & `N > 5M` Paged Fallback)

SQLite's default `SQLITE_MAX_LENGTH` is `1_000_000_000` bytes (`~953.67 MiB`, `10^9 B`). Single-row storage budget at `N = 2,083,651, D = 768`:

| Artifact Column | Uncompressed (`N = 2.08M`) | Serialized / Compressed | `SQLITE_MAX_LENGTH` Margin |
| --- | ---: | ---: | --- |
| `rabitq_index.codes_blob` | `190.76 MiB` (`200,030,496 B`) | `190.76 MiB` (raw SoA `uint8`) | `5.00×` below `10^9 B` |
| `rabitq_index.ip_norm_blob` | `7.95 MiB` (`8,334,604 B`) | `7.95 MiB` (raw `<f4`) | `120×` below `10^9 B` |
| `rabitq_index.mean_blob` | `3.0 KiB` (`3,072 B`) | `3.0 KiB` | `>300,000×` |
| `citation_graph.doc_titles_blob` | `~25–40 MiB` JSON | `~8–15 MiB` (`zlib` `level=6` / Py `3.14` `compression.zstd`) | `>60×` |
| `citation_graph.graph_blob` (`YCG1`) | `~150–450 MiB` CSR + JSON | `< 350 MiB` (`[target]` `zlib` / `compression.zstd`) | `>= 2.7×` below `10^9 B` |

- **Pre-Flight Size Guard & Paged Fallback (`N > 5M`):** `reconcile_index_tables` / `pack_citation_graph_blob` asserts every serialized BLOB `<= 536_870_912 B` (`512 MiB` safety ceiling inside `10^9 B`). Above `N > 5_000_000` chunks (where uncompressed `codes_blob` crosses `458 MiB` and `YCG1` approaches `512 MiB`) or when any blob exceeds `512 MiB`, fall back to `<= 256 MiB` row-paged blobs (`rabitq_pages` / `citation_graph_pages` keyed by `page_id`, or fail fast with `YawRuntimeError("CONSISTENCY_ERROR", ...)` before SQLite `DataError` if paged schema is not yet enabled). Evaluating Python `3.14` stdlib `compression.zstd` (`E3-P6`) provides faster compression and smaller `YCG1` payloads without extra dependencies.

### 2.5 `2M+`-Chunk Query-Path Latency Streamlining (Zero-Sidecar SoA Fast Path)

At `N = 2,083,651` chunks (`codes_blob = 190.76 MiB`), sequential DRAM read bandwidth alone is `~5–10 ms` `[target]` on modern desktop memory; the primary query-latency bottleneck in the shipped `M_FINAL_1B` SoA path is avoidable per-query CPU/allocation overhead in [yaw/retrieval/rabitq.py](../../yaw/retrieval/rabitq.py) and [yaw/retrieval/search.py](../../yaw/retrieval/search.py):

1. **Cached Beta-Tail LUT for `sem_n` & `apply_tangent_steer_ops`:** Replace per-query `scipy.special.betainc` evaluation over `~1.04M` positive cosines ([search.py#L384](../../yaw/retrieval/search.py#L384)) and per-query LUT rebuilds by precomputing `build_beta_nats_lut(idx.d_eff)` once inside `build_retrieval_index`, then evaluating both `sem_n` and tangent edge logits via the cached `16,384`-bin piecewise-linear LUT (`atol < 1e-6`, eliminating Cephes `betainc` overhead).
2. **L1-Blocked, Zero-Allocation, Multithreaded `rabitq_dot_lut` ([rabitq.py#L111-L127](../../yaw/retrieval/rabitq.py#L111-L127)):** Replace `lut[row_idx, codes[:active_bytes, s:e]].sum(axis=0)` (which allocates `~768 MiB` of `(96, 4096) float32` gather temporaries per query on 1 thread) with sequential byte-by-byte in-place accumulation into an L1-resident block buffer (`for b in range(active_bytes): acc_blk += lut[b, codes[b, s:e]]`, or `int16`-quantized LUTs with one final float scale) sharded across `ThreadPoolExecutor` slices (NumPy releases the GIL) to saturate multi-channel DRAM bandwidth. As an optional zero-sidecar next gear operating over the exact same SQLite `codes_blob`, a compact AVX2/NEON `vpshufb` 4-bit nibble FastScan kernel achieves SIMD throughput with no external index sidecar.
3. **Vectorized Lexical Accumulation & `float32` `all_elig` Fast Path ([search.py#L384-L406](../../yaw/retrieval/search.py#L384-L406)):** Replace Python `for p in pts: lex_n[p] += idf_w` loops (up to `max_df = n_eff // 2`) with vectorized `np.add.at` / `np.bincount`, keep full-corpus `sem_n`/`ev`/`ex` intermediates in `float32`, and skip redundant `np.where(eligible, ...)` mask allocations when `all_elig` is `True`.
4. **Optional 2-Stage Orthogonal-Hadamard Byte-Prefix Screen (Ablation-Gated):** Because the 3-round orthogonal rotator spreads vector energy uniformly across all `96` bytes, score a `24–32` byte prefix first and evaluate the remaining `64–72` bytes only on chunks clearing a conservative concentration bound (chunks with negative/near-zero cosine have `sem_n == 0`), cutting DRAM reads `~3×` with zero training, zero centroids, and zero extra storage — promoted only if ablation confirms exact `M_FINAL_1B` recall parity.

### 2.6 Read-Time `RetrievalIndex` Heap, Streaming Fingerprints & Pipeline Flush Budget

Closing three additional `N = 2.08M` `< 2 GiB` bottlenecks identified in [yaw/retrieval/index.py](../../yaw/retrieval/index.py), [yaw/retrieval/db.py](../../yaw/retrieval/db.py), and [yaw/pipeline/targets.py](../../yaw/pipeline/targets.py):

1. **Read-Time Streaming `compute_db_fingerprints` ([index.py#L27](../../yaw/retrieval/index.py#L27), [db.py](../../yaw/retrieval/db.py)):** `_fetch_index_rows` invokes `compute_db_fingerprints(conn)` on every `build_retrieval_index` load, which currently `.fetchall()`s all `N` `embedding_f16` blobs (`~3.2 GiB` at `N = 2.08M`). Switch `compute_db_fingerprints` itself to `cursor.fetchmany(16_384)` while discarding raw `embedding_f16` bytes per batch so read-time index load matches Pass 1's bounded RAM profile.
2. **Columnar `RetrievalIndex` Resident Heap (`~700–900 MiB` saved, [index.py#L95](../../yaw/retrieval/index.py#L95), [index.py#L124-L135](../../yaw/retrieval/index.py#L124-L135)):** At `N = 2.08M`, `pointers: tuple[ChunkPointer, ...]` (`~550–700 MiB` of slotted objects + `2.08M` 64-char `source_hash` and `title` strings), `id_to_pos: dict[int, int]` (`~150–200 MiB`), `chunk_ids: tuple[int, ...]` (`~75 MiB`), and the transient `191 MiB` `codes.copy()` allocation at [index.py#L95](../../yaw/retrieval/index.py#L95) consume `~0.9–1.1 GiB` of Python heap on top of `codes`, `CitationGraph`, and `DiffusionOperators`. Replace them with compact columnar NumPy arrays (`chunk_ids: int64[N]` sorted + `np.searchsorted`, `int32[N]` `start_line`/`end_line`/`char_start`/`char_end`/`ast_island_start`/`ast_island_end`, existing `path_idx: uint32[N]` + `distinct_paths`), eliminate the transient `codes.copy()` peak via zero-copy `np.frombuffer` / owned buffer view, and fetch `source_hash`/`title` from SQLite by `chunk_id` PK only for hydrated `top_k` hits (and `<= 3` `next` slip labels or `doc_titles` fallback) inside the active read-only snapshot transaction.
3. **Incremental `yaw/pipeline/targets.py` SQLite Flush Verification:** Explicitly verify during `P8-1` / `P8-4` that CocoIndex's per-file target mutations in [yaw/pipeline/targets.py](../../yaw/pipeline/targets.py) flush incrementally to SQLite per batch/file rather than staging `2.08M` chunk embeddings in RAM before commit.

---

## 3. Verification & Checkpoints (`P8-0`..`P8-4`)

| Checkpoint | Scope | Required Invariants & Acceptance Gate |
| --- | --- | --- |
| `P8-0` | `rabitqlib>=0.9.0` wheel promotion + streaming FastScan benchmark | Add `"rabitqlib>=0.9.0"` to `pyproject.toml` + `Rule 12` `"retrieval"` allowlist; verify incremental `IvfIndex.add` / `SymqgIndex.add` RSS (`< 2 GiB` at scaled batching), C++ SIMD `.search` throughput, and recall parity as a top-$M$ dense seed front-end on `dev` slice vs SQLite `M_FINAL_1B` + `§2.5`. |
| `P8-1` | `compute_rabitq_streaming`, streaming `compute_db_fingerprints`, columnar `RetrievalIndex` + `§2.5`/`§2.6` (`yaw/retrieval/`) | Bit-identical `vec_sha256`, `source_sha256`, `codes_blob`, `mean_blob` (`atol <= 1e-6`), `ip_norm_blob` (`atol <= 1e-6`), and `d_eff_shannon` (`atol <= 1e-6`) vs non-streaming reference across `N in {0, 1, 64, 2048, 2500}` and `B` boundary splits; streaming `compute_db_fingerprints` (`fetchmany`), columnar `RetrievalIndex` + zero-copy `codes` load (`~700–900 MiB` heap cut), cached Beta LUT, L1-blocked multithreaded `rabitq_dot_lut`, and vectorized `lex_n` + `float32` `all_elig` fast path preserve `SearchResult` parity (`atol <= 1e-6`; optional 2-stage byte-prefix screen stays strictly ablation-gated); `tracemalloc` peak `< 2 GiB` (`~302 MiB` RaBitQ kernel projected at `2.08M`); fail-fast on non-finite / bad-dim rows. |
| `P8-2` | `hydrate_doc_chunks_iter` + 2-pass `build_citation_graph` + 64-way NumPy radix PMI | Exact CSR + metadata parity (`fi`, `fx`, `ri`, `rx`, `dc_*`, `pmi_*`, `cpmi_*`, `pmi_terms`, `prop_nouns`, `doc_titles`) vs current `build_citation_graph` on multi-doc, CJK, parenthetical-title, wiki-prefix, and `uint32` overflow-boundary (`w_df_a * w_df_b > 2^32`) fixtures; `0` retained temp files after success or error; `tracemalloc` peak `< 2 GiB`. |
| `P8-3` | Chunked `B = 65_536` DPR scoring (`scripts/benchmark.py`) + `SQLITE_MAX_LENGTH` guard | Bit-identical top-`pool_k` chunk IDs/scores (`atol <= 1e-6`) vs `_load_normalized_dpr_embeddings` across multi-block (`N > B`) boundaries; pre-flight `> 512 MiB` guard unit-tested. |
## 4. Implementation Checkpoints (`P8-1`–`P8-3`, Uncommitted on `dev`)

- **`P8-1` (Streaming RaBitQ, Fingerprints, Columnar `RetrievalIndex` & LUT Fast Path):** Replaced `.fetchall()` tuple retention with streaming `compute_db_fingerprints`, 2-pass `compute_rabitq_streaming` (`B = 16_384`, exact Gram `eigvalsh` `d_eff`), columnar `RetrievalIndex` (`O(log N)` `pos_of` binary search + zero-copy read-only `codes` view + on-demand `fetch_chunk_pointers` / `fetch_chunk_titles`), `16,384`-bin `eval_pos_beta_nats_lut` (`sem_beta_lut`), L1-blocked (`block = 8192`) zero-2D-allocation `rabitq_dot_lut`, vectorized lexical accumulation, and `all_elig` fast path.
- **`P8-2` (2-Pass Streaming `build_citation_graph` & `512 MiB` BLOB Guard):** Replaced full-corpus `ct` + `bg_post` dicts with 2-pass `hydrate_doc_chunks_iter` (`< 1 MiB` active file text), 64-way `256 KiB`-buffered binary spill inside `tempfile.TemporaryDirectory`, `int64` vectorized PMI support/lift bounds (preventing `uint32` `w_df_a * w_df_b > 2^32` overflow), stable `argsort` `cpmi_*`, Pass-2 COO `np.lexsort` (`fi/fx/ri/rx` parity under interleaved chunk-doc IDs), and `validate_sqlite_blob_size` (`512 MiB` ceiling) wired into `reconcile_index_tables`.
- **`P8-3` (Chunked `B = 65_536` DPR Scoring):** Replaced `_load_normalized_dpr_embeddings` in [scripts/benchmark.py](../../scripts/benchmark.py) with single-pass `_score_dpr_batched` (`batch_size = 65_536`, `query_tile = 256`, deterministic `(score DESC, pos ASC)` tie-breaking).
- **Synthetic `N = 2,083,651, D = 768` Latency & RSS Probes (`2026-11-26`):**
  - `old_4096` (`lut[row_idx, codes[:, s:e]].sum(axis=0)`): **`1,017.9 ms`** p50 (`908.4 ms` min).
  - L1-blocked `1T_idx2d_8k` (`buf += lut[b, codes[b, s:e]]`, `block = 8192`): **`250.8 ms`** p50 (`250.1 ms` min, RSS `264.9 -> 296.9 MiB`, `4.06×` speedup); `eval_pos_beta_nats_lut` **`46.1 ms`** p50 (`total = 307.3 ms` p50). Empirically selected over `np.take(..., out=tmp_view); np.add(..., out=buf)` (`425.5 ms` p50, `+69.7%` slower from double Python->C ufunc dispatch), `lut_rows[b].take` (`785.1 ms` p50), and `4T`/`8T` `ThreadPoolExecutor` (`236.9–408.8 ms` p50, GIL-bound on Python indexing). Exceeds `150 ms/query` target (`P8-0` `rabitqlib` C++ FastScan vs `~251 ms` pure-NumPy baseline decision open ahead of `P8-4`).
- **Verified Quality Gates & Audit (`2026-11-26`):** `uv run --locked ruff format` (`74 files left unchanged`), `uv run --locked ruff check --fix` (`All checks passed!`), `uv run --locked ty check` (`All checks passed!`), `uv run --locked pytest -o addopts=""` (**`465 passed in 214.44s`**), `git diff --check` (exit `0`), and unguided Flash `critic` **R5** (`04064ab7-bacf-4cb6-909e-efbc1d1c6b19`, independently verified `465 passed in 215.05s`) -> **`FINDINGS: ZERO`**.
- **Explicit Non-Claims:** `pyproject.toml` retains `0` `rabitqlib` dependency additions; `P8-4` full `512k`-doc ERB indexing & `5,755`-query `bench` shootout have not been run.
