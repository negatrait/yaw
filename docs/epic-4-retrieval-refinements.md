# Epic 4: Post-`U6` Retrieval Refinements (`yaw/retrieval/` & Sub-Span Indexing)

Status: promoted to production (`2026-11-26` on branch `exp/epic4-retrieval-lift`): sealed-Holdout-verified **`M_EPIC4_KEFF` (`L4f + L4c + Keff`)** (`PoolR@5 = 0.8044`, `+1.68 pp` vs `M0_BASE`, `p_holm = 0.0004`) ported cleanly into `yaw/`; `E3-P8` streaming scale and Lazy OWL/SKOS Librarian next.

| Relation | Links |
| --- | --- |
| Governed by | [FOUNDATIONAL.md](../FOUNDATIONAL.md), [AGENTS.md](../AGENTS.md) |
| Rules | [retrieval.md](../.agents/rules/retrieval.md): `yaw/retrieval/**/*.py`; [pipeline.md](../.agents/rules/pipeline.md): `yaw/pipeline/**/*.py`; [docs.md](../.agents/rules/docs.md): `docs/**/*.md` |
| Owns code | None (isolated discovery on `exp/epic4-retrieval-lift`; promoted retrieval changes land under [native-cocoindex-graph.md](native-cocoindex-graph.md)) |
| Peers | [epic-3-performance.md](epic-3-performance.md): U6 baseline and deferred `E3-P8` streaming scale / multi-domain GEPA sequenced after Epic 4; [native-cocoindex-graph.md](native-cocoindex-graph.md): target `yaw/retrieval/**/*.py` kernel for promoted Mechanisms 2–3 and late `<f2>` rescoring |
| References | [arxiv-2502.14802v1-hipporag2.md](arxiv-2502.14802v1-hipporag2.md), [model-evaluation.md](model-evaluation.md) |
| Supersedes / superseded by | None (reordered ahead of `E3-P8` per `2026-11-25` decision below) |
| Records | [evaluation.md](evaluation.md), [evaluation-graph-storage.md](evaluation-graph-storage.md), [mdl-dag-experiment-report.md](reviews/mdl-dag-experiment-report.md), [epic-3-librarian-wiki-sprint.md](reviews/epic-3-librarian-wiki-sprint.md), [epic-3-streaming-scale-plan.md](reviews/epic-3-streaming-scale-plan.md), [epic-4-retrieval-trials.md](reviews/epic-4-retrieval-trials.md) |

---

## 1. Entry Gate & Two-Slice Zero-Leakage Protocol

- **Roadmap Sequencing (`2026-11-25`):** `U6` compiled `[0, 25)` parity evaluation (`outputs/benchmarks/paper_parity_gate.json`) exposed a retrieval ranking gap on `nq` (`R@5 = 0.6051` despite `R@10 = 0.9619 / R@20 = 1.0000`) and full-corpus `popqa`. Epic 4 runs **ahead of** `E3-P8` ([epic-3-streaming-scale-plan.md](reviews/epic-3-streaming-scale-plan.md)) and multi-domain QA/Librarian GEPA so streaming scale targets the final retrieval schema once.
- **Zero-Leakage Trial Splits:**
  - **Untouched Parity Anchor:** `[0, 25)` stays untouched during all discovery and factorial selection (`[0, 10)` remains strictly never-tuned).
  - **`Dev` Discovery Split (`[25, 325)` + `enterprise_rag_bench_dev`):** `300` queries/dataset across `{nq, popqa, musique, 2wikimultihopqa, hotpotqa}` plus scorable `enterprise_rag_bench_dev` queries (`901`-doc prepared slice). Solo levers (`L1`–`L6`) and compact winning combinations run here.
  - **Sealed `Holdout` Split (`[325, 625)`):** `300` untouched queries/dataset across the `5` HippoRAG datasets (`1,500` total) + `musique[325:625)` bridge-masked reject `AUROC` (`0` leaks) + `20`-draw `B5-S` control + `Holm`-adjusted `95%` paired bootstrap. Run **once** on the frozen candidate (`M_EPIC4`) prior to promoting to `dev`.
- **Simplicity & Constraint Guard:** Zero scalar retrieval hyperparameters (`P0`) across Waves 1–3 (`L1`–`L5`), and zero external cross-encoder/reranker models beyond `embeddinggemma-2` (`L6` uses `embeddinggemma-2` only if Waves 1–3 leave a material gap).

## 2. Closed / Rejected — Mechanism 1 (Query-Bit Residual Set Cover & `M1C_QWEIGHTED_DPP`)

- **Permanently rejected** on mathematical and empirical grounds:
  - The `3`-round Walsh-Hadamard rotation in `yaw/retrieval/rabitq.py` delocalizes semantic facets uniformly across all `768` rotated coordinates, yielding isotropic `|q_rot_j|` weights rather than facet-aligned axes.
  - At cosine `c = 0.60`, bit agreement is `~70.5%` across candidates, leaving query-weighted residual bit cover without separable facet signal.
  - `EVAL-3c` already falsified query-weighted bit residuals (`E1B_RESIDUAL_COV`: `-6.01 pp`; `E2A`/`E2B`: `-4.67 / -6.00 pp`), recorded in [mdl-dag-experiment-report.md](reviews/mdl-dag-experiment-report.md).
  - Neither `M1C_QWEIGHTED_DPP` nor bit-residual set cover enters implementation or re-ablation.

## 2.5 RaBitQ 1-Bit vs `<f2>` `float16` Geometric Domain Boundary

1-bit RaBitQ sign codes and `<f2>` `float16` embeddings satisfy different geometries and are **not** interchangeable across pipeline stages:

- **1-Bit RaBitQ (`yaw/retrieval/rabitq.py` `codes`) owns:**
  1. $O(N)$ global corpus cosine scanning (byte-LUT inner product in RAM).
  2. Coherent graph-edge tangent steering when paired with 1-bit `doc_codes` / `edge_c_ud` (`cos(pi * H(u, d) / D)`), keeping `(c_qu, c_qd, c_ud)` in one consistent spherical estimator.
  3. Convex Sheppard near-clone kernel $\mathbb{E}[\langle \bar{x}_i, \bar{x}_j \rangle] = \frac{2}{\pi}\arcsin(c_{ij})$ (verified empirically on all 6 `Dev` corpora: residual `+0.001..+0.005 ± 0.027`), which softens moderate topical similarity while penalizing near-duplicates.
- **Exact `<f2>` `float16` (`chunks.embedding_f16`) owns:**
  1. Late-stage closed-pool pointwise scoring (never half-spliced into `all_q_cos` alongside noisy un-rescored 1-bit tails).
  2. Exact closed-pool subspace / orthogonal projections: local centroid $\mu_P$, Rayleigh cone concentration $R_P = \|\mu_P\|$, local effective dimension $d_{\text{pool}}$, and incremental QR conditional query residuals $(I - P_S)\hat{q}$, which 1-bit quantization noise ($\sigma_{\text{RQ}} \approx 0.027$) destroys.
  3. Coherent all-`<f2>` citation edge cosines `(c_qu, c_qd, c_ud)` when both chunk and doc representations use exact `<f2>` vectors.
- **Zero-Hyperparameter Two-Space Crossover (`ΔI(i, j)`):** Comparing $I_{\text{1bit}}(k_{ij}; D) = D(\ln 2 - H_b(\tfrac{1 - k_{ij}}{2}))$ against $I_{\text{dense}}(c_{ij}; d_{\text{eff}}) = -\tfrac{d_{\text{eff}} - 2}{2}\ln(1 - c_{ij}^2)$ derives the exact near-clone saturation boundary $c^\star(D, d_{\text{eff}})$ directly from corpus dimensions (`0` scalar thresholds).

## 3. Lever Catalog (`L1`–`L6`, One-by-One Solo Trials)

All Wave 1–3 levers execute solo against `M_FINAL_1B` (`M0_BASE`) in isolated trial runner state before any combination or production cutover:

- **`L1` — Exact `<f2>` `float16` Late Rescoring (`yaw/retrieval/search.py`, Wave 1, zero extra RAM):**
  - `L1a_F16_PRE_{256,512}`: Batch `fetch_point_vectors` (`WHERE chunk_id IN (...)`) over the union of top-`M` (`256` or `512`) 1-bit RaBitQ hits + FTS5 anchor hits + title-ref hits, replacing `all_q_cos[cand]` with exact `<f2>` unit cosines before `sem_n`, tangent steering, and diffusion.
  - `L1b_F16_DPP_GRAM`: Compute the `m_pool × m_pool` DPP Gram matrix from `<f2>` unit vectors instead of 1-bit signs.
  - `L1c_F16_POST`: Control isolating post-diffusion `<f2>` cosine rescoring vs pre-diffusion `L1a`.
- **`L2` — Multi-Gold Single-Hop DPP, Two-Space Geometry & Hop Weighting (`yaw/retrieval/search.py`, Waves 1–2):**
  - `L2a_NO_DPP`: Direct audit removing greedy DPP (`NQ` `avg_gold=3.54`, `PopQA` `2.00`, multi-hop).
  - `L2b_ORTHO_DPP`: Query-orthogonal partial-correlation DPP over normalized residuals `v_perp = v - (q·v)q` (`G_perp = V_perp @ V_perp.T`), penalizing duplicate filler without evicting distinct gold passages aligned with `q`.
  - `L2c_BMA_HOP`: Replace forced `0.5^{h+1}` hop inflation (`raw / s`) with marginal-likelihood hop BMA weights proportional to `0.5^{h+1} * (Z_h / Z_0)` using already-computed hop partition mass `Z_h = sum(step_h * l_vec)`.
  - `L2d_INFO_CROSSOVER_DPP`: Two-space Shannon crossover greedy selection over the closed distinct pool: apply quadratic diversity repulsion `(1 - C_ij^2)` strictly on pairs above the corpus crossover `I_dense(C_ij; d_eff) > I_1bit(K_ij; D)`, preserving distinct corroborating evidence below `c*(D, d_eff)`.
  - `L2e_POOL_CORROB`: Closed-pool `<f2>` `Beta(d_pool)` corroboration attraction over pool-centered unit vectors `V_til = norm(V - mu_P)`, adding `Beta(ctil_1j; d_pool) / t_path` to `log(post)`.
  - `L2f_COND_DELTA_QR`: Incremental QR `<f2>` conditional mutual information delta `(I(q; j | S) - I(q; j)) / t_path` added to `log(post)`, avoiding double-counting marginal dense similarity already captured in graph diffusion mass.
- **`L3` — Lexical & Hybrid Calibration (`yaw/retrieval/{lexical,search}.py`, Waves 1–2):**
  - `L3a_TITLE_BODY_BM25`: Separate `chunk_fts(title, body)` title vs body IDF + SQLite `bm25(chunk_fts)` / length-normalized TF surprisal vs binary presence.
  - `L3b_DEDUP_ANCHORS`: Non-overlapping max-span anchor cover preventing multi-word entity double/quadruple counting across unigrams, PMI bigrams, and title refs.
  - `L3c_CALIBRATED_FUSION`: Exact order-statistic / Stouffer calibrated fusion between dense spherical cosines and lexical surprisal.
  - `L3d_RARE_LEX_CALIB`: Separate title-ref surprisal temperature (`1 / sqrt(max(1, |q_trefs|))`) from `d_eff`-coupled `t_path` used for correlated dense/anchor evidence.
- **`L4` — Mechanism 2: Graph & Diffusion Precision (`yaw/retrieval/{graph,search}.py`, Waves 2–2b):**
  - `L4a_SENT_PMI`: Sentence-scoped PMI bigrams (`_SENT_SPLIT_RE`), blocking cross-sentence false co-occurrence bridges.
  - `L4b_EXACT_EDGE_COHERENT`: Coherent all-`<f2>` tangent steering (`all_q_cos` and citation `edge_c_ud` both exact `<f2>` cosines against `<f2>` doc centroids) paired with 1-bit DPP.
  - `L4c_HOP_RELAX`: Depth-tempered hop likelihood `l_vec ** (1 / (h + 1))` at hop `h >= 1` while preserving geometric restart (`0.5^{h+1}`).
  - `L4d_PER_HOP_QR_STEER`: Per-hop `<f2>` frontier QR deflation (`q^(h) ⊥ B_{h-1}`) broadcast via 1-bit RaBitQ residual likelihood `c_res^(h) = ||q_res^(h)|| * <q_res_hat^(h), v_hat>` (`h = 1..3`, reused for `h > 3`).
  - `L4e_PER_HOP_QR_RELAX`: Depth-tempered per-hop QR residual likelihood `l_step ** (1 / (h + 1))` combining `L4c` bridge survival with per-hop residual directionality.
  - `L4f_PER_HOP_FRONTIER_SHARPEN`: Pre-walk `<f2>` Hop-0 frontier sharpening (exact `<f2>` query cosines + `Beta(d_pool)` corroboration renormalized strictly within top-`m_law` frontier mass before `apply_citation_step`).
  - `L4g_PER_HOP_TANGENT_QR`: Hop-1 QR residual tangent edge re-steering (`apply_tangent_steer_ops` re-evaluated once on Hop-1 residual cosine field `res_cos_1` + depth-tempered residual likelihood for `h >= 1`).
  - `L4h_PER_HOP_QR_MAX_RELAX`: Union Hop-0 + per-hop orthogonal residual nats `max(sem_n, res_sem)` with depth-tempered `1/(h+1)` hop relaxation, protecting single-hop `nq`/`erb` while lifting multi-hop/entity bridges.
  - **`C1`–`C7` Factorial (`Dev`):** Orthogonal winner combinations across `{L4c, L4f, L3d, L1a_256, L2e}` tested ahead of gated `L6` and sealed `Holdout`.
- **`L5` — Mechanism 3: Sub-Span Representation & Vectorized MaxP (`yaw/pipeline/flow.py`, `yaw/retrieval/`, Wave 3):**
  - `L5a_SUBSPAN_MAXSIM`: Title-propagated 1-bit sentence/sub-span codes paired with parent `MaxSim` aggregation for multi-fact passages (`NQ`/`PopQA`/`ERB`).
  - `L5b_ADJ_WINDOW`: `±1` adjacent-chunk fallback on headingless `.txt` prose where AST islands default to `(sl, el)`.
  - `L5c_VEC_MAXP`: Vectorized NumPy per-doc MaxP replacing Python loop overhead in `_select_ranked_positions` with bit-identical tie-breaking.
- **`L6` — Gated `embeddinggemma-2` Sentence `MaxSim` (Wave 3, strictly gated, zero external rerankers):**
  - `L6a_C1_SENT_MAXSIM_EXACT`: Exact `<f2>` sentence-level `MaxSim` over closed `C1_L4c_L4f` top-`m_cand` candidates, adding length-calibrated Bonferroni lift `max(0, I_sent - ln(L) - I_chunk) / t_path` (`embeddinggemma-2` only).
  - `L6b_C1_SENT_MAXSIM_1BIT`: 1-bit RaBitQ SoA quantized sentence codes (`rabitq_dot_lut`), simulating pre-indexed `L5a_SUBSPAN_MAXSIM` storage.
  - `L6c_C1_SENT_MAXSIM_L2e`: Exact `<f2>` sentence `MaxSim` followed by `L2e_POOL_CORROB` (`Beta(d_pool)` corroboration over winning sentence vectors).
  - `L6d_MASS_CONS_EXACT`, `L6e_MASS_CONS_1BIT`, `L6f_MASS_CONS_EXACT_L2e`: Mass-conserving Hop-0 replacement (`diff_part + 0.5 * a0_sent`, preserving `sum(a0_sent) == sum(a0[cand])`) paired with exact `<f2>`, 1-bit RaBitQ, and winning-sentence `L2e` corroboration.

## 4. Decisions

- `2026-11-26` (Promote **`M_EPIC4_KEFF` (`L4f + L4c + Keff`)** into `yaw/`): After Wave 4–4c and apples-to-apples sealed `[325, 625)` Holdout showdown (`n = 1,500`, `10,000`-resample paired bootstrap in [epic-4-retrieval-trials.md](reviews/epic-4-retrieval-trials.md)), **`M_EPIC4_KEFF`** (`PoolR@5 = 0.8044`, `+1.68 pp` vs `M0_BASE` `p_holm = 0.0004`, positive on `5/5` datasets, `p50/p95 = 49.8/88.4 ms`, `musique` bridge-masked reject `AUROC = 0.7979` with `0` leaks, `0` schema changes) defeated or matched every alternative including index-time CSR `edge_sent_mask` `M_EPIC4_L10a_SP` (`0.8045`, `+0.01 pp`, `p = 1.0000`, `+26.9 ms` slower). Promoted into `yaw/retrieval/`, `yaw/runtime.py`, `yaw/qa.py`, and `scripts/benchmark.py`; `E3-P8` `< 2 GiB` streaming scale and the Lazy OWL/SKOS Librarian come next.
- `2026-11-25` (Pre-`E3-P8` Reordering, `L1`–`L6` Trial Plan, `b=16, c=4` Default & Zero External Reranker): Flip post-`U6` sequence to run **Epic 4 → `E3-P8` → Multi-domain QA/Librarian GEPA & `bench`**, add Levers `L1`–`L6` (including exact `<f2>` late rescoring, query-orthogonal DPP / marginal-likelihood hop BMA, lexical calibration, Mechanisms 2–3, and strictly `embeddinggemma-2`-only `L6` if needed), lock substantial zero-leakage splits (`[0, 25)` untouched, `Dev = [25, 325)` + `enterprise_rag_bench_dev`, `Holdout = [325, 625)`), bump default `embed_batch_size = 16` / `embed_max_in_flight = 4` (`96.44 chunks/s`, `0` errors in `G6-B`), and execute trials on branch `exp/epic4-retrieval-lift` recorded in [epic-4-retrieval-trials.md](reviews/epic-4-retrieval-trials.md).
- `2026-11-25`: User decided to skip Mechanism 1 permanently, proceed directly from `U5` (`wiki_root`, `4+4` MCP, `C901 <= 15`) -> `U6` (`GEPA` compilation + `5,755`-query `bench` evaluation), and gate Mechanisms 2 and 3 strictly on post-`U6` empirical residual failures.
