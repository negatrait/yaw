# YAW Architectural Review & Superspace Research Backlog

| Relation | Links |
| --- | --- |
| Owns code | None |
| Rules | [FOUNDATIONAL.md](../FOUNDATIONAL.md), [AGENTS.md](../AGENTS.md) |
| Peers | [retrieval-math.md](retrieval-math.md), [roadmap.md](roadmap.md) |

This canonical backlog records verified architectural findings from code audits of YAW's retrieval recall path alongside tracked post-hoc engineering and visualization improvements so nothing is lost across sessions or optimization phases.

---

## 1. Historical `HRSS-BF` Audit Catalog (`30` Findings — Superseded / Reconciled under Champion B Sprint `P7`)

Read-only audit of the prior `HRSS-BF` kernel (`yaw/retrieval/*.py`, including the now-retired `forest.py`, `apply_hilbert_steer_ops`, `transport_superspace_matrix`, and `_combine_ray_fields`). Under **Champion B** (Section 15 of [roadmap.md](roadmap.md)), Stage II/III `AG(3,2)` forests, multi-ray `psi_acc` collapses, and `INV_E` cliffs were **retired and deleted** (`[RETIRED / RESOLVED — Champion B Sprint P7]`), leaving only the low-level geometry/operator/lexical items below (`#1`, `#3`, `#6–#11`, `#29–#30`) relevant to future geometric work.

### Priority Matrix of Retired vs. Retained Architectural Items

| Priority | Location | Collapsed Structure | Status under Champion B (`Sprint P7`) |
| :--- | :--- | :--- | :--- |
| **1 (`HIGH`)** | Retired `forest.py` (`g_b`, `q_b`) | 5 channels x 8 Walsh blocks | **`[RETIRED / RESOLVED — Champion B Sprint P7]`** (`forest.py` deleted after `P5` + `H1/H2` falsification) |
| **2 (`HIGH`)** | Retired `search.py` (`psi_acc`, `_combine_ray_fields`) | `(N, 1 + R_q + T_q)` wavepacket & binary `INV_E` cliff | **`[RETIRED / RESOLVED — Champion B Sprint P7]`** (replaced by `L4c` Noisy-OR + `D1` `q_perp` + `E1e`) |
| **3 (`HIGH`)** | `yaw/retrieval/diffusion.py` (`apply_tangent_steer_ops`) | Multi-ray steered citation transport | **`[DONE — P3a_cqd_probed]`** (probed-support `c_qd`, signed Beta-tail LUTs on $T_u\mathbb{S}^{D-1}$) |
| **4 (`HIGH`)** | Retired `forest.py` (`ddk`, `ul_t`) | Continuous conductance `ak_sub` | **`[RETIRED / RESOLVED — Champion B Sprint P7]`** (`P6` skipped; `forest.py` deleted) |
| **5 (`HIGH`)** | Retired `forest.py` / `search.py` (`m_tree`) | Pre-forest truncation `superspace_pool` & scalar root | **`[RETIRED / RESOLVED — Champion B Sprint P7]`** (replaced by `distinct_pool` + `D1`/`H_hyper` + `E1e`) |
| **6 (`HIGH`)** | `yaw/retrieval/lexical.py` (`accumulate_lexical_nats`), `search.py` (`e_sup_0`) | `(N, |A|)` anchor incidence matrix | Partially mitigated by `F1a` conditional excess-IDF spans (`lex_n` isolated from `D1`/`E1e` `base_lex_feats`); orthogonal IDF-Gram lexical subspace remains open |
| **7 (`HIGH`)** | Retired `forest.py`, `ranking.py` | Forest NNLS weights vs 1D `sup_field_norm` | **`[RETIRED / RESOLVED — Champion B Sprint P7]`** (`E1e` scores directly on calibrated nats + $\ln p_{\text{diff}}$ + `a_hyper / t_path`) |

### Detailed Catalog by Module

#### A. Geometry & Coarse IVF (`yaw/retrieval/geometry.py`, `yaw/retrieval/ivf.py`)

1. **`parametric_null_nats_vec` / `hilbert_proj_nats` (`yaw/retrieval/geometry.py`)** — *Resolved in Champion B (`eval_pos_beta_nats_lut` / `eval_signed_beta_nats_lut`)*; anisotropic covariance discounting remains open (see §2).
2. **`compute_shannon_d_eff_from_gram` (`yaw/retrieval/geometry.py`)** — *Scalar isotropic spectrum*; top-$k$ anisotropic spectral projectors rejected in Track A Gate A1 ([benchmarks.md](benchmarks.md)) because topic-hub spikes carry entity prior signal on `popqa`.
3. **`ivf_query_cosines`, `ivf_query_cosines_batch`, `_map_ivf_hits` (`yaw/retrieval/ivf.py`)** — *4-bit quantization & zero-fill*: `P3a_cqd_probed` prevents unprobed `0.0` dilution in `c_qd`, while exact `<f2>` hydration upgrades `H0a64` frontiers, `D1` rays, and `E1e` pools.

#### B. Graph Operators & Steered Diffusion (`yaw/retrieval/diffusion.py`, `operators.py`, `graph.py`)

4. **[DONE — Sprint `P3a` + Champion B] `apply_tangent_steer_ops` (`yaw/retrieval/diffusion.py`)** — *IVF zero-fill dilution fixed (`P3a_cqd_probed`) and rational tangent weights replaced by exact signed Beta-tail LUTs (`eval_signed_beta_nats_lut` in `d_eff - 1`) with `grouped_softmax`.*
5. **`[RETIRED / RESOLVED — Champion B Sprint P7]` `transport_superspace_matrix` & `apply_superspace_step`** — *Multi-ray matrix diffusion replaced by `diffuse_citation` + `L4c` `_apply_title_ref_noisy_or`.*
6. **`_compute_edge_cosines` (`yaw/retrieval/operators.py`)** — *Scalar centroid `doc_mu`*: compact `(nd, D)` per-doc vectors remain unmaterialized (`P3a_cqd_exact_mu` added `5.20–35.81 MB` RAM and regressed `wiki30`).
7. **`build_diffusion_operators` & `_build_citation_edge_buffers` (`yaw/retrieval/operators.py`)** — *Uniform modality averaging `inv_m` across forward/reverse/PMI and uniform `1 / doc_sz` in `d_own`*.
8. **`_stream_doc_citation_targets` (`yaw/retrieval/graph.py`)** — *Document-level forward citation granularity*.

#### C. Lexical Search & Stage I–III Pool Selection (`yaw/retrieval/lexical.py`, `yaw/retrieval/search.py`)

9. **`accumulate_lexical_nats` (`yaw/retrieval/lexical.py`)** — *Additive `lex_n`*: `F1a` adjacent phrases + `NEAR/8` excess-IDF spans stay isolated from `D1`/`E1e` `base_lex_feats`, while `E1e` tracks uncovered `base_lex_feats` via exact `uint64` bitmasks; morphological/variant IDF-Gram orthogonalization remains open.
10. **Stage I Monoculture Seed Selection (`yaw/retrieval/search.py`)** — *Partially resolved by `P2c` multi-facet max-pool and `H0a64` centered-frontier corroboration*.
11. **`_backfill_lex_cosines` (`yaw/retrieval/search.py`)** — *1D `lex_n` ordering for top `max(32, 2 * ceil(sqrt(n_eff)))` unprobed `<f2>` upgrades*.
12. **`[RETIRED / RESOLVED — Champion B Sprint P7]` `_build_h1b_psi_glob` (`yaw/retrieval/search.py`)** — *Replaced by `H0a64` `_sharpen_hop0_frontier` (`<= 64` centered `<f2>` frontier seeds in `compute_shannon_d_eff(v_til)`).*
13. **`[RETIRED / RESOLVED — Champion B Sprint P7]` `_build_ray_pursuit_seeds` (`yaw/retrieval/search.py`)** — *Replaced by `D1` `_augment_pool_with_step1_residual` (`tv_scale`-modulated orthogonal `q_perp`).*
14. **`[RETIRED / RESOLVED — Champion B Sprint P7]` `_build_single_ray`, `_build_rays_and_gates`, `_build_tref_packets`, `_build_gate_base`** — *Replaced by `P2c` `score_rays` + `L4c` `_apply_title_ref_noisy_or`.*
15. **`[RETIRED / RESOLVED — Champion B Sprint P7]` `_combine_ray_fields` (`INV_E` cliff)** — *Deleted in Champion B.*
16. **`[RETIRED / RESOLVED — Champion B Sprint P7]` `_compute_comb_rank_field` & `_wiki_bridge_targets`** — *Deleted in Champion B (`wiki:` relays directly through `diffuse_citation` + `L4c`).*
17. **`_accumulate_hyper_edges` & `_extract_dynamic_hyperedges` (`yaw/retrieval/search.py`)** — *Non-evicting `_apply_hyper_pool_boost` + `a_hyper / t_path` feed `E1e` directly.*
18. **`[RETIRED / RESOLVED — Champion B Sprint P7]` `_build_superspace_pool` & `_append_uncovered_ray_pool`** — *Replaced by `distinct_pool`, `D1`, and non-evicting `H_hyper`.*

#### D. Retired `forest.py` & Terminal Ranking (`yaw/retrieval/ranking.py`, `yaw/runtime/recall_ops.py`)

19–27. **`[RETIRED / RESOLVED — Champion B Sprint P7]` All Stage-III `yaw/retrieval/forest.py` 14-tree `AG(3,2)` Conical NNLS findings (`#19`–`#27`)** — *Deleted atomically in Champion B (`R0–R5`, `H1/H2` falsified). Replaced by `E1e` `rerank_boolean_lattice_with_telemetry` + `assemble_search_result`.*
28–29. **`assemble_search_result` (`yaw/retrieval/ranking.py`)** — *Emits `E1e` greedy selection (`top_k=None` `lat_full` up to `20`, or distinct-doc tail backfill to `top_k=K`), preserving `post` monotonicity via `min(prev_sc - 1e-9, raw_sc)` alongside `log_bf`, `coverage`, `query_gaps`, and `extract_candidate_links`.*
30. **`_hydrate_recall_result` / stale backfill (`yaw/runtime/recall_ops.py`)** — *Linear stale backfill along `res.ranked[:cap_k]` when `strict=False`.*

---

## 2. Tracked Architecture, Geometry & Hygiene Backlog

### Resolved & Falsified Pre-`P7` Milestones
- **`[RETIRED / RESOLVED — Champion B Sprint P7]` Stage 4 (`ddk`), `P1b`, `P2a`/`P2b`, `P3`, `P4`/`P4b`/`P4c`, `P5a–P5c`, `P4d`, `P4e`, `H1/H2`:** All `AG(3,2)` forest / `ddk` / Walsh-block work is archived in [roadmap.md](roadmap.md) alongside the `P4d`/`P4e` (`F1a` promoted; `S1c` superseded) and `H1/H2` falsifications (`0` `forest.py` LOC in production).
- **`[RETIRED / RESOLVED — G3]` Single-HTTP Batched Title-Facet Max-Pool (`P2c_stage1_maxpool`):** Retired in `G3` (`score_rays = [q_hat]` only).
- **`[DONE — G3]` Cellular Sheaf Explanatory Forest + Conditioned `E1e` & Reauthored Planetarium (`yaw/retrieval/sheaf_forest.py`, `docs/assets/planetarium_tangent_viz.html`):** Promoted `G3` (`AG(3,2)` 14-plane biplane over `Z_chunk` SVD, Kron-closed Pythagorean `Walk`, and `Lex` seeding `prefix_pos` into `E1e`) and rebuilt the Planetarium as a commit-stamped `G3` trace snapshot (see [README.md](../README.md)).
- **`[DONE — Sprints P1a/P1c/P1d & Step 5b]` Storage, WAL & Doc Hygiene:** SHA-NI `_chunk_emb_crc`, `CHUNK_INDEX_TABLES` two-level `coco.TargetHandler`, `yaw.db-wal = 0 B` idle checkpointing, and corrected `128-bit BLAKE2b` `fingerprint_str` wording in [roadmap.md](roadmap.md).

### Open Post-Sprint-`P7` Geometric Opportunities (`0` Speculative Prod LOC Until Gated)
1. **Continuous `<f2>` DPP / Gram-Cholesky Cover vs. 1-Bit Orthant Signs in `E1e` (`yaw/retrieval/ranking.py`):** `rerank_boolean_lattice_with_telemetry` currently reduces hydrated `<f2>` `v_pool` vectors to rotated 1-bit signs `b_pool = rotate_vectors(idx.rotator, v_pool) >= 0.0` for Bernoulli-KL semantic cover (`compute_lattice_bern_kl_nats`). Candidate next test: incremental Gram-Schmidt / pivoted Cholesky determinant gain directly on hydrated `<f2>` `v_pool` without changing disk layout, gated strictly by `paired_bootstrap_test` on `4,970` Qs and synthetic traps `T1–T12`.
2. **2-Step `DiffusionOperators` Pullback / Iterative Gram-Schmidt in `D1` (`yaw/retrieval/search.py`):** `_augment_pool_with_step1_residual` currently projects a single rank-0 orthogonal ray $q_\perp$ perpendicular to `v0` (`order[0]`). Testing a 2-step `DiffusionOperators` pullback or rank-2 iterative Gram-Schmidt residual over the leading Stage-II pair (gated by `tv_scale` and `< 2 ms` CPU overhead) could recover secondary multi-hop bridges when two distinct opening entities co-lead `a0`/`post`.
3. **Cross-Channel Covariance Discounting Across Calibrated Nat Channels (`yaw/retrieval/{geometry,search,ranking}.py`):** `sem_n`, `cor_nats`, `lex_n`/`F1a`, `log(post)`, `D1` residual, and `a_hyper` share empirical correlation (especially between semantic cosine, `H0a64` corroboration, and lexical IDF). Measuring and discounting inter-channel mutual redundancy analytically (without tuned regression weights or `popqa`/`nq` regressions) remains an open mathematical direction.
