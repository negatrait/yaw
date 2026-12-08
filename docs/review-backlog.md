# YAW Architectural Review & Superspace Research Backlog

| Relation | Links |
| --- | --- |
| Owns code | None |
| Rules | [FOUNDATIONAL.md](../FOUNDATIONAL.md), [AGENTS.md](../AGENTS.md) |
| Peers | [retrieval-math.md](retrieval-math.md), [roadmap.md](roadmap.md) |

This canonical backlog records verified architectural findings from code audits of YAW's retrieval recall path alongside tracked post-hoc engineering and visualization improvements so nothing is lost across sessions or optimization phases.

---

## 1. Superspace Dimensionality-Collapse & Scalar-Fallback Catalog (`30` Verified Findings)

Read-only audit of `yaw/retrieval/{geometry,ivf,operators,graph,lexical,diffusion,search,forest,ranking}.py` and `yaw/runtime/recall_ops.py`. YAW constructs genuinely multidimensional structures—centered $D$-dim embeddings, spectral Gram matrices, `(N, 1 + R_q + T_q)` multi-ray wavepackets, hyperedge incidences, and `5 x 8 x m_t x m_t` Walsh Gram tensors—but repeatedly collapses them into 1D scalar arrays, binary gates, or constant-replicated matrices at intermediate handoffs before terminal ranking.

### Priority Matrix of Highest-Impact Avoidable Intermediate Collapses

| Priority | Location | Collapsed Structure | Resulting Collapse |
| :--- | :--- | :--- | :--- |
| **1 (`HIGH`)** | `yaw/retrieval/forest.py:947-952` | 5 channels x 8 Walsh blocks (`g_b`, `q_b`) | Constant `[None, :, :]` broadcast of `Lex`/`Graph`/`Hyper` (`G_ib == G_oob`) + 1D convex scalar sum `(pz..ph)` — **`[FALSIFIED — Sprint P5 (0 prod LOC); base @ 4d8fbcf retained]`** |
| **2 (`HIGH`)** | `yaw/retrieval/search.py:479-519` | `(N, 1 + R_q + T_q)` wavepacket `psi_acc` | 1D L2 norm `sup_field_norm` + binary `INV_E` cliff (`gate_sem_lex`) |
| **3 (`HIGH`)** | `yaw/retrieval/diffusion.py:208-258` | Multi-ray steered citation transport | **[DONE — `P3a_cqd_probed`]** Fixed IVF zero-fill (`d_id_t @ all_q_cos / max(d_id_t @ (all_q_cos != 0), 1)`); per-ray steering falsified/deferred (`0` prod LOC) |
| **4 (`HIGH`)** | `yaw/retrieval/forest.py:938, 1147` | Continuous conductance `ak_sub` | Binary `0/1` sheaf gate `ddk = (ak_sub > 1e-4)` and `ul_t = (ak_sub <= 1e-4)` |
| **5 (`HIGH`)** | `yaw/retrieval/forest.py:790-795, 912-919`, `yaw/retrieval/search.py:620-649, 696-761` | Full candidate pool in 5-channel space | Pre-forest 1D truncation to `superspace_pool` & `m_tree` rooted at scalar `argmax(e_comb_norm)` — **`[FALSIFIED — Sprint P5b/P5c (0 prod LOC); base @ 4d8fbcf retained]`** |
| **6 (`HIGH`)** | `yaw/retrieval/lexical.py:487-492`, `yaw/retrieval/search.py:69-100, 924-928` | `(N, |A|)` anchor incidence matrix & $D$-dim `u_f0` | 1D additive scalar `lex_n` + `e_sup_0` / `e_sup_up` |
| **7 (`HIGH`)** | `yaw/retrieval/forest.py:708-711`, `yaw/retrieval/ranking.py:359-369` | Forest NNLS weights `wbn` & multi-ray `psi_acc` | `Graph` `q_gr` feeds on 1D `sup_field_norm`; `_build_ranked_pairs` overwrites scores with clamped 1D `sup_field_norm` |

### Detailed Catalog by Module

#### A. Geometry & Coarse IVF (`yaw/retrieval/geometry.py`, `yaw/retrieval/ivf.py`)

1. **`hilbert_proj_nats` (`yaw/retrieval/geometry.py:104-110`)** — *Avoidable intermediate collapse (`MEDIUM`)*
   - **Mechanism:** `c = np.clip(cos_vals, 0.0, TANGENT_COS_CLIP)` followed by `-0.5 * d_eff * np.log1p(-(c * c))`.
   - **Destroyed Structure:** Clamping at `0.0` erases negative anti-correlation orientation (`c < 0` vs `c = 0`), and scalar isotropic `d_eff` erases anisotropic eigenspectrum surprise.
   - **Preserved Form:** Signed / two-sided mutual information or Mahalanobis-whitened directional projection retaining sign/phase until terminal aggregation.

2. **`compute_shannon_d_eff_from_gram` (`yaw/retrieval/geometry.py:127-138`)** — *Avoidable intermediate collapse (`LOW–MEDIUM`)*
   - **Mechanism:** Compresses `eigvalsh(gram) / n` Shannon entropy `ent` into a single scalar `max(2.0, math.exp(ent))`.
   - **Destroyed Structure:** Discards the `(D, D)` spectral projectors and eigenvalue decay profile.
   - **Preserved Form:** Retaining top-$k$ spectral projectors / whitened eigenspectrum for anisotropic Mahalanobis projection and block-specific `d_eff`.

3. **`ivf_query_cosines`, `ivf_query_cosines_batch`, `_map_ivf_hits` (`yaw/retrieval/ivf.py:772-840`)** — *Avoidable intermediate collapse (`MEDIUM`)*
   - **Mechanism:** 4-bit RaBitQ probes `default_nprobe` clusters, clips `1 - valid_dists`, and zero-fills unprobed positions (`out = np.zeros(...)`).
   - **Destroyed Structure:** Quantizes $D$-dim geometry to 4-bit scalars and conflates unprobed clusters with exact orthogonality (`0.0`).
   - **Preserved Form:** Separating unprobed (`NaN` / mask) from `0.0` (e.g., cluster-centroid bounds) and retaining quantization residuals.

#### B. Graph Operators & Steered Diffusion (`yaw/retrieval/diffusion.py`, `operators.py`, `graph.py`)

4. **[DONE — Sprint `P3a` (`P3a_cqd_probed`)] `apply_hilbert_steer_ops` & `_signed_tangent_weights` (`yaw/retrieval/diffusion.py:197-258`)** — *IVF zero-fill dilution fixed (`HIGH`); multi-ray steering deferred*
   - **Mechanism (`P3a_cqd_probed`):** Replaced `ops.d_own.T @ all_q_cos` with zero-RAM probed-support averaging `(ops.d_id_t @ all_q_cos) / np.maximum(ops.d_id_t @ (all_q_cos != 0.0), 1.0)` (`dev_joined R@5 = 0.8982 -> 0.9039` (`+0.0057`), `top_none AllGold = 0.9148 -> 0.9205` (`+0.0057`), `MRR = 0.9531 -> 0.9534`, `0` regressions on `wiki_full_dev_30` or `T1–T12`).
   - **Sprint `P3` Falsifications (`0` prod LOC):** Materializing `doc_mu` (`P3a_cqd_exact_mu`, `5.20–35.81 MB` RAM across corpora) and separate per-ray steering (`P3a_per_ray_steer`) regressed `wiki_full_dev_30` (`top_none AllGold = 0.8333 -> 0.7667`, `dev_joined R@2 = 0.8189 -> 0.8106 / 0.8151`); signed phase and per-ray steering stay deferred until `P5a` unblocks 8-block `AG(3,2)` OOB cross-validation (`G_ib != G_oob`).

5. **`transport_superspace_matrix` & `apply_superspace_step` (`yaw/retrieval/diffusion.py:261-331`)** — *Avoidable intermediate collapse (`MEDIUM`)*
   - **Mechanism:** `raw[:, n_uniq:] *= g_u[:, 0:1]`, per-column unit L2 normalization at every hop, fixed scalar `w *= 0.5`, and `np.maximum(pmi_y, 0.0)`.
   - **Destroyed Structure:** Forces `tref` entity columns onto column `0` scalar gates, erases cross-ray relative norm decay, and propagates scalars rather than block/vector states.
   - **Preserved Form:** Per-column `tref` gates and cross-ray norm-preserving matrix transport.
   - **Sprint `P3` Note (`0` prod LOC):** `P3a_tref_gates_{orth,outward}` yielded `0.0000` delta across all benchmarks, while all 3 norm-preserving variants (`P3a_norm_preserve_{damp,frob,rms}`) regressed `wiki_full_dev_30` (`R@5 = 0.8274 -> 0.8107..0.8163`, `top_none AllGold = 0.7667..0.8333`) and broke trap `T4` (`R@2 = 1.0 -> 0.5`) because cross-ray norm scaling perturbs `sup_field_norm` while `AG(3,2)` still broadcasts `G_ib == G_oob` (revisit only after `P5a`).

6. **`_compute_edge_cosines` (`yaw/retrieval/operators.py:34-67`)** — *Avoidable intermediate collapse (`MEDIUM`)*
   - **Mechanism:** Averages target doc vectors into a single L2-normalized centroid `doc_mu` (`L62-66`) and keeps only scalar dot product `edge_c_ud` (`L67, L136`).
   - **Destroyed Structure:** Collapses multi-topic structure inside target docs and drops the $D$-dim edge direction vector needed for multi-ray partial correlations.
   - **Preserved Form:** Compact `doc_mu` `(nd, D)` or per-chunk target alignments preserved to query time.

7. **`build_diffusion_operators` & `_build_citation_edge_buffers` (`yaw/retrieval/operators.py:193-209, 287-352`)** — *Avoidable intermediate collapse (`MEDIUM`)*
   - **Mechanism:** Uniform modality averaging `inv_m = 1.0 / np.maximum(m_cnt, 1.0)` (`L331-332`) across `has_fwd + has_rev + has_pmi`, uniform `1 / doc_sz` in `d_own` (`L193-197`), and unit `d_id_t` (`L205-209`).
   - **Destroyed Structure:** Collapses 3 distinct graph modalities to equal weights and smears reverse-citation doc energy uniformly across all chunks of a citing doc.
   - **Preserved Form:** Channel-separated `(N, M, 3)` transport or query-weighted doc chunk attention.

8. **`_stream_doc_citation_targets` (`yaw/retrieval/graph.py:268-338`)** — *Avoidable intermediate collapse (`LOW–MEDIUM`)*
   - **Mechanism:** Stores forward citations as doc-level target sets `targets: set[int]` (`L322-328`) mapped into `fx`.
   - **Destroyed Structure:** Collapses chunk/section-level citation targets to whole-document granularity.
   - **Preserved Form:** Chunk-to-chunk or chunk-to-matched-section citation edges where anchor/title spans localize.

#### C. Lexical Search & Stage I/II Pool Selection (`yaw/retrieval/lexical.py`, `yaw/retrieval/search.py`)

9. **`accumulate_lexical_nats` (`yaw/retrieval/lexical.py:487-492`)** — *Avoidable intermediate collapse (`HIGH`)*
   - **Mechanism:** `for pts, weight in lex_features: lex_n[pts] += weight`.
   - **Destroyed Structure:** Collapses `(N, |A|)` anchor incidence into 1D `lex_n`; redundant query-term variants (word + `stem:` + umlaut + `pmi:`) sum super-linearly and drown out independent query facets.
   - **Preserved Form:** Orthogonalized / IDF-Gram sparse anchor-incidence subspace preserved through seed selection and gating.

10. **Stage I `e_sup_0` / `e_sup_up` & Monoculture Seed Selection (`yaw/retrieval/search.py:69-100, 726-736, 924-928`)** — *Avoidable intermediate collapse (`HIGH`)*
    - **Mechanism:** `e_sup_0 = hilbert_proj_nats(all_q_cos, idx.d_eff) + lex_n`, `e_sup_up = e_sem_up + lex_n`, and `_select_seed_and_1hop_positions` picks `f0` by 1D `e_sup_0`.
    - **Destroyed Structure:** One dominant facet can capture all `m_0` `f0` seeds before ray pursuit runs.
    - **Preserved Form:** Determinantal / multi-anchor diversity seed selection over `(u_f0, lex_feats)`.

11. **`_backfill_lex_cosines` (`yaw/retrieval/search.py:844-889`)** — *Avoidable intermediate collapse (`LOW–MEDIUM`)*
    - **Mechanism:** Ranks unprobed candidates strictly by 1D `lex_sel = lex_n`.
    - **Destroyed Structure:** Anchor diversity; one high-IDF term group can consume `cap_lex`.
    - **Preserved Form:** Round-robin / max-marginal-coverage backfill across distinct `lex_feats` anchors.

12. **`_build_h1b_psi_glob` (`yaw/retrieval/search.py:970-1003`)** — *Avoidable intermediate collapse (`MEDIUM`)*
    - **Mechanism:** Projects `v_til` exclusively onto `v_til[top_f0]` (`L985-990`) and squares normalized `e_glob_src`.
    - **Destroyed Structure:** Collapses the $(|F_0|, D)$ manifold onto one vector (`top_f0`), leaving orthogonal clusters in `f0` uncorroborated.
    - **Preserved Form:** Principal-subspace leverage / multi-ray Born density matrix $\rho = \sum_r w_r |\psi_r\rangle\langle\psi_r|$.

13. **`_build_ray_pursuit_seeds` (`yaw/retrieval/search.py:303-346`)** — *Avoidable intermediate collapse (`MEDIUM`)*
    - **Mechanism:** `e_rem = 0.5 * d_eff * square(max(0, c_rem))`, `e_rem[hf0] += w_a`, hard `e_rem[bf] < ln_n` cutoff (`L336`), rank-1 deflation `q_rem -= (q_rem @ us) * us` (`L343`).
    - **Destroyed Structure:** Rectifies negative residuals, blends semantic/lexical signals into 1D `e_rem`, and deflates `q_rem` by `us` even when `bf` won on lexical weight `w_a`.
    - **Preserved Form:** Orthogonal subspace pursuit separating semantic Gram residuals from lexical anchor pursuit.

14. **`_build_single_ray`, `_build_rays_and_gates`, `_build_tref_packets`, `_build_gate_base` (`yaw/retrieval/search.py:349-428, 582-595, 1006-1016`)** — *Avoidable intermediate collapse (`MEDIUM`)*
    - **Mechanism:** Deflates `q_hat` against single `us_f` (`L358`), reuses 1D `lex_n` for all rays (`L422`), summarizes `tref` packets by `max(e_sup_up)` (`L594`), and self-normalizes ray gates by `gm_max` (`L1014`).
    - **Destroyed Structure:** Multi-ray subspace orthogonality, ray-specific lexical gating, and inter-ray gate scales.
    - **Preserved Form:** Cumulative Gram-Schmidt ray subspaces, per-ray uncovered lexical gates, and globally scaled gate tensor.

15. **`_combine_ray_fields` (`yaw/retrieval/search.py:479-519`)** — *Avoidable intermediate collapse (`HIGH`)*
    - **Mechanism:** `sup_field_norm = sqrt(sum(square(scaled_cols), axis=1))` (`L514`) gated by binary `(q_cos_up > 0) | (lex_n > 0) | wiki_bridged -> 1.0 else INV_E` (`L515-516`).
    - **Destroyed Structure:** Collapses the `(N, 1 + R_q + T_q)` wavepacket matrix into a 1D Euclidean norm and imposes a binary `INV_E` cliff on zero-overlap / unprobed 2-hop targets.
    - **Preserved Form:** Passing multidimensional `psi_acc` directly into pool selection and `forest.py`'s Graph channel.
    - **Sprint `P3` Note (`0` prod LOC):** Removing the cliff (`P3b_no_inve_cliff`) or backfilling diffused targets (`P3b_diffused_backfill_{gated,no_inve}`) yielded exact `0.0000` delta across all benchmarks and traps because downstream 1D pool/forest bottlenecks absorb it until `P5a` unblocks 8-block `AG(3,2)` OOB cross-validation (`G_ib != G_oob`).

16. **`_compute_comb_rank_field` & `_wiki_bridge_targets` (`yaw/retrieval/search.py:431-476`)** — *Avoidable intermediate collapse (`MEDIUM`)*
    - **Mechanism:** Fixed 2:1 blend `(2 * base_e + sfn_rel) / 3` (`L443, L451`), `wiki_floor` clamp (`L446-447`), and per-doc scalar max `e_wiki_rel` (`L473`).
    - **Destroyed Structure:** Collapses Stage I and Stage II into a fixed scalar blend with a hard `wiki_floor` cliff.
    - **Preserved Form:** Orthogonal 2-channel / multi-ray coordinates preserved into the forest Gram space.

17. **`_accumulate_hyper_edges` & `_extract_dynamic_hyperedges` (`yaw/retrieval/search.py:197-279`)** — *Avoidable intermediate collapse (`MEDIUM`)*
    - **Mechanism:** Scalar `s_k = max(0, q_cos_up[pts[hm]].max())` (`L220`), scalar norm `a_hyper = sqrt(a_hyper_sq)` (`L233`), and 1D `e_sup_0` seeds (`L259`).
    - **Destroyed Structure:** Erases per-edge member geometry into `s_k` and collapses `(N, |E_H|)` incidence into 1D `a_hyper`.
    - **Preserved Form:** Subspace centroid alignment and hyperedge-diverse pool selection directly from incidence structure.

18. **`_build_superspace_pool` & `_append_uncovered_ray_pool` (`yaw/retrieval/search.py:522-551, 598-663`)** — *Avoidable intermediate collapse (`HIGH`)*
    - **Mechanism:** Truncates the corpus to `cap_pool` chunks primarily via 1D `comb_rank_field` (`L620`) and scalar `e_unc` thresholds (`L536, L546`).
    - **Destroyed Structure:** Discards candidates outside the 1D bottleneck before the 5-channel `AG(3,2)` forest runs.
    - **Preserved Form:** Determinantal / orthogonal matching pool selection over multi-ray `psi_acc`, `lex_feats`, and `hyper_edges`.
    - **Sprint `P3` Note (`0` prod LOC):** All 4 multi-ray pool/interleave arms (`P3b_pool_multiray_{pool,tree}`, `P3b_pool_keep_comb_{interleave,uncapped_rays}`) regressed `wiki_full_dev_30` `top_none AllGold` (`0.8333 -> 0.7667..0.8000`) and `dev_joined` `R@2`/`AllGold` because multi-ray pool admission requires 8-block `AG(3,2)` OOB cross-validation (`G_ib != G_oob` in `P5a`) to filter noisy rays.

#### D. Stage III Forest & Terminal Ranking (`yaw/retrieval/forest.py`, `ranking.py`, `yaw/runtime/recall_ops.py`)

19. **Pre-Forest Scalar Root & `m_tree` Truncation (`yaw/retrieval/forest.py:790-795, 912-919`)** — *Avoidable intermediate collapse (`HIGH`)* — **`[FALSIFIED — Sprint P5 (0 prod LOC); base retained]`**
    - **Mechanism:** `root_loc = argmax(e_comb_norm)`, `tp = e_comb_norm + 0.5 * sqrt(ak[root_loc])`, and `[:m_tree]` truncation before `_build_f5_z_channels`.
    - **Destroyed Structure:** Pins all 14 trees to a single 1D-scalar root and discards `m - m_tree` pool candidates before building the 5-channel 8-block Gram tensor.
    - **Preserved Form:** Operating the 5-channel 8-block space over the full pool / multi-root orthogonal consensus.
    - **Sprint `P5` Note (`0` prod LOC):** `P5b_mtree_full_pool_cal_thr` lifted `popqa` (`R@5 = 0.6667 -> 0.7500`, `R@20 = 0.6667 -> 0.8333`) and `wiki_full_dev_30` `top20 R@20` (`0.9333 -> 0.9667`) / `top_none AllGold` (`0.8333 -> 0.8667`) with `7/7` passing traps preserved, **but** diluted `dev_joined` (`R@2 = 0.8189 -> 0.8045` (`-0.0144`), `R@5 = 0.9039 -> 0.8990` (`-0.0049`), `top_none AllGold = 0.9205 -> 0.8977` (`-0.0228`)) and `wiki_full_dev_30 R@5` (`0.8274 -> 0.7996`); all `m_eff` and `7` stacked `P5c` arms (`P5c_stack_*` / `P5c_*__full_pool_cal_thr`) also regressed `dev_joined` (`base @ 4d8fbcf` retained).

20. **Kronecker Dual Symmetrization, Multi-PMI Collapse & Unweighted 2-Hop (`yaw/retrieval/forest.py:311-313, 358-480`)** — *Avoidable intermediate collapse (`LOW–MEDIUM`)*
    - **Mechanism:** Symmetrizes `0.5 * (w_all + w_all.T)`, keeps only rarest `pmi_best_eid`, and weights 2-hop Schur paths by unweighted structural degrees.
    - **Destroyed Structure:** Directed citation asymmetry, multi-PMI spectra, and query-steered 2-hop edge alignment.
    - **Preserved Form:** Directed/asymmetric terms and query-steered 2-hop Schur conductances.

21. **Hypergraph 2-Section Clique Collapse (`yaw/retrieval/forest.py:583-601`)** — *Avoidable intermediate collapse (`LOW–MEDIUM`)*
    - **Mechanism:** Expands each hyperedge into an unweighted clique `a_hyper_pool[hits_h[:, None], hits_h] += w_edge`, clipped to `[0, 1]`.
    - **Destroyed Structure:** Higher-order $k$-ary incidence structure (`1/|e|` normalization lost).
    - **Preserved Form:** Hyperedge-star / bipartite Zhou hypergraph Laplacian instead of pairwise clique projection.

22. **Binary Sheaf Conductance Gate `ddk` & Connectivity Gates (`yaw/retrieval/forest.py:938, 1016, 1041, 1147`)** — *Avoidable intermediate collapse (`HIGH`)*
    - **Mechanism:** `ddk = np.where(same_doc, 0.0, (ak_sub > 1e-4).astype(float64))` (`L938`) and `ul_t = (ak_sub <= 1e-4)` (`L1147`).
    - **Destroyed Structure:** Treats a `2e-4` 2-hop link identically to a `0.95` citation for sheaf collinearity erasure (targeted in Stage 4 `R3a`).
    - **Preserved Form:** Continuous sheaf contraction proportional to conductance `ak_sub`.

23. **Walsh Block Tail Drop, Block-Summed SNR & Rectified Sheaf (`yaw/retrieval/forest.py:604-659, 929`)** — *Avoidable intermediate collapse (`MEDIUM`)* — **`[FALSIFIED — Sprint P5 (0 prod LOC); base retained]`**
    - **Mechanism:** Drops `dim % b_cnt` dims (`L929`), sums all 8 blocks (`gz_p.sum(0)`, `qz_p.sum(0)`) to compute scalar `w_z` / `w_s`, and clips `np.maximum(0.0, gz_p - proj_q)`.
    - **Destroyed Structure:** Per-block variance/SNR differences and negative sheaf residuals.
    - **Preserved Form:** Per-block SNR weighting `(b_cnt,)` across the 8 Walsh blocks.
    - **Sprint `P5` Note (`0` prod LOC):** While `P5a_all3_per_block_snr` lifted `dev_joined R@2 = 0.8293` (`+0.0104`) and `wiki_full_dev_30 R@2 = 0.6595` (`+0.0500`) atop `all3`, it broke `T12` (`explanatory_k 2 -> 1`, `passed: False`) and dropped `wiki_full_dev_30 top_none AllGold` (`0.8333 -> 0.6667`); isolating per-block SNR on `base` or `z`/`s`-only (`P5c_per_block_snr_{base,zs_norm}`) regressed `dev_joined R@5` (`-0.0104 / -0.0047`) with `0.0000` `wiki_full_dev_30`/trap gain, and `P5c_per_block_snr_orth_graph*` preserved `T12` and lifted `wiki_full_dev_30 R@2` (`+0.0167 / +0.0222`) while dropping `wiki_full_dev_30 top_none AllGold` (`-0.1333 / -0.1666`).

24. **5-Channel Scalar Collapse & Constant 8-Block Broadcast (`yaw/retrieval/forest.py:947-952`)** — *Avoidable intermediate collapse (`HIGH`)* — **`[FALSIFIED — Sprint P5 (0 prod LOC); base retained]`**
    - **Mechanism:** Convex scalar sum `(pz, ps, pl, pg, ph)` and constant broadcast `(pl * g_ls + pg * g_gr + ph * g_hyp)[None, :, :]` across all 8 blocks.
    - **Destroyed Structure:** Cross-channel specialization and OOB subspace cross-validation on `Lex`, `Graph`, and `Hyper` (`G_ib == G_oob == G_tot` identically across every `AG(3,2)` 4-of-8 split).
    - **Preserved Form:** Block-partitioned / Walsh-projected `Lex`, `Graph`, and `Hyper` channels across the 8 blocks + multi-channel/block NNLS.
    - **Sprint `P5` Note (`0` prod LOC):** Partitioning `Lex` anchors across blocks (`P5a_lex_part_{r1single,r1unif}`) splits few-anchor bridges across IB vs OOB, breaking `T12` (`explanatory_k 2 -> 1`, `passed: False`) and dropping `wiki_full_dev_30 R@5` (`-0.0278`) & `top_none AllGold` (`-0.0666`); `Graph`/`all3` column partitioning & orthogonal rotation (`P5a_{graph,all3}_col_part`, `P5a_all3_orth_rot`) shrank `wiki_full_dev_30 mean_k` (`10.23 -> 6.57..8.13`) and `top_none AllGold` (`-0.1333..-0.2666`); `P5a_graph_orth_rot` alone (`wiki_full_dev_30 R@2 +0.0500`, `7/7` passing traps) still shrank `mean_k` (`10.23 -> 7.40`), `top_none AllGold` (`-0.1333`), and `popqa R@5` (`-0.1667`). Parseval (`<= 5.33e-15`), PSD (`>= -9.67e-15`), and `all3 g_tot` (`<= 1.11e-15`) invariants held across all `P5a` runs.

25. **Graph Channel 1D `sfn_t` Target & `Lex`/`Hyper` Gram Collapse (`yaw/retrieval/forest.py:662-763`)** — *Avoidable intermediate collapse (`HIGH` / `MEDIUM`)* — **`[FALSIFIED — Sprint P5 (0 prod LOC); base retained]`**
    - **Mechanism:** `q_gr = g_gr @ sfn_t` (`L708-711`) re-ingests collapsed 1D `sup_field_norm`; `Lex` and `Hyper` collapse incidence columns into `(mt, mt)` Grams before block splitting.
    - **Destroyed Structure:** Multi-ray wavepacket targets (targeted in Stage 4 `R3b`) and per-feature column subspaces.
    - **Preserved Form:** Multi-ray `psi_acc[tree_arr, :]` targets for Graph and feature-partitioned blocks for `Lex`/`Hyper`.
    - **Sprint `P3` / `P5` Note (`0` prod LOC):** All 6 pre-OOB `g_psi` Graph-channel arms (`P3b_forest_psi_{direct_sum,wb_smooth,wb_smooth_ds,pure,mag_ds,mag_smooth_ds}`) regressed `wiki_full_dev_30` (`R@5 = 0.8274 -> 0.6599..0.8024`, `top_none AllGold = 0.5333..0.8000`) and broke trap `T4` (`R@2 = 1.0 -> 0.5`). Re-testing post-OOB (`P5a_oob_psi_mag_{ds,smooth_ds}`, `P5a_oob_norm_frob`, and `P5a_oob_norm_damp` in `probe`) atop `all3` (`comb_oob_div_frac = 1.0`) still broke both `T4` (`1.0 -> 0.5`) and `T12` (`explanatory_k 2 -> 1`, `passed: False`) while dropping `wiki_full_dev_30 top_none AllGold` (`-0.1333..-0.2000` in `fixed`; `-0.2000..-0.2333` in `probe`, `-0.2333` for `P5a_oob_norm_damp`).

26. **Within-Tree 4-Block Sum, Binary Candidate/Majority Gates & Summed Consensus Refit (`yaw/retrieval/forest.py:970-1054, 1227, 1239-1248`)** — *Avoidable intermediate collapse (`MEDIUM`)*
    - **Mechanism:** Sums 4 in-bag blocks (`gs_ib = g_b[ibl].sum(0)`), binary `(pf > 1e-6) & (po > 1e-6)`, hard `vf_t >= 0.5` cutoff (`L1241`), and summed-space refit (`L1244`).
    - **Destroyed Structure:** Within-tree inter-block orthogonality, minority-facet consensus nodes (`vf_t < 0.5`), and multi-block weight structure.
    - **Preserved Form:** Block-structured NNLS and soft vote-weighted consensus inclusion.

27. **DAG Linearization & Non-Consensus Tail (`yaw/retrieval/forest.py:1112-1141, 1340-1366`)**
    - `_topo_weight_order` (`L1112-1141`): *Necessary terminal projection (`LOW`)* (1D ordered output requires topological linearization, though Stage 4 `R3c` tests ordering directly by NNLS weights).
    - `rem_e` tail (`L1352-1355`): *Avoidable intermediate collapse (`MEDIUM`)* — sorts remaining pool candidates by 1D `(-vf_m, -mw_m, -e_comb_norm)` rather than subspace residual alignment.

28. **`_build_ranked_pairs` Score Overwrite (`yaw/retrieval/ranking.py:359-369`)** — *Avoidable intermediate collapse (`HIGH`)*
    - **Mechanism:** `raw_sc = float(sup_field_norm[p]); sc = min(prev_sc - 1e-9, raw_sc)`.
    - **Destroyed Structure:** Discards forest NNLS weights `wbn` and overwrites output scores with monotonically clamped 1D `sup_field_norm`.
    - **Preserved Form:** Terminal projection of calibrated forest consensus / marginal-gain weights derived from `wbn` and `q_tot`.

29. **Terminal Telemetry Fields (`yaw/retrieval/ranking.py:156-172, 235-254, 372-442`)**
    - Terminal scalars (`coverage`, `log_bf`, `top1_cosine`, `find_rarest_pmi_link`) are *Necessary terminal projections*, **but** deriving `coverage` from 1D `sup_field_norm` and `log_bf` from 1-chunk `max(e_sup_up)` instead of forest explained variance $w^\top G w / \|q\|^2$ is an *Avoidable intermediate collapse (`MEDIUM`)*.

30. **`hydrate_result_passages` & Stale Backfill (`yaw/runtime/recall_ops.py:40-137`)** — *Necessary terminal projection (`LOW`)*
    - Consumes 1D `SearchResult.ranked` for disk hydration (linear stale backfill along `res.ranked[:cap_k]` instead of re-covering dropped facets).

---

## 2. Tracked Architecture, Visualization & Hygiene Backlog

- **Stage 4 Causal Hypothesis — Binary `ddk` Crutch & Upstream Dimensionality Collapses (`[P5 (#1/#5) FALSIFIED (0 prod LOC); Priority #2 untested; base retained; P6 H3 continuous ddk skipped]`):** All `13` non-base Stage-4 arms across `stage4_sheaf_slot2_study.json` (`9` arms) and `stage4_rational_ddk_study.json` (`4` arms) falsified `H3` because replacing binary `ddk = (ak_sub > 1e-4)` with continuous spectral weights eroded moderate-conductance bridge coverage: `arm_4a_lin_ddk` dropped `dev_joined` `Recall@20` `-0.0141` (`0.9638 -> 0.9497`) and `AllGold` `-0.0284` (`0.9148 -> 0.8864`), and `wiki_full_dev_30` macro `R@5` `-0.0834` (`0.8274 -> 0.7440`) / `AllGold` `-0.1000` (`0.8333 -> 0.7333`), driven by `musique`, `popqa`, and `nq`, while `2wikimultihopqa` had `0.0000` delta across all continuous `ddk` arms. Post-hoc evidence suggested `ddk` acted as an accidental rescue crutch because multi-ray `psi_acc` and the 8-block Walsh orthogonal subspace (`Lex` / `Graph` / `Hyper` channels) collapse upstream in `yaw/retrieval/search.py` (`L577-L617`) and `yaw/retrieval/forest.py` (`L947-L952`); substituting multi-ray `arm_4b_ray_target` alone produced `0.0000` delta across all `198` `dev_joined` and `30` `wiki_full_dev_30` queries. In Sprint `P5`, all `44` non-base arm evaluations (`34` unique arm names / `39` unique specs across `probe`/`fixed`/`followup`; `0` prod LOC) failed to improve over `base @ 4d8fbcf` without trap/dev regressions, so per this causal gate **`P6` (`H3` continuous `ddk`) was skipped**.
- **`H_hyper` Upgrade Proposal (Spec-First Follow-Up PR):** Address the 6 architectural gaps in `_extract_dynamic_hyperedges` (`yaw/retrieval/search.py:103-279`) and `_extract_hyper_pool_edges` / `_build_f5_hyper_channel` (`yaw/retrieval/forest.py:583-601, 725-763, 933-938`):
  1. *Unigrams only:* `WORD_TOK_RE` splits multi-word proper-noun bridge entities; upgrade to FTS5 phrase/entity-span hyperedges.
  2. *`ORDER BY df ASC` discards coherence ranking:* `_resolve_hyper_vocab_df` overrides `_extract_hyper_candidates`'s `(-prio, -seed_doc_count, first_seen)` ordering, letting `df=2` typos/footnotes crowd out multi-seed proper-noun bridges.
  3. *Hop-0-only anchoring:* Seeds (`e_sup_0`) and strengths (`q_cos_up` on `f0_plus`) ignore Stage-II transported bridge docs and residual rays (`q_rem`).
  4. *Unweighted clique expansion (`1 / |e|` Zhou normalization open; `hp_sub` decoupling & `w_g`/OOB `continue` falsified across `40`-arm `P4b` factorial, `0` prod LOC):* `hm @ hm.T` lacks `1 / |e|` Zhou hypergraph Laplacian normalization (still open). By contrast, a full `40`-arm (`H1 w_g x H2 hp_sub x H3 break/continue`) factorial ablation (`39` non-base arms vs `g0_h0_t0` `base @ 4d8fbcf`) proved adding `hp_sub` (`a_hp`) onto `ak_sub` (`ddk`) and `ak_wb_sub` (`Graph`) is load-bearing rather than a triple-counting bug: decoupling (`h1..h4`) regressed `dev_joined R@2` (`-0.0057..-0.0078`), `wiki_full_dev_30 R@5` (`-0.0278..-0.0667`), `wiki_full_dev_30 top_none AllGold` (`-0.0666..-0.2000`), and broke `T4` (`h2..h4`); similarly `w_g` `mt`/Frobenius normalization (`g2`/`g3`) hurt recall (`wiki30 R@5 -0.0334`, `T4` broken), `g1` (`edge_gate`) and `t1` (OOB `continue`) were `0.0000` recall no-ops (`t1` inflated `mean_k`), and `H1 x H2` interactions (`g2/g3 x h*` super-additive collapse; `g1 x h2/h3/h4` net-negative rescue) yielded zero promotable arms.
  5. *Post-Stage-II placement:* Running after diffusion excludes hyperedges from multi-hop CSR tangent-steered transport.
  6. *Per-query disk hydration (Sprint `P1b` `YCG2` deferred, `0` prod LOC):* Offline CSR probe (`cap4x`/`cap2x`/`B1`–`B3`) cut cold-cache `search_index` p50 (`29.82 -> 28.07 ms`) and matched `T1`–`T12`, **but** filtering `2 <= df <= db` inside `YCG2` altered disk's unfiltered `[:max(32, 4*k_edge)]` budget (`0.46–0.73` Jaccard), causing `-0.0057` (`dev_joined`) and `-0.0333` (`wiki_full_dev_30`) `top_none AllGold` regressions alongside `+52..+60 B/chunk` `graph_blob` growth; revisit alongside Gap #2 coherence ranking.
- **Closed-Form `forest.py` De-Parameterization — `[FALSIFIED — Sprint P5 (0 prod LOC); base retained]`:**
  - Replace `min_mt = 2 * b_cnt` Channel `s` centroid gate (`yaw/retrieval/forest.py:637, 917`) with the exact isotropic-null non-degeneracy test `mt >= 3` and `||z_bar||^2 > 1 / mt` (decoupling Channel `s` from `b_cnt`) — **Falsified (`P5b_iso_gate`):** exact `0.0000` delta across all `dev_joined`, `wiki_full_dev_30`, and `T1–T12` metrics (every tree with `m_tree >= 16` already passes `mt >= min_mt`).
  - Replace fixed corpus-only `ceil(2.5 * ln_n)` tree pool truncation (`yaw/retrieval/forest.py:918`) with a query-adaptive effective support size `m_eff` derived from Stage-II priority mass `p_i = tp_i^2 / sum(tp^2)` (Shannon perplexity `ceil(exp(-sum(p_i * ln(p_i))))` or inverse-Simpson `ceil(1 / sum(p_i^2))`) — **Falsified (`P5b`/`P5c`):** squared `p_i` (`P5b_meff_{shannon,shannon_floor16,simpson}`) regressed `wiki_full_dev_30 R@5` (`-0.0278..-0.0778`) & `dev_joined top_none AllGold` (`-0.0171`); linear `p_lin` with calibrated `thr_oob` (`P5c_meff_lin_{shannon,simpson}_cal_thr`) expanded `mean_m_tree` (`23.0 -> 43.14 / 36.30`) and regressed `dev_joined` `R@2` (`-0.0102 / -0.0064`) & `R@5` (`-0.0083 / -0.0078`) with `0.0000` `popqa` lift; `P5b_mtree_full_pool_cal_thr` lifted `popqa R@20` (`0.6667 -> 0.8333`) & `wiki_full_dev_30 R@20` (`+0.0334`) but diluted `dev_joined` (`R@2 -0.0144`, `R@5 -0.0049`, `top_none AllGold -0.0228`).
- **[DONE — Sprint `P2c` (`P2c_stage1_maxpool`)] Refined Multi-Facet Batched Stage-I Recall (`Arm 2C`):** Shipped single-HTTP batched `extract_verified_tref_titles` (`len(q_trefs) >= 2`, `0` SQLite calls) + Stage-I `score_rays` max-pooling across `compute_stage1_cosines`, `_backfill_lex_cosines`, `_upgrade_f0_sem_cosines`, and `_backfill_steer_cosines` (`wiki_full_dev_30` `R@2 0.5928 -> 0.6095`, `2wikimultihopqa R@2 0.7500 -> 0.8333`, `0` regressions on `dev_joined`/`traps_10k`). Offline Sprint `P2a` (Gram-deflation / round-robin backfill) and `P2b` (`F_0` diversity) were falsified (`0` prod LOC; `P2a` lesson: apply lexical deflation strictly to morphological/variant family grouping, never cross-token posting overlap).
- **Interactive Planetarium Refresh (`docs/assets/planetarium_tangent_viz.html`, Post-Stage 6):** Rebuild once the retrieval geometry stabilizes so the interactive visualization reflects the live `HRSS-BF` engine (5 Gram-SNR-weighted channels `z, s, l, g, h` instead of 4 equal `1/sqrt(4)` blocks, local-centroid tangent projection `s` + sheaf contraction `ddk` instead of the retired 1-bit RaBitQ lens, live `H_hyper` visualization, live 14-tree `AG(3,2)` forest consensus, and `DPR + BM25 RRF` comparison).
- **Public Retrieval Naming & README Framing (Follow-Up Docs Pass):** Adopt **Adaptive Graph Retrieval** as the durable, implementation-agnostic public name (replacing internal solver shorthand like `HRSS-BF + H_hyper` in user-facing prose): *"YAW uses adaptive graph retrieval with low connectivity queries queuing a wiki slip to disambiguate the evidence trails."* Keep internal solver terminology strictly inside kernel docs/code and rename it whenever the math changes.
- **Non-Blocking Code/Doc Hygiene:**
  - **[DONE — Sprint `P1a`] `yaw/retrieval/ivf.py` (`_chunk_emb_crc`, `_compute_delta_plan`):** Replaced `hashlib.blake2b` with OpenSSL SHA-NI `hashlib.sha256(ebytes).digest()[:8]` (`29.09 -> 12.71 ms / 10k`, **`2.29x` faster**) and forced clean 0-tombstone full rebuild on complete live-point replacement (`4 <= n_chunks <= 32`).
  - **[DONE — Sprints `P1c + P1d`] `yaw/pipeline/{targets,flow}.py` (`CHUNK_INDEX_TABLES` + WAL/freelist reclaim):** Consolidated `chunks` + `chunk_fts` + `chunk_vocab` into one declarative two-level `coco.TargetHandler` (`coco_lmdb` `-55.0%` per-chunk on code, `-33.1%` on Wikipedia, `-15.5%` faster indexing) plus non-imperative `PRAGMA auto_vacuum = INCREMENTAL` and post-reconcile `incremental_vacuum` + `wal_checkpoint(TRUNCATE)` (`yaw.db-wal = 0 B` idle).
  - `docs/roadmap.md:84, 88`: update wording referring to CocoIndex `fingerprint_str` as `SHA-256` (it computes unkeyed 128-bit BLAKE2b).
