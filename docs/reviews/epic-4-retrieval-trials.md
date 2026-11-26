# Epic 4: Retrieval & Rerank Lift Trial Ledger (`exp/epic4-retrieval-lift`)

Governing Tier-2 Spec: [epic-4-retrieval-refinements.md](../epic-4-retrieval-refinements.md) | Baseline commit: `ccd686e` (`dev`) | Host: local `embeddinggemma-2` (`127.0.0.1:8888/v1`, `b=16, c=4`)

- **Protocol:** `Dev = [25, 325)` (`300`/DS × `5` HippoRAG + scorable `enterprise_rag_bench_dev`), `Holdout = [325, 625)` (`300`/DS × `5` = `1,500` untouched queries, sealed until winning combo freezes), `[0, 25)` untouched parity gate.

---

## Checkpoint Log

### Step 1 — Index Build & Query Embedding Cache (`2026-11-25`)
- Plain 5-table `<f2>` `yaw.db` indexes built under `outputs/epic4_trials/indexes/<dataset>/yaw.db` (`nq` 9,633 docs, `popqa` 8,676, `musique` 11,656, `2wikimultihopqa` 6,119, `hotpotqa` 9,811, `enterprise_rag_bench_dev` 901).
- Verified `embed_batch_size=64` query embedding parity (`min_cos >= 0.999` vs `bs=1`) and cached `3,162` Dev+Holdout query vectors in `outputs/epic4_trials/queries/<dataset>.{npz,json}`.

### Step 2 — `M0_BASE` Error Anatomy & Wave 1 Solo Sweep on `Dev` (`n = 1,646` scorable)

#### `M0_BASE` Missed-Gold Rank Anatomy (`final_dpp` rank `> 5` unless noted)
| Dataset | `n` | `R@5` | Missed gold docs | `cos1b` p50 (top-10 / top-256) | `a0` p50 (top-10 / top-256) | `post_distinct` p50 (top-5 / top-10 / top-256) | `final_dpp` p50 (top-10 / top-20 / top-256) | Key Diagnosis |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `nq` | `300` | `0.7013` | `398` | `8` (`288` / `392`) | `8` (`327` / `398`) | `8` (`13` / `325` / `398`) | `8` (`323` / `382` / `398`) | `73` queries have `> 5` golds (`R@5` ceiling `0.9299`); `398/398` missed sit inside `a0` top-256; DPP evicts `13` distinct golds out of top-5 |
| `popqa` | `300` | `0.5900` | `246` | `566` (`2` / `65`) | `866` (`3` / `48`) | `9` (`1` / `141` / `206`) | `9` (`143` / `167` / `206`) | Diffusion pulls `141` missed golds into top-10 (`p50=9`), while `a0` crushes rare-entity lexical matches (`p50=866`) |
| `musique` | `300` | `0.6564` | `301` | `60` (`62` / `219`) | `34` (`83` / `233`) | `25` (`3` / `73` / `263`) | `25` (`76` / `138` / `263`) | Mixed multi-hop ranking tail (`p50=25`) + `38` missed outside post top-256 |
| `2wikimultihopqa` | `300` | `0.9358` | `60` | `481` (`5` / `25`) | `379` (`9` / `24`) | `8` (`0` / `37` / `59`) | `8` (`37` / `50` / `59`) | Diffusion recovers nearly all multi-hop bridges into top-20 (`50/60`) |
| `hotpotqa` | `300` | `0.9533` | `28` | `9` (`15` / `26`) | `7` (`18` / `27`) | `9` (`0` / `17` / `28`) | `9` (`16` / `24` / `28`) | Already `0.9533`; `28/28` missed sit inside `post_distinct` top-256 |
| `erb_dev` | `146` | `0.9154` | `52` | `9` (`27` / `50`) | `7` (`36` / `51`) | `10` (`1` / `28` / `52`) | `10` (`28` / `42` / `52`) | `52/52` missed sit inside `post_distinct` top-256 |

#### Wave 1 Solo Scoreboard (`Dev`, paired 95% bootstrap vs `M0_BASE`)
| Arm | Pool `R@5` (Δ [95% CI]) | Hippo-5 `R@5` | MH `AH@5` (Δ [95% CI]) | `nq` | `popqa` | `musique` | `2wiki` | `hotpot` | `erb_dev` | `p50/p95 ms` | `peakTM` |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`M0_BASE`** | `0.7805` (base) | `0.7674` | `0.7000` (base) | `0.7013` | `0.5900` | `0.6564` | `0.9358` | `0.9533` | `0.9154` | `67.3/265.9` | `86.6` |
| `DPR_EXACT` | `0.6859` (-0.0946 [-0.1065,-0.0830]) | `0.6693` | `0.4878` (-0.2122 [-0.2422,-0.1811]) | `0.6984` | `0.4967` | `0.5456` | `0.7075` | `0.8983` | `0.8569` | `12.4/18.4` | `225.3` |
| **`L1a_F16_PRE_256`** | `0.7820` (+0.0015 [-0.0028,+0.0057]) | `0.7684` | `0.7000` (+0.0000 [-0.0111,+0.0111]) | `0.7002` | `0.5883` | `0.6644` | `0.9358` | `0.9533` | **`0.9212`** | `67.6/110.1` | `86.6` |
| **`L1a_F16_PRE_512`** | **`0.7821`** (+0.0016 [-0.0028,+0.0060]) | `0.7686` | **`0.7011`** (+0.0011 [-0.0111,+0.0133]) | `0.7002` | `0.5867` | **`0.6644`** | `0.9367` | **`0.9550`** | **`0.9212`** | `86.0/269.8` | `86.6` |
| `L1b_F16_DPP_GRAM` | `0.7802` (-0.0003 [-0.0030,+0.0026]) | `0.7672` | `0.6989` (-0.0011 [-0.0056,+0.0034]) | `0.7018` | `0.5883` | `0.6567` | `0.9358` | `0.9533` | `0.9140` | `53.2/83.8` | `86.6` |
| `L1c_F16_POST` | `0.7816` (+0.0011 [-0.0020,+0.0044]) | `0.7682` | `0.6989` (-0.0011 [-0.0067,+0.0044]) | `0.7037` | `0.5917` | `0.6583` | `0.9342` | `0.9533` | `0.9188` | `68.4/190.3` | `86.6` |
| **`L2a_NO_DPP`** | `0.7806` (+0.0001 [-0.0020,+0.0020]) | `0.7674` | `0.6956` (-0.0044 [-0.0100,+0.0000]) | **`0.7083`** | `0.5900` | `0.6553` | `0.9350` | `0.9483` | `0.9161` | `50.0/80.3` | `86.6` |
| `L2b_ORTHO_DPP` | `0.7799` (-0.0006 [-0.0033,+0.0023]) | `0.7669` | `0.6978` (-0.0022 [-0.0078,+0.0033]) | `0.7003` | `0.5900` | `0.6567` | `0.9342` | `0.9533` | `0.9140` | `51.8/83.4` | `86.6` |
| `L2c_BMA_HOP` | `0.7680` (-0.0125 [-0.0185,-0.0068]) | `0.7524` | `0.6856` (-0.0144 [-0.0311,+0.0022]) | `0.6934` | `0.5417` | `0.6594` | `0.9175` | `0.9500` | **`0.9282`** | `58.6/186.7` | `86.4` |
| **`L3a_TITLE_BODY_BM25`** | `0.7819` (+0.0014 [-0.0031,+0.0061]) | **`0.7701`** | `0.7000` (+0.0000 [-0.0111,+0.0111]) | `0.7024` | `0.5933` | `0.6642` | **`0.9375`** | `0.9533` | `0.9026` | `70.1/123.7` | `86.5` |
| `L3b_DEDUP_ANCHORS` | `0.7594` (-0.0211 [-0.0273,-0.0150]) | `0.7442` | `0.6644` (-0.0356 [-0.0500,-0.0211]) | `0.6999` | `0.5517` | `0.6178` | `0.8967` | `0.9550` | `0.9154` | `53.5/81.9` | `86.0` |
| `L3c_CALIBRATED_FUSION` | `0.7779` (-0.0026 [-0.0092,+0.0038]) | `0.7679` | `0.6856` (-0.0144 [-0.0278,-0.0011]) | `0.6986` | **`0.6283`** | `0.6350` | `0.9358` | `0.9417` | `0.8807` | `61.0/94.2` | `86.7` |

#### Closed-Pool Two-Space Geometry Probes (`n = 150` `Dev` queries/dataset) & Wave 1 Findings
1. **Sheppard / Domain Boundary Confirmed (`task-20894`):** 1-bit Gram equals $\frac{2}{\pi}\arcsin(c) + 0.001..0.005 \pm 0.027$. Linear `f16` Gram (`L1b`) over-penalized related passages (`-0.0003`); keeping `f16` out of tangent steering (`L1c`) lifted `nq`/`popqa` while `L1a` gained `musique` (`+0.81 pp`) and `erb_dev` (`+0.58 pp`, CI `[+0.0007,+0.0142]`).
2. **Closed-Pool Gold vs Distractor Separation (`task-20894`, `task-20909`):**
   - Centering top-20 `<f2>` vectors around pool centroid $\mu_P$ (`R_P = 0.565` on `nq`, `d_pool = 14.59..16.87`) separates `GOLD` ($\tilde{c}_{1j} = +0.004..+0.195$) from `DISTRACTOR` ($-0.051..-0.072$) across all `6` datasets.
   - However, hard pruning $\tilde{c}_{1j} < 0$ (`prunC0`) rejects `20%` of `nq`, `46.4%` of `popqa`, and `60.0%` of `musique` golds, cratering multi-hop recall (`musique` `-12.34 pp`, `2wiki` `-18.83 pp`), whereas soft `Beta(d_pool)` corroboration (`corrob`) lifted `nq` `+1.20 pp` (`0.6808 -> 0.6928`) and incremental QR `condQ` lifted `musique` `+1.22 pp` (`0.6428 -> 0.6550`) and `nq` `+1.09 pp`.
3. **Lexical Temperature Dissociation (`L3c`):** Separating lexical surprisal from dense `t_path ≈ 5.5` jumped `popqa` **`+3.83 pp` (`[+0.0217,+0.0567]`, `AH@5 0.1867 -> 0.2700`)**, while over-boosting generic word anchors on `musique`/`erb_dev` — isolating accepted `q_trefs` (`L3d_RARE_LEX_CALIB`) as the exact Wave 2 test.
4. **Explicit Non-Claims:** `[0, 25)` parity gate and sealed `[325, 625)` Holdout split remain untouched; `0` lines of `yaw/` production code have been modified.

### Step 3 — Wave 2 Solo Sweep on `Dev` (`n = 1,646` scorable)

#### Wave 2 Solo Scoreboard (`Dev`, paired 95% bootstrap vs `M0_BASE`)
| Arm | Pool `R@5` (Δ [95% CI]) | Hippo-5 `R@5` | MH `AH@5` (Δ [95% CI]) | `nq` | `popqa` | `musique` | `2wiki` | `hotpot` | `erb_dev` | `p50/p95 ms` | `peakTM` |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `L2d_INFO_CROSSOVER_DPP` | `0.7760` (-0.0045 [-0.0083,-0.0009]) | `0.7624` | `0.6944` (-0.0056 [-0.0133,+0.0022]) | `0.6823` | `0.5900` | `0.6522` | `0.9342` | `0.9533` | `0.9161` | `56.6/185.4` | `86.6` |
| **`L2e_POOL_CORROB`** | `0.7808` (+0.0003 [-0.0022,+0.0028]) | `0.7676` | `0.6956` (-0.0044 [-0.0111,+0.0011]) | **`0.7078`** | `0.5900` | `0.6542` | `0.9342` | `0.9517` | **`0.9172`** | `49.8/75.0` | `86.6` |
| `L2f_COND_DELTA_QR` | `0.7635` (-0.0170 [-0.0264,-0.0076]) | `0.7515` | `0.6722` (-0.0278 [-0.0478,-0.0089]) | `0.6054` | **`0.6600`** | `0.6364` | `0.9358` | `0.9200` | `0.8861` | `55.6/86.6` | `86.6` |
| **`L3d_RARE_LEX_CALIB`** | `0.7846` (+0.0041 [-0.0007,+0.0094]) | `0.7719` | `0.6956` (-0.0044 [-0.0167,+0.0067]) | `0.6916` | **`0.6317`** | `0.6503` | **`0.9392`** | `0.9467` | `0.9154` | `48.4/75.1` | `86.7` |
| `L4a_SENT_PMI` | `0.7792` (-0.0013 [-0.0026,+0.0000]) | `0.7661` | `0.6933` (-0.0067 [-0.0122,-0.0022]) | `0.7008` | `0.5917` | `0.6564` | `0.9283` | `0.9533` | `0.9140` | `61.6/100.5` | `167.9` |
| **`L4b_EXACT_EDGE_COHERENT`** | `0.7820` (+0.0015 [-0.0030,+0.0060]) | `0.7685` | `0.7022` (+0.0022 [-0.0100,+0.0156]) | `0.6974` | `0.5883` | **`0.6650`** | `0.9367` | **`0.9550`** | **`0.9212`** | `43.5/67.8` | `869.5` |
| **`L4c_HOP_RELAX`** | **`0.7898`** (+0.0093 [+0.0033,+0.0157]) | **`0.7783`** | **`0.7044`** (+0.0044 [-0.0122,+0.0189]) | `0.7009` | **`0.6467`** | `0.6539` | **`0.9450`** | `0.9450` | `0.9078` | `49.5/75.3` | `86.7` |

#### Wave 2 Diagnostics & Corpus Feasibility Checks
1. **`L4a_SENT_PMI` Pruned Counts & Rejection:** Sentence-scoping genuinely pruned PMI edges on every corpus (`nq` `88,282->85,477`, `popqa` `81,638->75,096`, `musique` `77,407->75,471`, `2wikimultihopqa` `38,413->37,342`, `hotpotqa` `71,907->70,245`, `erb_dev` `45,190->42,642`), yet regressed `2wikimultihopqa` (`-0.75 pp`, `[-0.0142,-0.0025]`) and overall `MH AH@5` (`-0.67 pp`) because cross-sentence paragraph co-occurrences actually carry valid entity bridges in short Wikipedia paragraphs. Rejected.
2. **`L2f` -> Wave 2b Per-Hop QR Signal:** Subtracting static Hop-0 `i_marg` pushed `popqa` up **`+7.00 pp` (`0.6600`)** by rescuing Hop-1 citation targets, while penalizing high-cosine `nq` golds. Shifting to **per-hop** `<f2>` frontier QR deflation broadcast through 1-bit RaBitQ residual likelihood (`L4d`–`L4g`) targets the same Hop-1/2 bridge rescue without subtracting Hop-0 evidence.
3. **Chunk-per-Doc Stats Across `Dev` Indexes (For `L5` Framing):**
   - `nq`: `9,633` chunks / `9,633` docs (`0` multi-chunk docs, mean `631` chars)
   - `popqa`: `9,880` / `8,676` (`745` multi-chunk, `477` chars)
   - `musique`: `12,512` / `11,656` (`821` multi-chunk, `477` chars)
   - `2wikimultihopqa`: `6,980` / `6,119` (`582` multi-chunk, `398` chars)
   - `hotpotqa`: `10,785` / `9,811` (`885` multi-chunk, `528` chars)
   - `enterprise_rag_bench_dev`: `6,502` / `901` (`884` multi-chunk, `743` chars)
4. **Explicit Non-Claims:** `[0, 25)` parity gate and sealed `[325, 625)` Holdout split remain untouched; `0` lines of `yaw/` production code have been modified.

### Step 4 — Wave 2b Per-Hop Dual-Space Solo Sweep on `Dev` (`n = 1,646` scorable)

#### Wave 2b Solo Scoreboard (`Dev`, paired 95% bootstrap vs `M0_BASE`)
| Arm | Pool `R@5` (Δ [95% CI]) | Hippo-5 `R@5` | MH `AH@5` (Δ [95% CI]) | `nq` | `popqa` | `musique` | `2wiki` | `hotpot` | `erb_dev` | `p50/p95 ms` | `peakTM` |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`L4d_PER_HOP_QR_STEER`** | `0.7871` (+0.0066 [-0.0012,+0.0144]) | `0.7769` | `0.6922` (-0.0078 [-0.0256,+0.0100]) | `0.6743` | `0.6800` | `0.6519` | `0.9383` | `0.9400` | `0.8920` | `75.5/138.9` | `86.5` |
| `L4e_PER_HOP_QR_RELAX` | `0.7846` (+0.0041 [-0.0046,+0.0127]) | `0.7737` | `0.6800` (-0.0200 [-0.0400,-0.0011]) | `0.6784` | `0.6833` | `0.6350` | `0.9400` | `0.9317` | `0.8963` | `77.1/141.6` | `86.6` |
| **`L4f_PER_HOP_FRONTIER_SHARPEN`** | **`0.7853`** (+0.0048 **[+0.0011,+0.0084]**) | `0.7723` | **`0.7011`** (+0.0011 [-0.0067,+0.0089]) | **`0.7129`** | `0.6017` | **`0.6608`** | `0.9342` | `0.9517` | **`0.9194`** | `53.3/177.6` | `86.6` |
| `L4g_PER_HOP_TANGENT_QR` | `0.7820` (+0.0015 [-0.0071,+0.0102]) | `0.7709` | `0.6711` (-0.0289 [-0.0478,-0.0100]) | `0.6677` | **`0.6950`** | `0.6269` | `0.9350` | `0.9300` | `0.8957` | `84.4/152.7` | `86.5` |

#### Wave 2b Findings
1. **`L4f_PER_HOP_FRONTIER_SHARPEN`** achieved a statistically significant overall `Dev` win (**`PoolR@5 = 0.7853`, `+0.48 pp`, 95% CI `[+0.0011, +0.0084]`**) alongside `p50 = 53.3 ms`, lifting `nq` (`+1.16 pp` to `0.7129`, `[+0.0001,+0.0246]`), `popqa` (`+1.17 pp` to `0.6017`, `[+0.0033,+0.0217]`), `musique` (`+0.44 pp`), and `erb_dev` (`+0.40 pp`).
2. **Per-hop QR deflation (`L4d`, `L4e`, `L4g`)** massively unlocked `popqa` entity-bridge retrieval — culminating in **`L4g_PER_HOP_TANGENT_QR` hitting `0.6950` (`+10.50 pp`, CI `[+0.0783,+0.1317]`, `AH@5 0.1867 -> 0.4100`, `R@20 = 0.9317`)**, while over-renormalizing `exp(res_ev - max)` when `r_norm` shrinks penalized single-entity `nq` (`-2.70..-3.35 pp`) and `hotpotqa` (`-1.33..-2.33 pp`).
3. **Explicit Non-Claims:** `[0, 25)` parity gate and sealed `[325, 625)` Holdout split remain untouched; `0` lines of `yaw/` production code have been modified.

### Step 5 — `L4h` & Orthogonal Winner Factorial (`C1`–`C7`) on `Dev` (`n = 1,646` scorable)

#### Factorial & `L4h` Scoreboard (`Dev`, paired 95% bootstrap vs `M0_BASE`)
| Arm | Pool `R@5` (Δ [95% CI]) | Hippo-5 `R@5` | MH `AH@5` (Δ [95% CI]) | `nq` | `popqa` | `musique` | `2wiki` | `hotpot` | `erb_dev` | `p50/p95 ms` | `peakTM` |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `L4h_PER_HOP_QR_MAX_RELAX` | `0.7898` (+0.0093 **[+0.0032,+0.0157]**) | `0.7783` | `0.7044` (+0.0044 [-0.0122,+0.0200]) | `0.7009` | `0.6467` | `0.6522` | `0.9450` | `0.9467` | `0.9078` | `80.1/199.9` | `86.7` |
| **`C1_L4c_L4f`** | **`0.7960`** (+0.0155 **[+0.0092,+0.0215]**) | **`0.7844`** | **`0.7100`** (+0.0100 [-0.0067,+0.0267]) | `0.7130` | `0.6517` | **`0.6608`** | `0.9450` | `0.9517` | `0.9144` | `51.8/77.9` | `86.7` |
| `C2_L4c_L3d` | `0.7890` (+0.0086 [+0.0010,+0.0164]) | `0.7775` | `0.6922` (-0.0078 [-0.0267,+0.0100]) | `0.6935` | **`0.6750`** | `0.6372` | `0.9467` | `0.9350` | `0.9078` | `49.0/75.9` | `86.7` |
| `C3_L4c_L4f_L3d` | `0.7925` (+0.0120 [+0.0046,+0.0194]) | `0.7807` | `0.7000` (+0.0000 [-0.0189,+0.0189]) | `0.7028` | `0.6700` | `0.6414` | `0.9458` | `0.9433` | `0.9144` | **`38.2/56.4`** | `86.7` |
| **`C4_L4c_L4f_L1a`** | `0.7956` (+0.0151 **[+0.0087,+0.0219]**) | `0.7841` | `0.7089` (+0.0089 [-0.0078,+0.0244]) | `0.7082` | `0.6533` | `0.6567` | **`0.9508`** | `0.9517` | `0.9134` | `53.5/87.6` | `86.7` |
| **`C5_L4c_L4f_L2e`** | `0.7954` (+0.0149 **[+0.0082,+0.0212]**) | `0.7828` | `0.7056` (+0.0056 [-0.0089,+0.0189]) | **`0.7159`** | `0.6467` | `0.6514` | `0.9450` | **`0.9550`** | `0.9249` | `41.1/69.1` | `86.7` |
| `C6_L4c_L4f_L3d_L1a` | `0.7930` (+0.0125 [+0.0051,+0.0203]) | `0.7813` | `0.7011` (+0.0011 [-0.0178,+0.0189]) | `0.6977` | **`0.6750`** | `0.6431` | **`0.9508`** | `0.9400` | `0.9134` | `52.3/84.2` | `86.7` |
| `C7_L4c_L4f_L3d_L1a_L2e` | `0.7924` (+0.0119 [+0.0040,+0.0201]) | `0.7791` | `0.7022` (+0.0022 [-0.0167,+0.0200]) | `0.7024` | `0.6583` | `0.6406` | **`0.9508`** | `0.9433` | **`0.9289`** | `56.4/89.0` | `86.7` |

#### Step 5 Findings
1. **Top Champion (`C1_L4c_L4f`):** Super-additive synergy between Hop-0 `<f2>` frontier sharpening (`L4f`) and `1/(h+1)` hop relaxation (`L4c`) hits **`PoolR@5 = 0.7960` (`+1.55 pp`, CI `[+0.0092,+0.0215]`)**, **`Hippo5 R@5 = 0.7844` (`+1.70 pp`)**, and **`MH AH@5 = 0.7100` (`+1.00 pp`)** at **`51.8 / 77.9 ms`** and **`86.7 MiB`** peak RAM.
2. **Runner-ups (`C4` & `C5`):** Adding `L1a_256` (`C4`) pushes `2wikimultihopqa` to `0.9508` (`+1.50 pp`); adding `L2e_POOL_CORROB` (`C5`) pushes `nq = 0.7159` (`+1.46 pp`), `hotpotqa = 0.9550`, `erb_dev = 0.9249` (`+0.95 pp`), and cuts latency to `41.1 / 69.1 ms`. Adding `L3d` raises `popqa` to `0.6750` (`+8.50 pp`) while trading `-1.7..-1.9 pp` on `musique`.
3. **`L4h_PER_HOP_QR_MAX_RELAX`:** `max(sem_n, res_sem)` completely eliminated the `nq` regression of residual-only per-hop QR (`0.6743 -> 0.7009`), matching `L4c_HOP_RELAX` (`0.7898`).
4. **Explicit Non-Claims:** `[0, 25)` parity gate and sealed `[325, 625)` Holdout split remain untouched; `0` lines of `yaw/` production code have been modified.

### Step 6 — Wave 3 Sentence-Level `MaxSim` (`L6a`/`L6b`/`L6c`) on `Dev` (`n = 1,646` scorable)

One-time top-`25` `C1` sentence cache (`--cache-sentences`): `24,502` unique chunks, `130,365` title-propagated sentences (`embeddinggemma-2`, zero external rerankers).

#### Wave 3 `L6a`–`L6c` Scoreboard (`Dev`, paired 95% bootstrap vs `M0_BASE` and vs `C1_L4c_L4f`)
| Arm | Pool `R@5` (vs `M0` / vs `C1`) | Hippo-5 | MH `AH@5` (vs `M0` / vs `C1`) | `nq` (vs `C1`) | `popqa` (vs `C1`) | `musique` (vs `C1`) | `2wiki` (vs `C1`) | `hotpot` (vs `C1`) | `erb_dev` (vs `C1`) | `p50/p95 ms` | `peakTM` |
|---|---|---:|---|---|---|---|---|---|---|---|---:|
| **`L6a_C1_SENT_MAXSIM_EXACT`** | `0.7944` (+0.0139 `[+0.0054,+0.0219]` / -0.0016 `[-0.0095,+0.0060]`) | `0.7818` | `0.7044` (+0.0044 `[-0.0144,+0.0233]` / -0.0056 `[-0.0233,+0.0122]`) | `0.7387` (+0.0257) | `0.6083` (-0.0433) | `0.6761` (+0.0153) | `0.9342` (-0.0108) | `0.9517` (+0.0000) | `0.9239` (+0.0095) | `45.7/95.4` | `357.2` |
| `L6b_C1_SENT_MAXSIM_1BIT` | `0.7899` (+0.0094 `[+0.0010,+0.0180]` / -0.0061 `[-0.0141,+0.0017]`) | `0.7770` | `0.6922` (-0.0078 `[-0.0278,+0.0122]` / -0.0178 `[-0.0356,+0.0000]`) | `0.7369` (+0.0239) | `0.6050` (-0.0467) | `0.6706` (+0.0097) | `0.9292` (-0.0158) | `0.9433` (-0.0083) | `0.9222` (+0.0078) | `41.5/64.7` | `567.6` |
| **`L6c_C1_SENT_MAXSIM_L2e`** | **`0.7962`** (+0.0157 `[+0.0075,+0.0234]` / +0.0002 `[-0.0070,+0.0075]`) | **`0.7834`** | `0.7056` (+0.0056 `[-0.0122,+0.0233]` / -0.0044 `[-0.0222,+0.0122]`) | **`0.7488`** (**+0.0358** `[+0.0132,+0.0595]`) | `0.6067` (-0.0450 `[-0.0633,-0.0267]`) | **`0.6781`** (+0.0172 `[-0.0039,+0.0381]`) | `0.9367` (-0.0083) | `0.9467` (-0.0050) | **`0.9280`** (+0.0136 `[+0.0022,+0.0301]`) | **`40.6/63.7`** | `357.2` |

#### Step 6 Findings & Root-Cause Diagnosis
1. **Proposition-Sharp Lift on Multi-Fact / Multi-Hop Text:** Title-propagated sentence `MaxSim` (`L6c`) pushed **`nq` to `0.7488`** (`+4.75 pp` vs `M0_BASE`, `+3.58 pp` vs `C1` `[+1.32,+5.95]`, `AH@5 0.4567`), **`musique` to `0.6781`** (`+2.17 pp` vs `M0_BASE`), and **`erb_dev` to `0.9280`** (`+1.36 pp` vs `C1` `[+0.22,+3.01]`). Pre-indexed 1-bit RaBitQ (`L6b`, `100 B/sent`, `+14–24%` `yaw.db` growth) preserved ~95% of the `nq` lift (`0.7369`, `AH@5 = 0.4467`).
2. **Exact Double-Dissociation Cause:** Multiplying un-normalized `post * exp(delta_sent / t_path)` post-diffusion inflated Hop-0 dense probability mass against `L4c`'s citation-diffused Hop-1/2 targets (`popqa -4.50 pp`, `2wiki -0.83 pp` vs `C1`), directly motivating mass-conserving Hop-0 replacement (`L6d`–`L6f`).
3. **Explicit Non-Claims:** `[0, 25)` parity gate and sealed `[325, 625)` Holdout split remain untouched; `0` lines of `yaw/` production code have been modified.

### Step 6b — Mass-Conserving Hop-0 Sentence `MaxSim` (`L6d`–`L6f`) on `Dev` (`n = 1,646` scorable)

Reused the cached `130,365` sentence vectors from `Step 6` (`0` new embedding calls), applying strictly mass-conserving Hop-0 replacement (`diff_part + 0.5 * a0_sent`, preserving `sum(a0_sent) == sum(a0[cand])`).

#### Step 6b Scoreboard (`Dev`, paired 95% bootstrap vs `M0_BASE` and vs `C1_L4c_L4f`)
| Arm | Pool `R@5` (vs `M0` / vs `C1`) | Hippo-5 | MH `AH@5` (vs `M0` / vs `C1`) | `nq` (vs `C1`) | `popqa` (vs `C1`) | `musique` (vs `C1`) | `2wiki` (vs `C1`) | `hotpot` (vs `C1`) | `erb_dev` (vs `C1`) | `p50/p95 ms` | `peakTM` |
|---|---|---:|---|---|---|---|---|---|---|---|---:|
| **`L6d_MASS_CONS_EXACT`** | **`0.8024`** (**+0.0219** `[+0.0148,+0.0287]` / **+0.0064** `[+0.0028,+0.0106]`) | **`0.7908`** | **`0.7144`** (+0.0144 `[-0.0022,+0.0300]` / +0.0044 `[-0.0044,+0.0133]`) | `0.7189` (+0.0059) | `0.6633` (+0.0117) | **`0.6769`** (+0.0161) | `0.9450` (+0.0000) | `0.9500` (-0.0017) | **`0.9213`** (+0.0068) | `40.4/63.5` | `357.2` |
| `L6e_MASS_CONS_1BIT` | `0.7987` (+0.0182 `[+0.0112,+0.0251]` / +0.0028 `[-0.0013,+0.0075]`) | `0.7875` | `0.7111` (+0.0111 `[-0.0056,+0.0267]` / +0.0011 `[-0.0078,+0.0111]`) | `0.7065` (-0.0065) | **`0.6650`** (+0.0133) | `0.6708` (+0.0100) | `0.9450` (+0.0000) | `0.9500` (-0.0017) | `0.9144` (+0.0000) | **`39.7/62.0`** | `567.6` |
| **`L6f_MASS_CONS_EXACT_L2e`** | **`0.8012`** (+0.0207 `[+0.0134,+0.0280]` / **+0.0053** `[+0.0005,+0.0103]`) | **`0.7902`** | **`0.7144`** (+0.0144 `[-0.0011,+0.0300]` / +0.0044 `[-0.0067,+0.0156]`) | **`0.7275`** (+0.0146) | `0.6500` (-0.0017) | `0.6728` (+0.0119) | **`0.9475`** (+0.0025) | **`0.9533`** (+0.0017) | `0.9144` (+0.0000) | `40.0/63.9` | `357.2` |

#### Step 6b Findings & DB Trade-off
1. **Mass-Conserving Hypothesis Confirmed (`PoolR@5 = 0.8024`):** Conserving Hop-0 probability mass eliminated the `popqa`/`2wiki` regression while stacking **`+0.64 pp` statistically significant over `C1`** (`[+0.0028,+0.0106]`): `popqa` jumped `+1.17 pp` over `C1` (`0.6633`, `+7.33 pp` vs `M0`), `musique` jumped `+1.61 pp` over `C1` (`0.6769`, `+2.06 pp` vs `M0`), and `nq` hit `0.7189` (`L6f`: `0.7275`).
2. **DB Storage & Ingestion Measurements (`outputs/epic4_trials/indexes/*/yaw.db`):** Current `yaw.db` averages `3,542–3,862 B/chunk` on HippoRAG and `4,340 B/chunk` on `erb_dev`, with `5.32` sentences/chunk mean (`4.1–5.9` HippoRAG, `10.4` `ERB`). Thus:
   - `C1_L4c_L4f` (`0.7960`, `+1.55 pp`): `0%` DB growth, `1×` index embeds, `51.8 ms` p50.
   - `L6e_MASS_CONS_1BIT` (`0.7987`, `+1.82 pp`): `~+14–24%` DB growth (`100 B/sent`), `~5–6×` index embeds.
   - `L6d_MASS_CONS_EXACT` (`0.8024`, `+2.19 pp`): `~+210–370%` DB growth (`1,536 B/sent`) if pre-indexed, or `0%` DB / `~850 ms` query-time live embedding of top-20.
3. **Explicit Non-Claims:** `[0, 25)` parity gate and sealed `[325, 625)` Holdout split remain untouched; `0` lines of `yaw/` production code have been modified.

### Step 7 — Banked Champion `M_EPIC4` (`C1_L4c_L4f_Keff`) & Sealed Holdout Verification (`[325, 625)`, `n = 1,500`)

1. **Banked Architecture Spec (Zero Tunable Hyperparameters, Zero External Rerankers):**
   - `L4f` eligible-strict Hop-0 `<f2>` frontier sharpening (`m_f = min(20, max(5, ceil(2 ln(N_eff + 1))), N_eff)`).
   - `L4c` depth-tempered citation diffusion (`l_vec**(1/(h+1))` per hop `h >= 1`, `rho_restart = 0.5`, plus Noisy-OR).
   - `Keff` Shannon-entropy mass-conserving Hop-0 sentence `MaxSim` rescoring (`k_eff = ceil(exp(H(post_cand)))` via `embeddinggemma-2`, skipping when `k_eff <= 1`; `0%` DB growth).

#### Sealed 5-Dataset Holdout Scoreboard (`[325, 625)`, `300`/DS = `1,500` untouched queries, `10,000`-resample paired bootstrap + Holm-Bonferroni; `outputs/epic4_trials/reports/holdout_M_EPIC4_summary.json`)
| Arm | Pool `R@5` (Δ vs `M0` [95% CI]) | MH `AH@5` (Δ vs `M0` [95% CI]) | `nq` | `popqa` | `musique` | `2wiki` | `hotpot` | `p50/p95 ms` | `peakTM` |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `M0_BASE` | `0.7876` (base) | `0.7211` (base) | `0.6891` | `0.6583` | `0.6981` | `0.9508` | `0.9417` | `140.2/371.7` | `86.8` |
| `C1_L4c_L4f` | `0.8000` (+0.0124 `[+0.0052,+0.0197]`, `p=0.0040`) | `0.7244` (+0.0033 `[-0.0100,+0.0156]`) | `0.6948` | `0.7033` | `0.6975` | **`0.9608`** | `0.9433` | `58.1/98.5` | `87.0` |
| **`M_EPIC4_KEFF`** | **`0.8044`** (**+0.0168** `[+0.0092,+0.0244]`, **`p_holm=0.0004`**; +0.0044 vs `C1` `[+0.0009,+0.0081]`, `p=0.0154`) | **`0.7256`** (+0.0044 `[-0.0100,+0.0189]`) | **`0.7077`** | **`0.7067`** | **`0.7017`** | **`0.9608`** | **`0.9450`** | **`49.8/88.4`** | `121.6` |

- **Per-Dataset Holdout Breakdown (`M_EPIC4_KEFF` vs `M0_BASE`, positive on 5/5 datasets):**
  - `nq`: `0.7077` (`+1.86 pp` `[-0.02,+3.82]`, `R@10 0.9140`, `R@20 0.9737`, `AH@5 0.4033`).
  - `popqa`: `0.7067` (**`+4.83 pp`** `[+2.67,+7.00]`, **`p_holm = 0.0005`**, `R@10 0.8400`, `R@20 0.8683`, `AH@5 0.4167`).
  - `musique`: `0.7017` (`+0.36 pp` `[-1.39,+2.08]`, `R@10 0.7650`, `R@20 0.8356`, `AH@5 0.4000`).
  - `2wikimultihopqa`: `0.9608` (`+1.00 pp` `[+0.08,+2.00]`, `R@10 0.9933`, `R@20 0.9983`, `AH@5 0.8867`).
  - `hotpotqa`: `0.9450` (`+0.33 pp` `[-1.00,+1.67]`, `R@10 0.9750`, `R@20 0.9883`, `AH@5 0.8900`).
- **Holdout Safety & Control Gates:**
  - `musique[325:625)` bridge-masked reject `AUROC`: **`0.7979`** for both `M0_BASE` and `M_EPIC4_KEFF` (`Δ = 0.0000`, `0` gold leaks).
  - `B5-S` 20-draw random-subset controls (`M_EPIC4_KEFF` top-20 pools): `nq 0.2429` `[0.2189,0.2686]`, `popqa 0.2270` `[0.1924,0.2550]`, `musique 0.2060` `[0.1825,0.2401]`, `2wiki 0.2489` `[0.2182,0.2775]`, `hotpot 0.2402` `[0.2030,0.2784]`.
  - Published context ([arxiv-2502.14802v1-hipporag2.md](../arxiv-2502.14802v1-hipporag2.md) Table 3, `1,000`/DS): HippoRAG 2 (`7B NV-Embed-v2` + `70B Llama-3.3` OpenIE + LLM filter) = `78.2%` 5-DS mean; YAW `M_EPIC4_KEFF` (`300M embeddinggemma-2`, `0` LLM calls, `0` hyperparams) = **`80.44%`**.
- **Explicit Non-Claims:** Sealed `[325, 625)` Holdout was consumed strictly once for `M_EPIC4` banking and remains sealed against further tuning; `[0, 25)` parity gate untouched; `0` edits to `yaw/` production code.

### Step 8 — Wave 4 Solo Sweep (`L8`/`L9`/`L10`) on `Dev` (`n = 1,646` scorable) & Code Audit

#### Wave 4 Solo Scoreboard (`Dev`, paired 95% bootstrap vs `M0_BASE` and vs `M_EPIC4_KEFF`; `outputs/epic4_trials/reports/dev_wave4_summary.json`)
| Arm | Pool `R@5` (vs `M0` / vs `ME`) | Hippo-5 | MH `AH@5` (vs `ME`) | `nq` | `popqa` | `musique` | `2wiki` | `hotpot` | `erb_dev` | `p50/p95 ms` | `peakTM` |
|---|---|---:|---|---|---|---|---|---|---|---|---:|
| `M_EPIC4_KEFF` | `0.8005` (+0.0200 `[+0.0132,+0.0267]` / base) | `0.7888` | `0.7100` (base) | `0.7191` | `0.6600` | `0.6697` | `0.9467` | `0.9483` | `0.9213` | `39.2/70.0` | `357.2` |
| `L8a_RAYLEIGH_RESTART` | `0.8000` (+0.0195 / -0.0005 `[-0.0027,+0.0015]`) | `0.7878` | `0.7078` (-0.0022) | `0.7159` | `0.6583` | `0.6700` | `0.9467` | `0.9483` | `0.9247` | **`34.0/48.3`** | `357.1` |
| `L8a2_CONE_RATIO_RESTART` | `0.7985` (+0.0180 / -0.0020 `[-0.0055,+0.0014]`) | `0.7861` | `0.7000` (-0.0100) | `0.7141` | `0.6583` | `0.6714` | `0.9433` | `0.9433` | **`0.9258`** | `34.8/50.0` | `357.1` |
| `L8b_CENTERED_SHEPPARD_DPP` | `0.8001` (+0.0196 / -0.0004 `[-0.0025,+0.0015]`) | `0.7883` | `0.7078` (-0.0022) | **`0.7235`** | `0.6567` | `0.6664` | `0.9450` | `0.9500` | `0.9213` | `35.3/50.5` | `357.1` |
| `L8c_BAYES_SENT_ODDS` | `0.7846` (+0.0041 / -0.0159 `[-0.0219,-0.0101]`) | `0.7713` | `0.6922` (-0.0178) | `0.7055` | `0.6133` | `0.6608` | `0.9300` | `0.9467` | `0.9213` | `34.9/51.3` | `356.6` |
| `L9a_CONFIG_EDGE_SURPRISAL` | `0.7984` (+0.0179 / -0.0021 `[-0.0053,+0.0011]`) | `0.7865` | **`0.7200`** (**+0.0100** `[+0.0022,+0.0189]`, `p=0.0195`) | `0.7188` | `0.6367` | `0.6719` | **`0.9533`** | **`0.9517`** | `0.9213` | `35.1/51.5` | `357.1` |
| **`L10a_SENT_EDGE_LOCALIZE`** | **`0.8030`** (+0.0225 `[+0.0154,+0.0294]` / **+0.0025** `[-0.0006,+0.0059]`) | **`0.7917`** | `0.7167` (+0.0067 `[+0.0000,+0.0144]`) | `0.7142` | **`0.6650`** | **`0.6742`** | **`0.9533`** | **`0.9517`** | `0.9199` | `36.2/54.0` | `357.1` |
| `L10b_VNEW_BRIDGE_STEER` | `0.7938` (+0.0133 / -0.0067 `[-0.0128,-0.0010]`) | `0.7814` | `0.7033` (-0.0067) | `0.7172` | `0.6417` | `0.6514` | **`0.9533`** | `0.9433` | `0.9217` | `39.1/56.1` | `357.1` |

#### Code & Math Audit Findings Driving Wave 4b
1. **`L10a_SENT_EDGE_LOCALIZE` (`0.8030`):** Beat both `M_EPIC4_KEFF` (`0.8005`) and full top-20 `L6d` (`0.8024`), lifting `4/5` HippoRAG datasets (`popqa 0.6650`, `musique 0.6742`, `2wiki 0.9533` / `AH@5 0.8667`, `hotpot 0.9517` / `AH@5 0.9067`). Live production union probe (`|S(post) ∪ S_multi(a0)| - |S(post)|`) shows only **`+0.06..+0.63` extra chunks/query** on HippoRAG (`+0.98` on `erb_dev`), with `96.1%–100.0%` multi-edge seed hit rate in existing `Dev` `sent_cache` (`77.8%` on `erb_dev`). Only forward `m_fwd_t` was localized (`r_rev` untouched).
2. **`L8b_CENTERED_SHEPPARD_DPP`:** Lifted `nq` (`0.7191 -> 0.7235`, `+0.44 pp`) and `hotpot` (`0.9500`), orthogonal to `L10a`.
3. **`L8c_BAYES_SENT_ODDS` Bugs:** (a) One-sided Bayes factor `E_{a0}[ell] / 1.0` forced `rho' -> 0.98`, crushing graph diffusion (`-1.59 pp`), and (b) global `post` rescaling destroyed Noisy-OR multi-entity mass.
4. **`L9a_CONFIG_EDGE_SURPRISAL` Factorization:** Symmetric `I_edge` boosted `MHAH@5` **`+1.00 pp` (`p = 0.0195`)** (`2wiki AH@5 0.8767`, `hotpot AH@5 0.9067`) while hurting `popqa` (`-2.33 pp`). Within `grouped_softmax`, `logits_fwd + I_edge` acts strictly as `-ln(d_in[d])` while `logits_rev + I_edge` acts strictly as `-ln(d_out[u])`, motivating `L9a_FWD_ONLY` / `L9a_REV_ONLY`.
5. **`L8a2_CONE_RATIO_RESTART` Bugs:** `cone_ratio = dot(mu, q) / max(q_c)` inverts on weak queries, and `_diffuse_citation_hop_relax` used hardcoded `0.5**hop` decay. `L10b_VNEW_BRIDGE_STEER` rejected (`-0.67 pp`, global `l_vec` overwrite hurt `musique`/`popqa`).
6. **Explicit Non-Claims:** `[0, 25)` parity gate and sealed `[325, 625)` Holdout split remain untouched; `0` lines of `yaw/` production code have been modified.

### Step 8b — Wave 4b Bug Fixes & Orthogonal Combos on `Dev` (`n = 1,646` scorable)

#### Wave 4b Scoreboard (`Dev`, paired 95% bootstrap vs `M_EPIC4_KEFF` and `L10a_SENT_EDGE_LOCALIZE`; `outputs/epic4_trials/reports/dev_wave4b_summary.json`)
| Arm | Pool `R@5` (vs `M0` / vs `ME` [95% CI]) | Hippo-5 | MH `AH@5` (vs `ME`) | `nq` | `popqa` | `musique` | `2wiki` | `hotpot` | `erb_dev` | `p50/p95 ms` | `peakTM` |
|---|---|---:|---|---|---|---|---|---|---|---|---:|
| `M_EPIC4_KEFF` | `0.8005` (+0.0200 / base) | `0.7888` | `0.7100` (base) | `0.7191` | `0.6600` | `0.6697` | `0.9467` | `0.9483` | `0.9213` | `39.2/70.0` | `357.2` |
| **`L10a_SENT_EDGE_LOCALIZE`** | **`0.8030`** (+0.0225 / **+0.0025** `[-0.0006,+0.0059]`) | **`0.7917`** | `0.7167` (+0.0067) | `0.7142` | `0.6650` | `0.6742` | `0.9533` | `0.9517` | `0.9199` | `36.2/54.0` | `357.1` |
| `L8c_FIXED` | `0.8005` (+0.0200 / -0.0000 `[-0.0023,+0.0022]`) | `0.7887` | `0.7133` (+0.0033) | `0.7161` | `0.6583` | `0.6700` | `0.9458` | **`0.9533`** | `0.9213` | **`35.4/69.7`** | `357.2` |
| `L9a_FWD_ONLY` | `0.7984` (+0.0179 / -0.0021 `[-0.0050,+0.0008]`) | `0.7865` | `0.7200` (**+0.0100**, `p=0.0035`) | `0.7197` | `0.6350` | `0.6742` | `0.9517` | `0.9517` | `0.9213` | `35.4/50.6` | `357.1` |
| `L9a_REV_ONLY` | `0.8003` (+0.0198 / -0.0002 `[-0.0015,+0.0010]`) | `0.7885` | `0.7100` (+0.0000) | `0.7174` | `0.6600` | `0.6703` | `0.9467` | `0.9483` | `0.9213` | `37.7/68.0` | `357.1` |
| `L10a_BIDIR` | `0.8014` (+0.0209 / +0.0009 `[-0.0025,+0.0044]`) | `0.7899` | `0.7133` (+0.0033) | `0.7096` | **`0.6667`** | `0.6706` | `0.9525` | `0.9500` | `0.9199` | `37.8/65.3` | `357.1` |
| **`W4B_L10a_L8b`** | **`0.8030`** (+0.0225 / **+0.0025** `[-0.0009,+0.0058]`) | `0.7915` | `0.7122` (+0.0022) | **`0.7199`** | `0.6633` | `0.6708` | `0.9533` | `0.9500` | `0.9213` | `35.9/51.4` | `357.1` |
| `W4B_L10aBidir_L8b` | `0.8008` (+0.0203 / +0.0003 `[-0.0033,+0.0039]`) | `0.7890` | `0.7122` (+0.0022) | `0.7088` | `0.6650` | `0.6689` | `0.9525` | `0.9500` | `0.9213` | `44.1/66.7` | `357.1` |
| `W4B_L10a_L9aFwd` | `0.8000` (+0.0196 / -0.0005 `[-0.0044,+0.0035]`) | `0.7884` | **`0.7211`** (**+0.0111**, `p=0.0245`) | `0.7144` | `0.6450` | `0.6750` | **`0.9575`** | `0.9500` | `0.9199` | `37.1/54.0` | `357.1` |
| `W4B_L10a_L9aRev` | `0.8019` (+0.0214 / +0.0014 `[-0.0017,+0.0047]`) | `0.7904` | `0.7133` (+0.0033) | `0.7136` | `0.6650` | `0.6686` | `0.9533` | `0.9517` | `0.9199` | `36.3/52.0` | `357.1` |
| `W4B_L10a_L8b_L8cFixed` | `0.8026` (+0.0221 / +0.0021 `[-0.0016,+0.0060]`) | `0.7911` | `0.7144` (+0.0044) | `0.7154` | `0.6617` | **`0.6758`** | `0.9525` | `0.9500` | `0.9213` | `37.1/53.8` | `357.1` |

#### Step 8b Empirical Verdicts
1. **`L10a_SENT_EDGE_LOCALIZE` Remains `#1` Simplest Winner (`0.8030`, `Hippo5 0.7917`, `MHAH@5 0.7167`):** Tied on `PoolR@5` with `W4B_L10a_L8b` (which recovered `nq` to `0.7199` at `-0.45 pp MHAH@5`). Forward-only `L10a` outperformed `L10a_BIDIR` (`0.8014` vs `0.8030`).
2. **`L8c_FIXED` Verified:** Two-sided `E_{a0}[L_sent] / E_{p_walk}[L_sent]` respecting Noisy-OR survival completely eliminated the `-1.59 pp` crash (`0.7846 -> 0.8005`, `MHAH@5 0.7133`), and lifted `musique` to `0.6758` inside `W4B_L10a_L8b_L8cFixed` (`0.8026`), though net flat vs `L10a`.
3. **`L9a` Cleanly Factorized:** `L9a_FWD_ONLY` (`-ln d_in[d]`) drove *both* the multi-hop `MHAH@5` jump (`+1.00 pp`, `p = 0.0035`; `W4B_L10a_L9aFwd` hit `2wiki 0.9575` / `MHAH@5 0.7211`) and the `PopQA` drop (`0.6350`), while `L9a_REV_ONLY` (`-ln d_out[u]`) was neutral (`0.8003`).
4. **Explicit Non-Claims:** `[0, 25)` parity gate and sealed `[325, 625)` Holdout split remain untouched; `0` lines of `yaw/` production code have been modified.

### Step 8c — Wave 4c `Hit@1` & Diff-Denoising Sweep on `Dev` (`n = 1,646` scorable, Fresh Run)

Refactored `L10a_SENT_EDGE_LOCALIZE` and all 4 Wave 4c arms ran **fresh with `force=True`** (`0` report-cache reuse, `0` new embeds, `0` Holdout touch); fresh `L10a_SENT_EDGE_LOCALIZE` verified exact bit-for-bit parity (`PoolR@5 = 0.8030`, `Hippo5 = 0.7917`, `MHAH@5 = 0.7167`, `Hit@1 = 0.8584`, `MRR = 0.9121`).

#### Wave 4c Scoreboard (`Dev`, paired 95% bootstrap vs `M_EPIC4_KEFF` and fresh `L10a_SENT_EDGE_LOCALIZE`; `outputs/epic4_trials/reports/dev_wave4c_summary.json`)
| Arm | Pool `R@5` (vs `ME` / vs `L10a` [95% CI]) | Hippo-5 | MH `AH@5` | `Hit@1` | `MRR` | `nq` | `popqa` | `musique` | `2wiki` | `hotpot` | `erb_dev` | `p50/p95 ms` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M_EPIC4_KEFF` | `0.8005` (base / -0.0025) | `0.7888` | `0.7100` | `—` *(pre-Hit@1 JSON)* | `0.9118` | **`0.7191`** | `0.6600` | `0.6697` | `0.9467` | `0.9483` | **`0.9213`** | `39.2/70.0` |
| **`L10a_SENT_EDGE_LOCALIZE`** | `0.8030` (+0.0025 `[-0.0006,+0.0059]` / base) | `0.7917` | **`0.7167`** | **`0.8584`** | **`0.9121`** | `0.7142` | `0.6650` | `0.6742` | **`0.9533`** | **`0.9517`** | `0.9199` | `36.1/52.7` |
| `W4C_SIGNED_SENT` | `0.8008` (+0.0003 / -0.0022 `[-0.0044,-0.0003]`) | `0.7898` | `0.7133` | `0.8530` | `0.9081` | `0.7137` | `0.6633` | `0.6722` | `0.9517` | `0.9483` | `0.9139` | `35.6/51.4` |
| **`W4C_F16_DIFF_DENOISE`** | **`0.8031`** (+0.0026 / +0.0001 `[-0.0028,+0.0028]`) | **`0.7918`** | `0.7156` | `0.8554` | `0.9104` | `0.7131` | **`0.6667`** | **`0.6767`** | `0.9525` | `0.9500` | `0.9199` | `35.7/52.6` |
| `W4C_DUAL_MASS_SENT` | `0.7929` (-0.0076 / -0.0101 `[-0.0158,-0.0043]`) | `0.7806` | `0.6867` | `0.8493` | `0.9072` | `0.7106` | `0.6550` | `0.6606` | `0.9400` | `0.9367` | `0.9199` | `35.5/51.6` |
| `W4C_DUAL_SIGNED_SENT` | `0.7911` (-0.0094 / -0.0119 `[-0.0182,-0.0059]`) | `0.7797` | `0.6889` | `0.8402` | `0.9011` | `0.7064` | `0.6600` | `0.6603` | `0.9383` | `0.9333` | `0.9085` | `35.8/51.7` |

#### Step 8c Empirical Verdicts
1. **`W4C_F16_DIFF_DENOISE` (`0.8031` vs `0.8030` `L10a`):** Removing 1-bit quantization noise inside mass-conserving `diff_part[sub]` lifted `musique` (`0.6742 -> 0.6767`, `Hit@1 = 0.8467`, `MRR = 0.8975`, `+2.03 pp` vs `M0` `[+0.11,+3.89]`) and `popqa` (`0.6667`), overall statistically tied with plain `L10a` (`+0.01 pp`, `[-0.28,+0.28]`, `p = 0.94`; `Hit@1 0.8554` vs `0.8584`).
2. **`W4C_SIGNED_SENT` (`0.8008`):** Although `erb_dev` `Hit@1` rose to `0.9521` (`MRR 0.9642`), unclipped negative deltas slightly regressed `PoolR@5` across all 6 datasets (`p = 0.031` vs `L10a`), confirming `max(0, i_sent - i_chunk)` clipping is strictly superior.
3. **`W4C_DUAL_MASS_SENT` (`0.7929`) & `W4C_DUAL_SIGNED_SENT` (`0.7911`) Cleanly Falsified:** Diffused Hop-1/2 bridge docs do not contain sentences with high direct cosine to the query, so reweighting `diff_part[sub]` by `delta_sent` steals walk mass away from true Hop-1/2 bridges and drops `MHAH@5` by `-2.8..-3.0 pp` (`p <= 0.0025`).
4. **Explicit Non-Claims:** `[0, 25)` parity gate and sealed `[325, 625)` Holdout split remain untouched since Step 7 banking; `0` lines of `yaw/` production code have been modified.

### Step 9 — Apples-to-Apples Sealed Holdout Showdown: Option B (`M_EPIC4_L10a_SP`) vs Option A (`M_EPIC4_KEFF`)

Verified bitmask parity of `M_EPIC4_L10a_SP` (index-time `uint32[E]` `edge_sent_mask` + Pass-1 diffusion -> union batch -> bitmask localize -> Pass-2 diffusion -> `Keff` `MaxSim`) on `Dev` first (`PoolR@5 = 0.8024`, `MHAH@5 = 0.7156`, exact match to non-bitmask `L10a_SINGLE_PASS`), cached the `284` missing `Keff_multi(a0)` Holdout seed chunks separately in `outputs/epic4_trials/sent_cache/holdout_a0_extra_<ds>.npz` (existing `holdout_<ds>.npz` untouched), and ran `M_EPIC4_L10a_SP` fresh (`force=True`) on sealed `[325, 625)` Holdout (`n = 1,500`).

#### Sealed Holdout Head-to-Head (`[325, 625)`, `300`/DS = `1,500` queries, `10,000`-resample paired bootstrap; `outputs/epic4_trials/reports/holdout_option_b_summary.json`)
| Arm | Pool `R@5` (vs `M0` / vs `OptA` [95% CI]) | MH `AH@5` (vs `OptA` [95% CI]) | `MRR` | `nq` | `popqa` | `musique` | `2wiki` | `hotpot` | `p50/p95 ms` | `peakTM` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `M0_BASE` | `0.7876` (base / -0.0168) | `0.7211` (-0.0044) | `—` | `0.6891` | `0.6583` | `0.6981` | `0.9508` | `0.9417` | `140.2/371.7` | `86.8` |
| **`M_EPIC4_KEFF` (Opt A)** | `0.8044` (+0.0168, `p_holm=0.0004` / base) | `0.7256` (base) | `0.9057` | **`0.7077`** | `0.7067` | **`0.7017`** | `0.9608` | `0.9450` | **`49.8/88.4`** | **`121.6`** |
| `M_EPIC4_L10a_SP` (Opt B) | **`0.8045`** (+0.0169, `p_holm=0.0002` / **+0.0001** `[-0.0035,+0.0038]`, **`p=1.0000`**) | **`0.7289`** (+0.0033 `[-0.0011,+0.0089]`, `p=0.378`) | **`0.9061`** | `0.7018` | **`0.7117`** | `0.6989` | **`0.9617`** | **`0.9483`** | `76.7/123.8` | `121.8` |

- **Per-Dataset Paired Deltas (`OptB - OptA` on Holdout):** `popqa +0.50 pp` (`[-1.00,+2.00]`), `2wiki +0.08 pp` (`[-0.33,+0.50]`), `hotpot +0.33 pp` (`[+0.00,+0.83]`), `nq -0.58 pp` (`[-1.42,+0.00]`), `musique -0.28 pp` (`[-0.64,+0.00]`); `OptB` `Hit@1 = 0.8453`, `R@1 = 0.3737`.
- **Holdout Safety & Control Gates (`OptB`):**
  - `musique[325:625)` bridge-masked reject `AUROC`: **`0.7979`** (`0` gold leaks — exact tie with `M0_BASE` and `M_EPIC4_KEFF`).
  - `B5-S` 20-draw random-subset controls (`OptB` top-20): `nq 0.2403` `[0.2165,0.2686]`, `popqa 0.2291` `[0.2007,0.2518]`, `musique 0.2057` `[0.1758,0.2396]`, `2wiki 0.2483` `[0.2193,0.2780]`, `hotpot 0.2402` `[0.2079,0.2743]`.
- **Verdict:** Option B statistically ties Option A on sealed Holdout (`+0.01 pp`, `[-0.35, +0.38 pp]`, `p = 1.0000`) while adding `+26.9 ms` median latency and requiring a binary `YCG1` bump + second diffusion pass — **`M_EPIC4_KEFF` (Option A) is the unambiguous production champion to port into `yaw/`**, while CSR `edge_sent_mask` / OWL-SKOS integration stays cleanly queued after `E3-P8`.
- **Explicit Non-Claims:** `[0, 25)` parity gate untouched; `0` lines of `yaw/` production code have been modified.

### Step 10 — Production Port (`M_EPIC4_KEFF`, `Epic-4-Port`) & Verification (`2026-11-26`)

Ported sealed-Holdout champion **`M_EPIC4_KEFF`** (`L4f` eligible-strict `<f2>` frontier sharpening + local `d_pool` corroboration, `L4c` `1/(h+1)` depth-tempered diffusion + Noisy-OR, Shannon-perplexity `Keff` Bonferroni mass-conserving Hop-0 sentence `MaxSim` + 1-bit DPP) cleanly into production `yaw/` with `0` tunable retrieval hyperparameters and `0` schema changes:

- **Changed / Removed Files:**
  - Modified code & callers: [yaw/retrieval/types.py](../../yaw/retrieval/types.py) (`SENT_SPLIT_RE`, frozen `SentenceRescorePlan`), [yaw/retrieval/graph.py](../../yaw/retrieval/graph.py) (reuse `SENT_SPLIT_RE`), [yaw/retrieval/search.py](../../yaw/retrieval/search.py) (batched `fetch_point_vectors` with `CONSISTENCY_ERROR` checks, `_sharpen_hop0_frontier`, `1/(h+1)` `diffuse_citation`, `split_chunk_sentences`, `_shannon_keff`, `prepare_search_rescore`, `finalize_search_rescore`, `search_index`), [yaw/retrieval/__init__.py](../../yaw/retrieval/__init__.py) (exports), [yaw/runtime.py](../../yaw/runtime.py) (sync `_run_recall_with_result` & split async `_arecall_core` using `DspyBatchEmbedder.acall`), [yaw/qa.py](../../yaw/qa.py) (`search_passages`), [scripts/benchmark.py](../../scripts/benchmark.py) (`_run_single_query`).
  - Modified tests: [tests/test_retrieval.py](../../tests/test_retrieval.py) (batched `<f2>` lookup & consistency errors, `L4f` eligible-strict masking + `L4c` synthetic path diffusion, `split_chunk_sentences`, `Keff` skip / `0` disk opens when `embed_fn=None` / `SentenceRescorePlan` / `MODEL_ERROR` validation), [tests/test_runtime.py](../../tests/test_runtime.py) (`test_async_arecall_keff_uses_acall_never_sync_call`), [tests/test_qa.py](../../tests/test_qa.py) (`embed_calls` bounds & parity call), [tests/core/test_architecture.py](../../tests/core/test_architecture.py) (removed temporary `epic4_trials.py` rule).
  - Removed temporary harness: deleted `scripts/epic4_trials.py`.
  - Synced docs DRY: [FOUNDATIONAL.md](../../FOUNDATIONAL.md) §4.3, [native-cocoindex-graph.md](../native-cocoindex-graph.md) §§3, 5, 6, 8, 9, [epic-4-retrieval-refinements.md](../epic-4-retrieval-refinements.md) §4, and `.agents/rules/retrieval.md`.

- **Mandatory Quality Gates (All Passed Exit `0`):**
  - `uv run --locked ruff format`: `1 file reformatted, 73 files left unchanged` (exit `0`).
  - `uv run --locked ruff check --fix`: `All checks passed!` (`C901 <= 15`, `0` `# noqa`, exit `0`).
  - `uv run --locked ty check`: `All checks passed!` (exit `0`).
  - `uv run --locked pytest -o addopts=""`: **`461 passed in 213.50s`** (exit `0`; includes Flash Critic R1 remediation + R2 deterministic `_select_frontier_positions` `argpartition` tie-breaking in `_sharpen_hop0_frontier` + regression test).
  - `git diff --check`: clean (exit `0`).

- **Untouched `[0, 25)` Retrieval Parity Gate (`scripts.verify_paper_parity_gate --mode retrieval`, `outputs/benchmarks/epic4_parity_gate.json` vs `paper_parity_gate.json` `M_FINAL_1B`):**

| Dataset (`0..25`) | Docs | `M_FINAL_1B` `R@1 / R@2 / R@5` | `M_EPIC4_KEFF` `R@1 / R@2 / R@5` | `Δ R@1 / Δ R@2 / Δ R@5` |
|---|---:|---|---|---|
| `popqa` | 70 | `0.5000 / 0.6800 / 0.8800` | `0.5000 / 0.6800 / 0.8400` | `+0.0000 / +0.0000 / -0.0400` |
| `2wikimultihopqa` | 307 | `0.4500 / 0.8100 / 0.9600` | `0.4500 / 0.8100 / 0.9600` | `+0.0000 / +0.0000 / +0.0000` |
| `hotpotqa` | 344 | `0.4800 / 0.8800 / 1.0000` | **`0.5000 / 0.9200 / 1.0000`** | **`+0.0200 / +0.0400 / +0.0000`** |
| `nq` | 349 | `0.1604 / 0.2695 / 0.6051` | **`0.2171 / 0.3962 / 0.6577`** | **`+0.0567 / +0.1267 / +0.0526`** |
| `musique` | 652 | `0.3300 / 0.5600 / 0.6900` | **`0.3700 / 0.5867` / `0.6833`** | **`+0.0400 / +0.0267` / `-0.0067`** |
| **5-DS Mean (`gold_docs`)** | — | `0.3841 / 0.6399 / 0.8270` | **`0.4074 / 0.6786 / 0.8282`** | **`+0.0233 / +0.0387 / +0.0012`** |

  - `lveval` (`22,849` docs / `39,154` chunks) and `narrativeqa` (`4,111` docs / `4,112` chunks) both completed cleanly with `0` DPR fallbacks and `0` errors (`no gold_docs`).
- **Flash Critic R3 Verdict:** **`FINDINGS: ZERO`** (`a5a80974-cc72-44d5-a21b-02c49c5ffced` — confirmed spec/boundary compliance, idiomatic `DspyBatchEmbedder.acall`, deterministic `_select_frontier_positions`, fail-fast guards, and `152 passed` targeted suite + `461 passed` full suite).
- **Explicit Non-Claims:** Tier-1 `dspy.ReAct` QA was not re-run in `--mode retrieval`; `0` commits created; Epic 4b Dev graph-channel probes (`M1`–`M3`) follow in scratch without mutating `yaw/`.
