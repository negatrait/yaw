# Benchmarks, QA Harness & Scale Telemetry

| Relation | Links |
| --- | --- |
| Owns code | `yaw/datasets/*.py`, `yaw/qa.py`, `yaw/optimize/*.py` |
| Rules | [FOUNDATIONAL.md](../FOUNDATIONAL.md), [AGENTS.md](../AGENTS.md) |
| Peers | [architecture.md](architecture.md), [retrieval-math.md](retrieval-math.md), [roadmap.md](roadmap.md) |

## 1. Tier-1 QA & 4-Stage GEPA Optimization (`yaw/qa.py`, `yaw/optimize/`)

- **Thin `YawRuntime`-Delegated `dspy.ReAct` QA (`yaw/qa.py`):** Zero `dspy.Module` / `dspy.BaseLM` / `dspy.Adapter` subclasses. Declares OpenAI-compatible function calling via `create_lm` (`yaw/wiki/scout.py`, `dspy.lm15.register_provider`), enforces `tool_choice="required"`, samples at `temperature=1.0`, wraps `read_react_dspy_artifact` + `is_abstain_reply`, and builds 4 closure-bound tools (`yrt.build_dspy_tools`: `search_passages` running `recall_payload_sync` directly on worker thread, `lexical_grep`, `expand_neighbors`, `read_chunk`). `aask_runtime` admits runs upfront under `admit_qa_run` (unified `active_queries` under `state_lock` + `async_lm_sem`) with an upfront `EMPTY_INDEX` check, and `ask_question` validates and hydrates every inline `[chunk_id=<int>]` citation against `seen_scores`, the post-episode live `RetrievalIndex` (unless an explicit `index_snapshot` override is passed), and live `wiki:` disk freshness (`CONSISTENCY_ERROR` on drift, `0` SQLite writes during QA).
- **4-Stage Sequential GEPA (`yaw/optimize/`, `yaw optimize dspy [--stage {all|scout|qa}] [--fresh]`):** Runs inside one isolated canonical `runtime_lifespan(run_cfg, live=True, ready_timeout=None, file_lock=lock)` session (`optimize_yaw.db`, `optimize_scout.json`, `optimize_program.json`, `optimize_coco/coco_lmdb`, default `opt_dir / "optimize_wiki"`):
  1. **Stage 1 (`collect_split_scout_examples`):** Tier-0 `recall_core_sync(..., top_k=5, include_wiki=False)` across `trainset` and `valset`, scoring `pass1_r5` over primary non-stale non-`wiki:` `top5` passages while gating candidate selection strictly on production `should_queue_scout` and hydrating up to 15 rank 6–20 tail candidates (`trainset` and `valset` strictly separated).
  2. **Stage 2 (`_run_gepa_compile`):** Compiles bare `dspy.ReAct(ScoutCardSignature)` (`build_scout_predictor` over `yrt.build_dspy_tools(..., allow_scout=False, include_title=True)`, `SCOUT_MAX_ITERS = 10`, `tool_choice="required"`) via native `dspy.GEPA` (`InstructionProposalSignature` + `scout_gepa_metric`: `ABSTAIN` gating, `evaluate_scout_prediction`, full-corpus Gold-Document Set F1, `CitationGraph` edge hit, length-invariant Shannon DF vocab bridge, and query capture), saving `.yaw/compiled_scout.json` (`optimize_scout.json`).
  3. **Stage 3 (`warm_trainset_wiki`):** Calls `reload_scout_predictor`, runs live `recall_payload_sync(..., top_k=20, allow_scout=True)` on `trainset` only (`valset` never writes cards, keeping Stage 4 order-invariant), awaits `wait_for_scout_idle`, and logs Pass-1 vs Pass-2 `trainset` primary `Recall@5` (`recall_core_sync(..., top_k=5, include_wiki=False)` + `r5_primary_texts`).
  4. **Stage 4 (`_run_gepa_compile`):** Compiles bare `dspy.ReAct(QASignature)` (`yrt.build_dspy_tools(..., allow_scout=False)`) via native `dspy.GEPA` over the warmed `RetrievalIndex`, saving `.yaw/compiled_program.json` (`optimize_program.json`) and `dspy_gepa_audit.json` (enriched by `yaw/optimize/runner.py` with compact bounded `failure_traces`: `stage`, `query`, `score`, `abstain_reason`, `pass2_delta_r5`, `kb_cost`, and `missing_gold_docs`).
- **Singleton `[0, 5+1)` Disjoint GEPA Split (`yaw/datasets/`):** `select_disjoint_dev_indices(bundle, train_count=5, val_count=1)` + `parse_dataset_slice_spec` (`<dataset>@disjoint:<train>:<val>`) select `enterprise_rag_bench_dev` (`135 + 27`), `narrativeqa` Stories `0`/`1` (`5 + 1`, scoping only selected story docs when `full_corpus=False`), and lowest-index singleton components (`0` shared gold docs with `train`, `val`, or remaining `994 / 1,000` queries) on `musique`, `nq`, `popqa`, `hotpotqa`, and `2wikimultihopqa`. The default joined split yields **`165 train + 33 val = 198`** (`<= 35` GEPA val threshold) while leaving **`99.4%` (`994 / 1,000`)** of every full `1,000`-query benchmark 100% gold-doc-disjoint (with `HELD_OUT_DATASETS` guarded unless explicit `@disjoint`).

## 2. Reproducible Benchmark Commands (`scripts/`)

```powershell
uv run --locked python -m scripts.download_datasets [--dataset all]
uv run --locked python -m scripts.benchmark --dataset sample --mode retrieval [--passes 2] [--disjoint]
uv run --locked python -m scripts.watchdog --once [--artifact-dir PATH]
```

- `scripts/benchmark.py` boots isolated `runtime_lifespan(idx_cfg, live=True, ready_timeout=None)` for `mode in ("retrieval", "eval", "all")` (`mode="retrieval"` sets `enable_scout=False` unless `--passes > 1` or `--enable-scout` is passed; `mode="embeddings"` runs embedder probes directly without `runtime_lifespan`).
- `--passes N` drains queued scout cards via `wait_for_scout_idle(rt)` between passes and emits `pass_history` plus `pass_delta` (Pass-1 -> Final lift across `Recall@{1,2,5}`, `ExactMatch`, `F1`, and `num_wiki_docs`); `--disjoint` excludes the exact `select_disjoint_dev_indices(bundle, 5, 1)` dev indices from full-corpus benchmarks.
- `scripts/benchmark.py` computes both float16 DPR (`standard_dpr`, bounded `65,536`-row `_score_dpr_batched`, exact `(score DESC, pos ASC)` tie-breaking, `< 300 MiB` peak vs. stacking full `(N, D)` dense matrices in RAM) and native SQLite `bm25(chunk_fts)` + DPR Reciprocal Rank Fusion (`hybrid_rrf`, `k=60`, `pool_k=recall_pool_k(20)=80`, `hydrate_ranked_passages(..., top_k=20, include_island=True)`), recording `hybrid_rrf`, `delta_vs_rrf`, and per-query `rrf_recall` alongside `ExactMatch` / `F1` / `Recall@{1,2,5,10,20}`. `scripts/render_retrieval_benchmarks_svg.py` regenerates `docs/assets/retrieval_benchmarks.svg` from those `report.json` artifacts.
- `scripts/evaluation.py` provides pure parity, statistical, Pareto, and integrity checks (`evaluate_benchmark_gate`, `paired_bootstrap_ci`, `paired_bootstrap_test`, `holm_bonferroni`, `evaluate_pareto_promotion_gate`, `run_b5_random_controls`, `check_benchmark_integrity`) over caller-supplied `gate_spec` dicts (such as `yaw/baselines.json` via `yaw.datasets.BASELINES`); `paired_bootstrap_test` returns deterministic `mean_delta`, 95% bootstrap CI (`ci_low`, `ci_high`), and one-sided sign-flip `p_value` for exit-gate verification.

## 3. Verified Measurements

### Adaptive Graph Retrieval — `G3` Cellular Sheaf Forest + Conditioned `E1e` (`4,970` Qs, Confirmatory Disjoint)
Evaluated on shipped **`G3`** (Stage I 4-bit `.ivf` + Beta-tail LUTs + `F1a` phrase/`NEAR/8` excess-IDF spans + `H0a64` centered frontier, `P2c` retired; Stage II `P3a` probed-support $T_u \mathbb{S}^{D-1}$ tangent steering + `L4c` Noisy-OR cyclic diffusion; Stage III `D1` `tv_scale` orthogonal residual ray + `H_hyper` dynamic hyperedges + `G3` 14-plane `AG(3,2)` Cellular Sheaf explanatory forest over `Z_chunk` SVD / Kron-closed FWHT `Walk` / FWHT `Lex` seeding `prefix_pos` into conditioned `E1e` Boolean-lattice greedy set cover; `embed_calls/Q == 1`, `0` `Keff`, `0` 1-bit `rabitq_index`) under `--mode retrieval --full-corpus --disjoint --no-enable-scout` (`embeddinggemma-2` 768-dim, `994` gold-doc-disjoint queries/dataset = `4,970` total across `45,895` docs / `49,787` chunks, `k_mean = 20.0 (20, 20)` under explicit `top_k=20`, `integrity.passed = true`, `dpr_fallback_count = 0`, idle `yaw.db-wal = 0 B`):

![YAW G3 4,970-Query Disjoint Benchmark](assets/retrieval_benchmarks.svg)

| Dataset (`docs`) | Chunks | `R@1` | `R@2` | `R@5` | `R@10` | `R@20` | `RRF R@5 / R@20` | `DPR R@5 / R@20` | `k_mean` (`p50`, `max`) | `MRR*` | `AllGold` | E2E `p50 / p95` (ms) | `idx / eval` (s) | Disk `B/chunk` (`SQLite + .ivf`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2wikimultihopqa` (`6,119`) | `6,980` | `0.4313` | `0.7812` | `0.9525` | `0.9874` | `0.9955` | `0.7095 / 0.7857` | `0.7118 / 0.7872` | `20.0` (`20`, `20`) | `0.9899` | `0.9859` | `64.0 / 79.7` | `5.50 / 144.39` | `4,136.17` (`3,654.71 + 481.46`) |
| `hotpotqa` (`9,811`) | `10,785` | `0.4623` | `0.8385` | `0.9552` | `0.9769` | `0.9869` | `0.8793 / 0.9653` | `0.9034 / 0.9628` | `20.0` (`20`, `20`) | `0.9569` | `0.9748` | `70.8 / 87.7` | `7.95 / 189.90` | `4,107.35` (`3,637.22 + 470.13`) |
| `musique` (`11,656`) | `12,511` | `0.3241` | `0.5104` | `0.6934` | `0.7794` | `0.8369` | `0.5532 / 0.7191` | `0.5388 / 0.7098` | `20.0` (`20`, `20`) | `0.8701` | `0.6378` | `91.9 / 181.7` | `9.35 / 219.91` | `3,969.83` (`3,504.08 + 465.75`) |
| `nq` (`9,633`) | `9,633` | `0.2411` | `0.4175` | `0.6961` | `0.9372` | `0.9802` | `0.6488 / 0.9761` | `0.6934 / 0.9769` | `20.0` (`20`, `20`) | `0.7921` | `0.9487` | `73.5 / 85.9` | `8.73 / 174.31` | `4,329.79` (`3,857.89 + 471.90`) |
| `popqa` (`8,676`) | `9,878` | `0.3612` | `0.4567` | `0.6685` | `0.8370` | `0.8742` | `0.4945 / 0.5714` | `0.5025 / 0.5936` | `20.0` (`20`, `20`) | `0.8381` | `0.7505` | `80.8 / 119.5` | `7.20 / 170.90` | `4,009.04` (`3,535.80 + 473.24`) |
| **Macro / Weighted** | **`49,787`** | **`0.3640`** | **`0.6009`** | **`0.7931`** | **`0.9036`** | **`0.9347`** | `0.6571 / 0.8035` | `0.6700 / 0.8061` | **`20.0`** (`20`, `20`) | **`0.8894`** | **`0.8595`** | **`74.1 / 121.7`** (`64.0–91.9 / 79.7–181.7`; macro `76.20 / 110.90`) | **`38.73 / 899.41`** | **`4,100.37`** (`3,628.79 + 471.58`) |

- **Storage & Speed:** Checkpointed weighted disk footprint is **`4,100.37 B/chunk`** (`3,628.79 B` SQLite + `471.58 B` `.ivf`; macro `4,110.44 = 3,637.94 + 472.50 B/chunk`) with **`0 B` idle WAL**, while pooled E2E latency is **`74.1 / 121.7 ms`** (`p50 / p95`).
- **`paired_bootstrap_test` vs. Prior Champion B (`n_resamples = 2000, seed = 0`, one-sided `H1: cand > base`, pooled `4,970` Qs):**
  - `Recall@1`: **`+0.0041`** (`0.3599 -> 0.3640`, `95% CI [+0.0027, +0.0056]`, **`p = 0.0005`**, `+53/-9/=4908` Qs).
  - `Recall@2`: `-0.0039` (`0.6047 -> 0.6009`, `95% CI [-0.0084, +0.0004]`, `p = 0.9565`, `+293/-351/=4326` Qs; `2wiki +0.0151`, `nq +0.0210`).
  - `Recall@5`: `-0.0016` (`0.7947 -> 0.7931`, `95% CI [-0.0041, +0.0008]`, `p = 0.9090`, `+122/-151/=4697` Qs).
  - `Recall@10`: **`+0.0027`** (`0.9009 -> 0.9036`, `95% CI [+0.0017, +0.0039]`, **`p = 0.0005`**, `+56/-12/=4902` Qs).
  - `Recall@20`: **`+0.0008`** (`0.9339 -> 0.9347`, `95% CI [+0.0002, +0.0016]`, **`p = 0.0110`**, `+22/-8/=4940` Qs).
  - `MRR*` improved `0.8857 -> 0.8894` and `AllGold` improved `0.8577 -> 0.8595`; vs. Stage-6 `HRSS-BF` (`0.7728` `R@5`), `G3` achieves **`+0.0203`** `R@5` (**`p = 0.0005`**, `+705/-401/=3864` Qs).
- **`paired_bootstrap_test` vs. `DPR + FTS5/BM25 RRF (k=60)` & `DPR f16` (pooled `4,970` Qs, all `p = 0.0005`):**
  - **vs. `RRF (k=60)`:** `R@1 +0.0447` (`+717/-252/=4001`), `R@2 +0.1052` (`+1385/-311/=3274`), `R@5 +0.1361` (`+1713/-258/=2999`), `R@10 +0.1463` (`+1748/-206/=3016`), `R@20 +0.1312` (`+1522/-149/=3299`).
  - **vs. `DPR f16`:** `R@1 +0.0432`, `R@2 +0.0835`, `R@5 +0.1232`, `R@10 +0.1396`, `R@20 +0.1287`.
- **`G3` Live `wiki_full_dev_30` (`30` Qs) & `Changed It` Multi-Hop Verification:**
  - `wiki_full_dev_30`: `R@1/2/5/10/20 = 0.3964 / 0.6373 / 0.7746 / 0.9333 / 0.9500`, `MRR = 0.9167`, `AllGold = 0.9333`.
  - Live `search_index` on full `2wikimultihopqa` `"What is the place of birth of the performer of song Changed It?"` returns `#1 Changed It -> #2 Nicki Minaj` (bypassing `#3 Place of birth` distractor).

### Prior Champion B (`4,970` Qs, Superseded by `G3`)
Prior Champion B (`P2c` + `E1e` without the `G3` sheaf forest) measured macro `R@1/2/5/10/20 = 0.3599 / 0.6047 / 0.7947 / 0.9009 / 0.9339`, `MRR* = 0.8857`, `AllGold = 0.8577`, pooled E2E `67.6 / 102.7 ms`, and `4,100.37 B/chunk` (`3,628.79 + 471.58`).

### Prior Stage-6 `HRSS-BF + H_hyper` (`4,970` Qs, Superseded by Champion B & `G3`)
Prior to Champion B, the retired Stage-6 `HRSS-BF` + 14-tree `AG(3,2)` Conical NNLS forest measured macro `R@1/2/5/10/20 = 0.3548 / 0.5945 / 0.7728 / 0.8567 / 0.9086`, `MRR* = 0.8784`, `AllGold = 0.8038`, `E2E p50 / p95 = 82.8 / 96.8 ms` (`465.45 s` idx / `528.05 s` eval, `3,756.0 B/chunk` checkpointed = `3,283.8 + 472.1`, uncheckpointed `4,736.2 B/chunk`). Per-dataset (`R@1 / R@5 / R@20`): `2wiki = 0.4336 / 0.9162 / 0.9703`, `hotpotqa = 0.4663 / 0.9567 / 0.9889`, `musique = 0.3242 / 0.6645 / 0.8191`, `nq = 0.2454 / 0.6515 / 0.9876`, `popqa = 0.3043 / 0.6751 / 0.7772`. (Paired bootstrap vs. `RRF k=60`: `+0.0351 / +0.0984 / +0.1158 / +0.1001 / +0.1054`, all `p = 0.0005`; vs. `DPR f16`: `+0.0340 / +0.0765 / +0.1024 / +0.0932 / +0.1022`; `R@20` vs. `64f658e` `+0.0462`.)
- **Stage 5 / 5B `198`-Q Disjoint `dev` Probe (`stage5b_after.json` / `stage5b_latency.json`, `176` gold Qs, `N = 7,322, dim = 768, include_wiki = False`, `2026-12-07`):**
  - `top_k=20`: `R@1/2/5/10/20 = 0.6892 / 0.8189 / 0.8982 / 0.9570 / 0.9849`, `MRR = 0.9531`, `AllGold = 0.9659`, `p50 / p95 = 44.41 / 51.00 ms` (vs. `DPR + BM25 RRF k=60`: `0.6698 / 0.7513 / 0.8671 / 0.9259 / 0.9564`, `AllGold = 0.8920`).
  - `top_k=None` (adaptive): `R@1/2/5/10/20 = 0.6892 / 0.8189 / 0.8982 / 0.9564 / 0.9638`, `MRR = 0.9523`, `AllGold = 0.9148`, `mean_k = 10.39` (`10.23` on `wiki_full_dev_30`, `30` Qs across full 5-DS corpora), `p50 / p95 = 41.86 / 48.34 ms`.
  - Async Stage-5B `arecall_core` overlap (`48` Qs x `3` rounds, `31.22 ms` embed RTT): midflight `_prepare_stage1_lex_thread` cut `p50` `65.32 -> 64.01 ms` (`top_k=20`) and `64.50 -> 63.03 ms` (`top_k=None`, `p95` `81.70 -> 76.50 ms` `-6.37%`), and `_dispatch_seed_prefetch` (`9.0` seed files/Q) cut Stage 2 NTFS cache warmup `31.29 -> 29.82 ms` (`p50`, `-4.70%`). *(Historical `2026-12-06` pre-Stage-1/5 warm embed-cache probe: `k_mean = 9.74`, `TOTAL warm p50 = 19.86–20.02 ms`, `p95 = 25.57–27.03 ms`.)*

### `0.9.0` 5-Rung Tier-0 Disjoint Ablation (`4,970` Queries, `embeddinggemma-2`, 768-dim)
Macro mean across `2wikimultihopqa`, `hotpotqa`, `popqa`, `nq`, and `musique` (`994` gold-doc-disjoint queries each, `1.2 KB/chunk` SQLite footprint):

| Rung | `Recall@1` | `Recall@2` | `Recall@5` | `Recall@10` | `Recall@20` | `MRR` | `p50` (ms) | `p95` (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `FTS5` only | `0.2548` | `0.3822` | `0.5374` | `0.6426` | `0.7016` | `0.7137` | `29.40` | `63.66` |
| `DPR f16` | `0.3198` | `0.5171` | `0.6704` | `0.7638` | `0.8059` | `0.8249` | `6.06` | `24.08` |
| `FTS+DPR` | `0.3449` | `0.5511` | `0.6885` | `0.7829` | `0.8212` | `0.8715` | `9.69` | `17.38` |
| `FTS+Graph-f16` | `0.3457` | `0.5908` | `0.7900` | `0.8974` | `0.9297` | `0.8678` | `26.35` | `48.29` |
| `FTS+Graph Diffusion (pre-Keff)` | `0.3551` | `0.5950` | `0.7882` | `0.8947` | `0.9277` | `0.8799` | `26.19` | `39.86` |
| **`M_EPIC4_KEFF` (Full)** | **`0.3698`** | **`0.6063`** | **`0.7921`** | **`0.8933`** | **`0.9277`** | **`0.8980`** | `169.23` | `335.30` |

- Clears published `HippoRAG 2` (`7B NV-Embed-v2` + `70B Llama-3.3`, `1,000`/DS in `yaw/baselines.json`) 5-DS mean `Recall@5 = 0.7822`.
- **Earlier `[325, 625)` Sealed 5-DS Holdout (`300`/DS = `1,500` Qs) & `[0, 25)` Parity Gate (`25`/DS):** `M_EPIC4_KEFF` achieved `Pool Recall@5 = 0.8044` (`49.8 / 88.4 ms` p50/p95, `MRR = 0.9057`) on `[325, 625)` and `Recall@{1, 2, 5} = 0.4074 / 0.6786 / 0.8282` on `[0, 25)`.

### `0.9.0` 4-Stage `dspy.GEPA`, 7-Dataset Pass-1 -> Pass-2 QA & Step D (`gemma-4-e4b`)

![YAW 0.9.0 4-Stage dspy.GEPA Compilation and 7-Dataset Lift](assets/gepa_and_qa_lift.svg)
- **4-Stage GEPA (`165 train + 33 val` disjoint split):**
  - Stage 2 Gold Digger Scout (`36 train / 7 val`, `39` candidates): val score **`0.4065 -> 0.5785` (`+42.3%`)**.
  - Stage 3 Trainset Wiki Warmup (measured prior to the `corpus_recall_5` `top_k=20` parity fix): `0.9033 -> 0.9006`.
  - Stage 4 `dspy.ReAct` QA (`165 train / 33 val`, `21` candidates): val score **`0.4328 -> 0.5198` (`+20.1%`)**.
- **7-Dataset Pass-1 -> Pass-2 Evaluation (`100` Qs/DS = `700` Qs, `119` wiki cards):**
  - 5-DS gold-doc retrieval (`500` Qs): `DPR f16 R@5 = 0.6546`, Pass-1 `R@1/2/5/10/20 = 0.3676 / 0.5953 / 0.7835 / 0.8993 / 0.9374` -> Pass-2 **`0.3680 / 0.6031 / 0.7925 / 0.9047 / 0.9382`** (`+0.0090 R@5`).
  - 7-DS QA (`700` Qs): mean `EM 0.1900 -> 0.1929` (`+0.0029`), mean `F1 0.3183 -> 0.3291` (`+0.0108`), mean turns `2.87 -> 2.77`, total episode tokens **`5,714,602 -> 5,429,045` (`-285,557 = -5.0%`)**.

| Dataset (`docs`, `100` Qs) | `P2` Wiki | `P1 -> P2` `R@5` | `P1 -> P2` `EM` | `P1 -> P2` `F1` | `P1 -> P2` Tokens (`Δ%`) |
| --- | --- | --- | --- | --- | --- |
| `2wikimultihopqa` (`6,119`) | `12` | `0.9475 -> 0.9525` | `0.3300 -> 0.3500` | `0.4425 -> 0.4886` | `756,409 -> 752,441` (`-0.5%`) |
| `hotpotqa` (`9,811`) | `4` | `0.9550 -> 0.9600` | `0.4400 -> 0.4500` | `0.5784 -> 0.6080` | `521,650 -> 435,620` (`-16.5%`) |
| `popqa` (`8,676`) | `7` | `0.6850 -> 0.6900` | `0.0000 -> 0.0100` | `0.2352 -> 0.2364` | `428,480 -> 439,760` (`+2.6%`) |
| `nq` (`9,633`) | `4` | `0.6940 -> 0.7000` | `0.2100 -> 0.2000` | `0.3303 -> 0.3361` | `679,917 -> 777,937` (`+14.4%`) |
| `musique` (`11,656`) | `44` | `0.6358 -> 0.6600` | `0.2700 -> 0.2600` | `0.3740 -> 0.3685` | `1,434,743 -> 1,342,394` (`-6.4%`) |
| `narrativeqa` (`4,111`) | `39` | `—` | `0.0400 -> 0.0500` | `0.1724 -> 0.1502` | `1,076,727 -> 941,870` (`-12.5%`) |
| `lveval` (`22,849`) | `9` | `—` | `0.0400 -> 0.0300` | `0.0955 -> 0.1158` | `816,676 -> 739,023` (`-9.5%`) |

- **Step D (Uncompiled vs. GEPA-Compiled QA, First `50` Qs):**
  - `musique`: Uncompiled `EM 0.2800 / F1 0.3614 / R@5 0.6633` (`674,016` tokens, `3.64` turns) -> Compiled `EM 0.3600 / F1 0.4293 / R@5 0.6683` (`671,507` tokens, `3.54` turns; **`+0.0800 EM / +0.0679 F1`**).
  - `2wikimultihopqa`: Uncompiled `EM 0.3800 / F1 0.4983 / R@5 0.9600` (`389,657` tokens, `2.88` turns) -> Compiled `EM 0.3600 / F1 0.4506 / R@5 0.9600` (`424,719` tokens, `3.04` turns; `-0.0200 EM / -0.0477 F1`).
- **Known Scope Limits (`Zero-Theater Disclosure`):** Full-scale `512k`-doc ERB (`P8-4`) indexing & `5,755`-query shootout remain open post-`1.0` on local hardware; `0.9.0` Scout lift left substantial headroom vs. `R@20` (`0.9382`), while `1.0.0` Gates 2, 3, and 8 are verified in the `1.0.0` benchmark sections below.

### `1.0.0-rc1` (`53ef3b9`) Gate 3 Disjoint 5-Corpus Re-Benchmark (`4,970` Qs) & Latency Breakdown
Rebuilt all 5 disjoint SQLite indexes (`994` gold-doc-disjoint queries each = `4,970` total, `embeddinggemma-2`, 768-dim, `integrity.passed = true` on all 5 runs):

| Dataset (`docs`) | `Recall@1` | `Recall@2` | `Recall@5` | `Recall@10` | `Recall@20` | `MRR` | Run `p50` / `p95` (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `2wikimultihopqa` (`6,119`) | `0.4369` | `0.7681` | `0.9515` | `0.9874` | `0.9942` | `0.9955` | `142.75 / 230.10` |
| `hotpotqa` (`9,811`) | `0.4678` | `0.8758` | `0.9562` | `0.9738` | `0.9804` | `0.9635` | `163.15 / 257.90` |
| `musique` (`11,656`) | `0.3380` | `0.5364` | `0.7029` | `0.7713` | `0.8182` | `0.8961` | `151.30 / 294.00` |
| `nq` (`9,633`) | `0.2626` | `0.4106` | `0.7016` | `0.9361` | `0.9794` | `0.8211` | `203.55 / 306.80` |
| `popqa` (`8,676`) | `0.3340` | `0.4447` | `0.6831` | `0.8345` | `0.8717` | `0.8072` | `162.20 / 253.30` |
| **Macro Mean (`4,970` Qs)** | **`0.3679`** | **`0.6071`** | **`0.7991`** | **`0.9006`** | **`0.9288`** | **`0.8967`** | `164.59` (vs `0.9.0` `169.23`) |

- **300-Q (`60`/DS) Latency Breakdown (`embed_batch_size=16`, sync):** `Search CPU = 17.56 / 28.95 ms`, `Query Embed HTTP = 32.10 ms`, `Keff B&B HTTP = 142.37 / 316.43 ms` (`6845/6879` sents = `-0.5%`), `Cold Total = 191.50 / 368.15 ms` (`158.17 ms` search-only), `Warm Total = 47.64 / 63.71 ms` (`15.95 ms` search-only), **`fast=True (k=5)` = `45.96 / 61.10 ms`** (`14.97 ms` search-only, clearing `< 50 ms` hook target).
- **150-Q (`30`/DS) Async Production-Path (`acall`) Probe:** `b=16` (`top_k=20`) = `167.96 / 288.65 ms` (`135.60 ms` search-only, `117.54 ms` `keff_http`); `b=64` (`top_k=20`) = `155.18 / 242.68 ms` (**`123.84 ms` search-only**, `107.25 ms` `keff_http`); `b=64` (`top_k=5`, `12c` B&B) = `151.47 / 243.17 ms` (**`120.39 ms` search-only**, `3392/3416 = -0.7%` sents).

### Explanatory Forest (`top_k=None`) Held-Out Disjoint Retrieval (`4,970` Qs, One-Shot)
Historical `1.0.0` Explanatory Forest (`top_k=None`) run *(subsequently retired in favor of Champion B; active algorithm documented in [retrieval-math.md](retrieval-math.md))*, Stage 2 `Keff` still on, `--mode retrieval --full-corpus --disjoint --no-enable-scout`, `embeddinggemma-2` (768-dim), `994` Qs/DS, `integrity.passed = true` and `0` DPR fallbacks on all 5 runs. `mean k` = returned chunks; `Prec` = gold hits / returned (from per-query `recall@20` and `gold_docs`); `HippoRAG 2` = `70B` Llama-3.3 + NV-Embed-v2 from `yaw/baselines.json`.

| Dataset | `R@1` | `R@2` | `R@5` | `R@20` | `mean k` (`p50`, `max`) | `Prec` | `p50 / p95` (ms) | `HippoRAG 2` `R@2` / `R@5` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `2wikimultihopqa` | `0.4356` | `0.7925` | `0.9308` | `0.9459` | `5.92` (`6`, `18`) | `0.4845` | `143.2 / 228.0` | `0.762 / 0.904` |
| `hotpotqa` | `0.4638` | `0.8516` | `0.9522` | `0.9603` | `5.36` (`5`, `18`) | `0.4584` | `146.0 / 239.4` | `0.835 / 0.963` |
| `musique` | `0.3360` | `0.5292` | `0.6791` | `0.7374` | `7.89` (`7`, `20`) | `0.2989` | `157.4 / 327.4` | `0.561 / 0.747` |
| `nq` | `0.2580` | `0.4165` | `0.6289` | `0.6639` | `4.86` (`4`, `15`) | `0.5058` | `203.4 / 309.6` | `0.456 / 0.780` |
| `popqa` | `0.3526` | `0.4588` | `0.5644` | `0.5644` | `3.08` (`3`, `9`) | `0.3937` | `167.8 / 261.1` | `0.439 / 0.517` |
| **Macro** | **`0.3692`** | **`0.6097`** | `0.7511` | `0.7744` | **`5.42`** | **`0.4283`** | `163.6 / 273.1` | `0.6106 / 0.7822` |

- **vs. `1.0.0-rc1` (fixed `k=20`):** macro `R@1 +0.0013`, `R@2 +0.0026`, `R@5 -0.0480`, `R@20 -0.1544`; returned context `-72.9%` (`20.0 -> 5.42`). Lower `R@5+` is by construction: the forest halts once the query cone is explained (`92.2%` of `popqa` and `50.1%` of `nq` queries return `< 5` chunks).
- **vs. `HippoRAG 2`:** `R@2` ahead on `2wikimultihopqa` (`+0.0305`), `hotpotqa` (`+0.0166`), `popqa` (`+0.0198`); behind on `nq` (`-0.0395`) and `musique` (`-0.0318`); macro `R@2` `-0.0009`, `R@5` `-0.0311`. Not yet a macro win.
- Follow-up: Stage 2 sentence `Keff`, 1-bit `rabitq_index`, and the Stage-6 `HRSS-BF` explanatory forest were subsequently retired in favor of **Champion B** benchmarked at the top of Section 3.

### Post-1.0 Phase 2 FSM Factorial (`H0a64_E1e_D1` Lock-In, `4,970` Disjoint Qs, CPU Retrieval Path)
Measured across all `4,970` gold-doc-disjoint queries (`994`/DS, no `embed_fn`, `n_resamples = 2000` paired bootstrap vs. `e07f391` baseline, `0/250` production parity mismatches vs. `yaw.retrieval.search_index`):

| Arm | `Recall@1` | `Recall@2` | `Recall@5` | `Recall@10` | `Recall@20` | `MRR` | Step / Total `p50` (`p95`) ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `baseline` (`e07f391`) | `0.3561` | `0.5993` | `0.7972` | `0.9016` | `0.9286` | `0.8825` | `1.55 / 22.62` (`38.39`) |
| `D1` (`tv_diff_shift` State-1) | `0.3561` | `0.5995` | `0.7990` (`p=0.0015`) | `0.9044` (`p=0.0005`) | `0.9346` (`p=0.0005`) | `0.8825` | `4.46 / 25.73` (`41.94`) |
| `E1e` (Bernoulli-KL lattice) | `0.3561` | `0.6082` (`p=0.0005`) | `0.7977` | `0.9007` | `0.9286` | `0.8832` (`p=0.0450`) | **`0.66 / 21.72`** (`37.35`) |
| `E1e_D1` | `0.3561` | `0.6085` (`p=0.0005`) | `0.7991` | `0.9024` | `0.9342` (`p=0.0005`) | `0.8833` (`p=0.0190`) | `3.55 / 24.82` (`40.78`) |
| `H0a64_D1` | `0.3619` (`p=0.0005`) | `0.6020` (`p=0.0125`) | `0.7997` (`p=0.0030`) | `0.9047` (`p=0.0005`) | `0.9340` (`p=0.0005`) | `0.8890` (`p=0.0005`) | `4.26 / 25.99` (`42.21`) |
| **`H0a64_E1e_D1` (Locked)** | **`0.3619`** (`+0.0058, p=0.0005`) | **`0.6092`** (`+0.0099, p=0.0005`) | **`0.7996`** (`+0.0024, p=0.0515`) | **`0.9023`** (`+0.0007`) | **`0.9337`** (`+0.0050, p=0.0005`) | **`0.8893`** (`+0.0068, p=0.0005`) | `3.49 / 25.20` (`41.30`) |
| `E1e_D1_E2a` (+2-hop closure) | `0.3561` | `0.6085` | `0.7991` | `0.9023` | `0.9327` | `0.8833` | `9.76 / 31.09` (`47.95`) |
| `H0a64_E1e_D1_B1` (+`s_0*` mask) | `0.3619` | `0.6101` | `0.7994` | `0.9024` | `0.9332` | `0.8895` | `3.65 / 25.44` (`41.37`) |
| `H0a64_E1e_D1_C2` (`mean_k=16.0`) | `0.3619` | `0.6092` | `0.7996` | `0.9020` | `0.9257` | `0.8892` | `3.48 / 25.18` (`41.20`) |

- **4-Bit Hop-0 & Zero-Parameter Rank-1 FSM Follow-Ups (`4,970` Disjoint Qs, `corpus_root=None`, `0/250` Parity):**
  - *4-Bit Chunk-Level Hop-0 (`vs. base_1bit_h64`, one-sided bootstrap `p`):* `base_1bit_h64` (`R@1=0.3619, R@2=0.6092, R@5=0.7996, R@10=0.9023, R@20=0.9337, MRR=0.8893`, `tot 27.29/43.44 ms`); `rb4_ivf_fast_h64` (`K=sqrt(N)`): `R@1=0.3633` (`+0.0014 [-0.0012, +0.0041], p=0.1554`), `R@2=0.6098` (`+0.0006, p=0.2959`), `R@5=0.7993` (`-0.0003`), `R@10=0.9021`, `R@20=0.9342` (`+0.0005, p=0.1684`), `MRR=0.8902` (`+0.0009, p=0.2584`), `tot 27.49/44.34 ms` (`+0.20 ms` `p50`); `oracle_f16_cor64`: `R@1=0.3648` (`+0.0029 [0.0000, +0.0059], p=0.0200`), `R@2=0.6101`, `R@5=0.7993`, `R@10=0.9026`, `R@20=0.9332`, `MRR=0.8917`, `tot 24.21/40.12 ms`. (`223,617` corpus sentences across `49,790` chunks = `4.49x`, confirming chunk-level 4-bit IVF at `449.5–463.5 B/chunk` avoids sentence-level disk bloat.)
  - *Zero-Parameter Rank-1 Mixing (`R1_soft_tv` vs. committed `base_h0a64_e1e_d1`, two-sided `p`):* `base` (`R@1=0.3619, R@2=0.6092, MRR=0.8893`, `tot 28.73/45.24 ms`) vs. `R1_soft_tv` ($p_{\text{hop}} = \text{TV}(\text{diff}, a_0)$, `5.47%` doc overrides): `R@1=0.3632` (`+0.0013 [-0.0008, +0.0034], p=0.2254`), `R@2=0.6087` (`-0.0005, p=0.3423`), `R@5=0.7995`, `R@10=0.9023`, `R@20=0.9337`, `MRR=0.8902` (`+0.0009, p=0.4063`), `tot 28.58/45.19 ms` — not adopted into production.

### Track A Spectral Whitening & FSM Emission Gate (`Gate A1`, `4,970` Disjoint Qs, Rejected `0` Prod LOC)
Evaluated across all `4,970` gold-doc-disjoint queries (`994`/DS, `embeddinggemma-2`, `D = 768`, `corpus_root=None`, `Keff=False`, `n_resamples = 2000`, `seed = 0`, **`0/250` parity mismatches**, `max_abs_metric_diff = 0.0` vs. live `yaw.retrieval.search_index`) to test Marchenko-Pastur soft spike attenuation ($W_{\text{MP}}^{1/4} = I - V_k \operatorname{diag}(1 - (\lambda_+/\lambda_i)^{1/4}) V_k^\top$ above $\lambda_+ = (1 + \sqrt{D/N})^2 / D$) and analytical Ledoit-Wolf shrinkage ($\Sigma_{\text{LW}}^{-1/4}$ toward $\mu I$) inside the `H0a64_E1e_D1` FSM. **Failed Gate A1** (`p < 0.01` macro lift, `0` per-dataset regressions, `< 2 ms` CPU `p50` overhead):

- **Measured Corpus Eigenspectrum (`D = 768`, `D/N` Marchenko-Pastur & Ledoit-Wolf):**

| Dataset (`N` chunks) | `d_eff_iso -> MP / LW d_eff` | MP Spikes ($> \lambda_+$) | $\lambda_+$ | $\lambda_{\max}$ | LW $\delta^*$ | MP / LW Build (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| `2wikimultihopqa` (`6,980`) | `259.32 -> 366.19 / 434.82` | `125` | `0.002309` | `0.059046` | `0.018384` | `673.0 / 686.9` |
| `hotpotqa` (`10,785`) | `314.40 -> 397.34 / 450.86` | `156` | `0.002090` | `0.030345` | `0.022451` | `888.4 / 984.7` |
| `musique` (`12,512`) | `308.38 -> 396.65 / 450.05` | `157` | `0.002027` | `0.032360` | `0.018030` | `1041.4 / 1091.5` |
| `nq` (`9,633`) | `298.90 -> 383.80 / 443.22` | `145` | `0.002141` | `0.035701` | `0.022686` | `901.5 / 924.0` |
| `popqa` (`9,880`) | `286.92 -> 379.63 / 441.22` | `144` | `0.002129` | `0.037568` | `0.019145` | `1186.0 / 1194.7` |

- **Pooled / Macro `4,970`-Q Gate A1 Comparison (`p1` one-sided / `p2` two-sided bootstrap vs. `A_iso_base`):**

| Arm | `Recall@1` | `Recall@2` | `Recall@5` | `Recall@10` | `Recall@20` | `MRR` | Total `p50` (`p95`) / Whiten `p50` ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `A_iso_base` (`H0a64_E1e_D1`) | `0.3633` | `0.6098` | `0.7993` | `0.9020` | `0.9338` | `0.8902` | `27.43` (`51.84`) / `0.00` |
| `A_global_mp_soft` | `0.3560` (`-0.0073, p2=0.0005`) | `0.6041` (`-0.0057, p2=0.0040`) | `0.7861` (`-0.0132, p2=0.0005`) | `0.8937` (`-0.0083, p2=0.0005`) | `0.9287` (`-0.0050, p2=0.0005`) | `0.8827` (`-0.0075, p2=0.0005`) | `26.72` (`50.36`, `-0.71`) / `0.08` |
| `A_global_lw_p25` | `0.3547` (`-0.0086, p2=0.0005`) | `0.5997` (`-0.0101, p2=0.0005`) | `0.7831` (`-0.0162, p2=0.0005`) | `0.8926` (`-0.0094, p2=0.0005`) | `0.9281` (`-0.0057, p2=0.0005`) | `0.8804` (`-0.0098, p2=0.0005`) | `27.70` (`52.21`, `+0.26`) / `0.58` |
| `A_frontier_dual_mp_sum` | `0.3585` (`-0.0047, p2=0.0035`) | `0.6100` (`+0.0002, p1=0.4428`) | `0.7945` (`-0.0048, p2=0.0010`) | `0.8947` (`-0.0073, p2=0.0005`) | `0.9286` (`-0.0052, p2=0.0005`) | `0.8846` (`-0.0056, p2=0.0020`) | `30.22` (`55.09`, `+2.79`) / `1.87` |
| `A_frontier_dual_mp_fsm` | `0.3620` (`-0.0013, p1=0.9355`) | `0.6110` (`+0.0011, p1=0.0895`) | `0.8003` (`+0.0010, p1=0.0855`) | `0.9033` (`+0.0013, p1=0.0070`) | `0.9345` (`+0.0008, p1=0.1044`) | `0.8899` (`-0.0003, p1=0.6187`) | `30.06` (`53.85`, `+2.63`) / `1.88` |
| `A_frontier_dual_lw_fsm` | `0.3614` (`-0.0018, p1=0.9675`) | `0.6112` (`+0.0014, p1=0.0725`) | `0.8001` (`+0.0008, p1=0.1614`) | `0.9032` (`+0.0011, p1=0.0205`) | `0.9349` (`+0.0012, p1=0.0385`) | `0.8896` (`-0.0006, p1=0.7031`) | `35.64` (`61.78`, `+8.21`) / `4.66` |
| `A_fsm_hop_split_mp` | `0.3633` (`+0.0000, p1=1.0000`) | `0.6091` (`-0.0008, p1=0.8661`) | `0.7989` (`-0.0004, p1=0.8316`) | `0.9024` (`+0.0004, p1=0.0585`) | `0.9339` (`+0.0001, p1=0.3398`) | `0.8902` (`+0.0000, p1=0.3833`) | `29.73` (`54.04`, `+2.30`) / `2.33` |
| `A_fsm_hop_split_lw` | `0.3633` (`+0.0000, p1=1.0000`) | `0.6093` (`-0.0005, p1=0.7346`) | `0.7984` (`-0.0010, p2=0.0255`) | `0.9020` (`-0.0000, p1=0.5597`) | `0.9336` (`-0.0001, p1=0.6367`) | `0.8900` (`-0.0002, p1=0.8071`) | `34.33` (`61.90`, `+6.90`) / `4.87` |
| `A_cor_ablation` (`use_cor=False`) | `0.3445` (`-0.0188, p2=0.0005`) | `0.6053` (`-0.0045, p2=0.0050`) | `0.7986` (`-0.0007, p1=0.7626`) | `0.9030` (`+0.0009, p1=0.0845`) | `0.9348` (`+0.0011, p1=0.0480`) | `0.8702` (`-0.0200, p2=0.0005`) | `26.78` (`44.75`, `-0.65`) / `0.00` |

- **Per-Dataset Failure Diagnosis:**
  - *Global whitening (`A_global_mp_soft`, `A_global_lw_p25`):* Whitening improves multi-hop `musique` (`LW`: `+0.0089` `R@1` `p1=0.0055, p2=0.0080`; `+0.0159` `MRR` `p1=0.0005, p2=0.0010`) by compressing dominant entity-hub spikes, yet severely degrades entity/single-hop retrieval on `popqa` (MP `-0.0246` `R@1` / `-0.0478` `R@5`; `LW` `-0.0377` `R@1` / `-0.0568` `R@5`, `p2=0.0005`) and `nq` (MP `-0.0159` `R@1` / `-0.0150` `R@5`; `LW` `-0.0150` `R@1` / `-0.0150` `R@5`), where isotropic topic-hub covariance carries entity prior signal.
  - *Frontier entropy-FSM (`A_frontier_dual_mp_fsm`, `A_frontier_dual_lw_fsm`):* Blending `sem_iso` and `sem_w` by normalized frontier Shannon entropy $\eta = H(p_{\text{iso}}) / \ln m_f$ plus whitened `D1` State-1 probing delivers `+0.0013` pooled `R@10` (`p1=0.0070, p2=0.0125`) and `musique` `+0.0062` `R@5` (`p1=0.0040, p2=0.0080`) / `+0.0109` `MRR` (`p2=0.0020`) while cutting `popqa` `R@1` loss to `-0.0060` (`p2=0.0165`), yet still fails `p < 0.01` on `R@1`/`R@5`/`MRR`, regresses `popqa` `R@5` (`-0.0035`, `0.6756 -> 0.6720`, `p2=0.0310`), and adds `+2.63 ms` (`+8.21 ms` `LW`) total `p50` above the `< 2 ms` gate.
  - *Hop-split (`A_fsm_hop_split_mp`, `A_fsm_hop_split_lw`) & `A_cor_ablation`:* Freezing Hop-0 in isotropic space holds `R@1 = 0.3633` (`+0.0000` diff) by construction, but remains neutral/negative on `R@5` (`-0.0004` MP / `-0.0010` LW) at `+2.30` / `+6.90 ms` `p50`. Removing `_sharpen_hop0_frontier`'s rank-1 corroboration `cor_nats` (`A_cor_ablation`) lifts `2wikimultihopqa` `R@1` (`+0.0048, p1=0.0035`) but collapses `popqa` `R@1` by **`-0.1021`** (`0.3491 -> 0.2470`, `MRR -0.1111`, `p2=0.0005`), proving `cor_nats` is load-bearing for single-hop `popqa`.

### Coarse 4-Bit IVF & Blocked `rabitq_dot_lut` Scale Probe (`2026-12-01`)
Measured in-process on Windows Python 3.14 (`D = 768`) against `rabitqlib 0.9.0` (`IvfIndex`, `nbits=4`, exact quantization) and `32,768`-blocked single-thread `rabitq_dot_lut`:

| Workload (`D = 768`) | Exact `rabitq_dot_lut` `p50` | `CoarseIvfIndex` (`nbits=4`) Config | IVF Build | IVF `p50` / `p95` | Notes |
| --- | --- | --- | --- | --- | --- |
| Real `93,142` (`embeddinggemma-2`, 7 DBs) | `17.65 ms` (`24.24 ms` p95) | `K=305, nprobe=35, k=610` | `1.08 s` | **`1.11 / 1.46 ms`** | **`R@20 = 0.9335`**, **`R@50 = 0.9376`** vs. exact `f32`; SQLite `sync_full = 4.07 s` (`39.1 MiB`), `cold_load = 98.9 ms`, `10`-chunk delta `920.3 ms` |
| Scaled `500,000` (from `93,142` manifold) | `88.23 ms` | `K=707, nprobe=54, k=1414` | `8.69 s` | **`3.16 / 4.04 ms`** | `+206.6 MiB` RSS |
| Scaled `2,000,000` (from `93,142` manifold) | `405.22 ms` | `K=1414, nprobe=76, k=2828` | `84.03 s` | **`8.68 / 10.26 ms`** | `+1,056.9 MiB` incremental IVF RAM (`220 MiB` at `nbits=1` / `785 MiB` disk at `nbits=4`) |

- Earlier synthetic `N = 2,083,651, D = 768` SoA `1`-bit baseline (`2026-11-26`): `rabitq_dot_lut` `250.8 ms` p50 (`1,017.9 ms` naive 2D gather), `eval_pos_beta_nats_lut` `46.1 ms` p50.

### `1.0.0` Gate 2 5-Dataset Pass-1 -> Pass-2 Retrieval Verification (`250` Disjoint Qs, `82` Wiki Cards)
Measured after pure-`dspy.GEPA` Gold Digger Scout compilation (`yaw/compiled_scout.json`, `4,648` B, `0` demos), surgical `wiki:` PMI boilerplate cleaning (`yaw/retrieval/graph.py`), and `include_wiki=False` primary top-20 extraction (`yaw/runtime/recall_ops.py`) with `lint_wiki ok=True, issues=0` and `0` boilerplate/pure-wiki PMI terms across all 5 datasets (`50` Qs/DS):

| Dataset | `max_wiki` (`raw[:20]`) | `Recall@5` (`P1 -> P2 pre -> P2 post`) | `ΔR@5` (vs `P1`) | `Recall@20` (`P1 -> P2 post`) | `ΔR@20` (vs `P1`) |
| --- | --- | --- | --- | --- | --- |
| `musique` | `1` | `0.7100 -> 0.7383 -> 0.7500` | **`+0.0400`** | `0.8167 -> 0.8467` | **`+0.0300`** |
| `popqa` | `1` | `0.6200 -> 0.6400 -> 0.6300` | **`+0.0100`** | `0.8900 -> 0.8900` | `+0.0000` |
| `nq` | `1` | `0.6573 -> 0.6390 -> 0.6390` | `-0.0183` | `0.9943 -> 0.9463` | `-0.0480` |
| `2wikimultihopqa` | `3` | `0.9700 -> 0.9850 -> 0.9900` | **`+0.0200`** | `0.9950 -> 0.9950` | `+0.0000` |
| `hotpotqa` | `1` | `0.9900 -> 0.9900 -> 0.9900` | `+0.0000` | `0.9900 -> 0.9900` | `+0.0000` |
| **Macro Mean (`250` Qs)** | `—` | **`0.7895 -> 0.7985 -> 0.7998`** | **`+0.0103`** | `0.9372 -> 0.9336` | `-0.0036` |

- **Macro `R@1/@2/@10` (`P1 -> P2 post`):** `0.3741 -> 0.3660` (`-0.0081`), `0.6077 -> 0.5966` (`-0.0111`), `0.9012 -> 0.9078` (**`+0.0067`**).
- **Honest 4B `Zero-Theater` Disclosure (`nq` & QA):** All `nq` Pass-2 misses occurred on `4` queries (`Q0, Q7, Q18, Q24`) where 4B `gemma-4-e4b` Scout wrote query-echoing cards citing valid alternative primary Wikipedia docs (capturing `35%–67%` Hop-0 `p0`); live 2-pass `gemma-4-e4b` QA on `musique` halted via fail-fast `YawRuntimeError` (`[MODEL_ERROR]`, missing `[chunk_id=...]`) rather than masking invalid citations.

### Section 11 Live Consolidation Loop & Structured `<= 900 B` Wiki Cards (`musique` Clean Snapshot, `max_cards = 10`)
- **Pre-Dedup Baseline (`1.0.0`):** `yaw consolidate --apply --max-cards 10` discovered `10` PMI blind spots (`pmi = 60.06–227.97`), queued `10/10`, and synthesized `7` valid cards (`lint_wiki`: `cards_checked=7, ok=True, issues=()`); `7/10` top pairs linked duplicate `.md` chunks sharing identical H1 titles (`3/10` distinct-title pairs), yielding `0.7100 -> 0.7100` (`+0.0000`, `p = 1.0`, `50` cold disjoint queries).
- **Post-Dedup & Idempotence Baseline (`dev` Prose Cards, `11,656` docs / `12,512 -> 12,533` chunks):** After excluding normalized same-title pairs, deduplicating unordered non-empty title pairs, and filtering `wiki:`-bridged pairs in `find_pmi_citation_blindspots`, `aconsolidate_graph_blindspots(rt, max_cards=10, apply=True)` mined `10/10` distinct-title unique-title-pair blind spots (`pmi = 48.28–67.03`, `0` same-title pairs), queued `10/10`, and synthesized `9` valid prose cards (`21` wiki chunks = `2.33` chunks/card, `1,108–1,655 B`/card; `lint_wiki`: `cards_checked=9, ok=True, issues=()`). A follow-up dry-run (`apply=False, max_cards=10`) confirmed `0` already-bridged pairs and `0` same-title pairs (`1` overlap where Scout abstained + `9` fresh pairs at `pmi = 41.63–44.90`), while `994` disjoint `musique` queries (`include_wiki=False`) measured `Recall@5 = 0.7032 -> 0.7032` (`p = 0.6147`).
- **Quick Stage-2 `dspy.GEPA` Re-Compile + Structured `<= 900 B` Verification (`dev`, `12,512 -> 12,518` chunks):** Re-compiling `yaw/compiled_scout.json` via bounded Stage-2 `dspy.GEPA` (`musique/hotpotqa/2wikimultihopqa/nq/popqa @disjoint:5:1`, `max_metric_calls=30`) improved Scout val score **`0.4739 -> 0.8782` (`+85.3%`)** on the structured `<= 900 B` schema (`scope` + `## Facts` + `## Aliases` + CommonMark `## Sources`). Re-running live `musique` consolidation (`max_cards=10`) synthesized `6` valid cards across **`6` chunks (`1.00` chunks/card)** at `674–863 B` post-frontmatter bodies (`lint_wiki ok=True`, `0` bridged/same-title pairs on follow-up, `0` duplicate `sources:`): `50`-Q disjoint slice `Recall@1 = 0.3100 -> 0.3250 (+0.0150)`, `Recall@5 = 0.6933 -> 0.6967 (+0.0033)`, `Recall@10 = 0.7483 -> 0.7650 (+0.0167)`, `MRR = 0.8665 -> 0.8879 (+0.0213)`; `994`-Q disjoint split `Recall@5 = 0.7032 -> 0.7051` (`+0.0019, [-0.0018, +0.0058], p = 0.1724`), `Recall@10 = 0.7753 -> 0.7765` (`+0.0012, p = 0.2639`).
- **50-Q Disjoint `musique` 2-Pass Retrieval Verification (`scripts/benchmark.py --passes 2`, `11,656` docs):** Live `gemma-4-e4b` Scout generated **`12` valid cards across `12` chunks (`1.00` chunks/card, `449–879 B` bodies, `0` unrewritten `[chunk_id=]`)**, lifting Pass-1 -> Pass-2 **`Recall@2 = 0.5267 -> 0.5567 (+0.0300)`**, **`Recall@5 = 0.6883 -> 0.7133 (+0.0250)`**, and `Recall@10 = 0.7767 -> 0.7833 (+0.0066)` with `0.0000` regression on `Recall@1` (`0.3200`) and `Recall@20` (`0.8417`).
- **7-Dataset Disjoint Real-Trigger `auto="light"` 4-Stage `dspy.GEPA` Run (`yaw optimize dspy --stage all --auto light --fresh`, `7,316` chunks / `1,688` docs):** Executed on the `165 train + 33 val` (`145` scout train / `28` real-trigger scout val) disjoint split across `enterprise_rag_bench_dev`, `musique`, `nq`, `popqa`, `hotpotqa`, `2wikimultihopqa`, and `narrativeqa`:
  - **Stage 2 (Scout GEPA, `12` cands):** Lifted real-trigger val score **`0.1291 -> 0.1956` (`+0.0665`, `+51.5%`, Cand 1 `2,199` chars)**; longer `2.8–3.8k`-char mutations (`cands 2–11`) scored `0.0870–0.1838`. Held unpromoted in `.yaw/optimize_scout.json` (blind critic flagged phantom `context` reference, `contradiction`/`ABSTAIN` conflict, misstated `900 B` metadata scope, and `"SLO tiers"` ERB example leakage alongside `+0.0000` Stage-3 trainset `R@5` delta; `yaw/compiled_scout.json` stays on the verified structured-schema weights pending a clean re-compile and 2-pass benchmark gate).
  - **Stage 3 (Warm Wiki):** Synthesized `6` verified cards (`853–1,143 B` files on disk), holding trainset `Recall@5 = 0.9062 -> 0.9062` (`+0.0000`).
  - **Stage 4 (QA GEPA, `12` cands):** Lifted val score **`0.4278 -> 0.4900` (`+0.0622`, `+14.5%`, Cand 6 `3,844` chars)**; Cand 9 reached `0.4870`. Saved to `.yaw/optimize_program.json` and `.yaw/compiled_program.json`.

### `1.0.0` Gate 8 Cold-Session Agent A/B Proof (`81` Files / `1,561` Chunks Live Index)
Measured across paired cold-session `research` subagents (`4` non-path-leaking engineering questions over `yaw/`, `docs/`, and `.yaw/gate8_ab/raw/ops-queue-policy.md` updated live via `write_raw_and_sync` `64 -> 256`):

| Metric | Arm OFF (Unindexed Exploration) | Arm ON (YAW `PreInvocation`, `top_k=2, fast=True`) | Delta |
| --- | --- | --- | --- |
| Factual accuracy / ungrounded claims | `4/4` (`0` ungrounded) | `4/4` (`0` ungrounded) | Tie (`100%`) |
| Superseded-edit freshness (`256` vs `64`) | `256` wins | `256` wins | Tie (`100%`) |
| Planner turns | `9` | `6` | **`-33.3%`** |
| Tool calls | `28` | `22` | **`-21.4%`** |
| Uncached `input_tokens` | `147,751` | `76,872` | **`-48.0%`** |
| Total input tokens (`input + cache_read`) | `732,858` | `306,991` | **`-58.1%`** |
| Output tokens / tool output bytes | `8,258` / `97,887 B` | `4,456` / `78,714 B` | **`-46.0%`** / **`-19.6%`** |
| Wall-clock time | `61.00 s` | `28.00 s` | **`-54.1%` (`2.18x`)** |
| Hook `recall(..., fast=True)` latency | `—` | `45.33–67.40 ms` / slip | `4` live slips |

- **Control Pilot Note (Zero-Theater):** When a separate control pair leaked all `4` exact file paths in the prompt, both arms finished in `4` turns / `6` tool calls and Arm ON added `+12,121` total input tokens (`122,897 -> 135,018`, `20.00 s -> 22.00 s`), confirming YAW's savings come specifically from eliminating unindexed discovery.

### Post-1.0 Gate 8 v2: CocoIndex AST Code Graph & 2-Mode Mid-Session Hook Study
- **Isolated Live `yaw/ + docs/` Index Audit (`1,648` chunks, `82` docs, `embeddinggemma-2`):** `total_edges = 745` (`py_to_py = 566`, `docs_to_yaw = 155`, `docs_to_docs = 24`, `other = 0`, `self_loops = 0`, `dup_edges = 0`, `wiki_loops = 0`); `expand_citation_neighbors` on `yaw/pipeline/targets.py` surfaced `yaw/retrieval/ivf.py`, `yaw/pipeline/targets.py`, and `yaw/retrieval/db.py`.
- **Paired 2-Turn Cold-Session `research` Subagent A/B (`OFF` vs. `ON`, non-path-leaking):**

| Metric | Arm OFF | Arm ON | Delta / Notes |
| --- | --- | --- | --- |
| Verified `file:line` accuracy (Turn 1 + Turn 2) | `100%` | `100%` | Tie across Turn 1 (AST code graph + hub cap) & Turn 2 (2-mode hooks + transcript suppression + `CoarseIvfIndex`/`slip.py`) |
| Planner turns | `17` (`11` T1, `6` T2) | `13` (`8` T1, `5` T2) | **`-23.5%`** |
| Discovery `run_command` calls | `8` (`6` T1, `2` T2) | `5` (`5` T1, `0` T2) | **`-37.5%`** overall (**`-100%`** on Turn 2: `2 -> 0`) |
| Non-delivery tool calls | `25` (`16` T1, `9` T2) | `26` (`19` T1, `7` T2) | `+1` overall (`-2` on Turn 2) |
| Uncached `input_tokens` | `163,669` (`100,811` T1, `62,858` T2) | `158,749` (`98,881` T1, `59,868` T2) | **`-3.0%`** |
| Total input tokens (`input + cache_read`) | `1,244,503` | `1,210,760` | **`-2.7%`** overall (**`-14.7%`** on Turn 2: `810,675 -> 691,875`) |
| Output tokens / active wall-clock | `11,097` / `89.0 s` | `14,298` / `94.0 s` | — |

- **Live End-to-End HTTP `handle_hook_event` Latency (`n = 13`):** **`p50 = 86.14 ms`**, **`p95 = 92.54 ms`** (full Streamable HTTP session handshake + `hook_state.db` WAL + `embeddinggemma-2`); same-turn `seen_queries` dedup short-circuit = **`2.58 ms`**.

## 4. External Literature References

- HippoRAG (`arXiv:2405.14831v3`): <https://arxiv.org/abs/2405.14831>
- HippoRAG 2 (`arXiv:2502.14802v1`): <https://arxiv.org/abs/2502.14802>
- MaxP Passage Retrieval (`arXiv:1905.01988`): <https://arxiv.org/abs/1905.01988>
- DSPy (`arXiv:2310.03714`) & GEPA (`arXiv:2406.11695`): <https://arxiv.org/abs/2310.03714>, <https://arxiv.org/abs/2406.11695>
