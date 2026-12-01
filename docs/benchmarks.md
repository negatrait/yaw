# Benchmarks, QA Harness & Scale Telemetry

| Relation | Links |
| --- | --- |
| Owns code | `yaw/datasets/*.py`, `yaw/qa.py`, `yaw/optimize/*.py` |
| Rules | [FOUNDATIONAL.md](../FOUNDATIONAL.md), [AGENTS.md](../AGENTS.md) |
| Peers | [architecture.md](architecture.md), [retrieval-math.md](retrieval-math.md), [roadmap.md](roadmap.md) |

## 1. Tier-1 QA & 4-Stage GEPA Optimization (`yaw/qa.py`, `yaw/optimize/`)

- **Thin `YawRuntime`-Delegated `dspy.ReAct` QA (`yaw/qa.py`):** Zero `dspy.Module` / `dspy.BaseLM` / `dspy.Adapter` subclasses. Declares OpenAI-compatible function calling via `create_lm` (`yaw/wiki/scout.py`, `dspy.lm15.register_provider`), enforces `tool_choice="required"`, samples at `temperature=1.0`, wraps `read_react_dspy_artifact` + `is_abstain_reply`, and builds 4 closure-bound tools (`yrt.build_dspy_tools`: `search_passages` running `recall_payload_sync` directly on worker thread, `lexical_grep`, `expand_neighbors`, `read_chunk`). `aask_runtime` admits runs upfront under `admit_qa_run` (unified `active_queries` under `state_lock` + `async_lm_sem`) with an upfront `EMPTY_INDEX` check, and `ask_question` validates and hydrates every inline `[chunk_id=<int>]` citation against `seen_scores`, the post-episode live `RetrievalIndex` (unless an explicit `index_snapshot` override is passed), and live `wiki:` disk freshness (`CONSISTENCY_ERROR` on drift, `0` SQLite writes during QA).
- **4-Stage Sequential GEPA (`yaw/optimize/`, `yaw optimize dspy [--stage {all|scout|qa}] [--fresh]`):** Runs inside one isolated canonical `runtime_lifespan(run_cfg, live=True, ready_timeout=None, file_lock=lock)` session (`optimize_yaw.db`, `optimize_scout.json`, `optimize_program.json`, `optimize_coco/coco_lmdb`, default `opt_dir / "optimize_wiki"`):
  1. **Stage 1 (`collect_split_scout_examples`):** Tier-0 `arecall_payload(..., top_k=20, allow_scout=False)` across `trainset` and `valset`, scoring `corpus_recall_5` over the top 5 non-stale non-`wiki:` passages (`[:5]` after filtering) for parity with `scripts/benchmark.py`, while slicing `passages[:5]` before `should_queue_scout` / `prepare_scout_context` (`trainset` and `valset` strictly separated).
  2. **Stage 2 (`_run_gepa_compile`):** Compiles bare `dspy.ReAct(ScoutCardSignature)` (`build_scout_predictor` over `yrt.build_dspy_tools(..., allow_scout=False, include_title=True)`, `SCOUT_MAX_ITERS = 10`, `tool_choice="required"`) via native `dspy.GEPA` (`InstructionProposalSignature` + `scout_gepa_metric`: `ABSTAIN` gating, `evaluate_scout_prediction`, full-corpus Gold-Document Set F1, `CitationGraph` edge hit, length-invariant Shannon DF vocab bridge, and query capture), saving `.yaw/compiled_scout.json` (`optimize_scout.json`).
  3. **Stage 3 (`warm_trainset_wiki`):** Calls `reload_scout_predictor`, runs live `arecall_payload(..., top_k=20, allow_scout=True)` on `trainset` only (`valset` never writes cards, keeping Stage 4 order-invariant), awaits `wait_for_scout_idle`, and logs Pass-1 vs Pass-2 `trainset` `corpus_recall_5` (`top_k=20`).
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
- `scripts/benchmark.py` also streams float16 DPR baseline comparison in bounded `65,536`-row blocks (`_score_dpr_batched`, exact `(score DESC, pos ASC)` tie-breaking, `< 300 MiB` peak vs. stacking full `(N, D)` dense matrices in RAM) and evaluates `ExactMatch` / `F1` / `Recall@{1,2,5,10,20}`.
- `scripts/evaluation.py` provides pure parity, statistical, Pareto, and integrity checks (`evaluate_benchmark_gate`, `paired_bootstrap_ci`, `paired_bootstrap_test`, `holm_bonferroni`, `evaluate_pareto_promotion_gate`, `run_b5_random_controls`, `check_benchmark_integrity`) over caller-supplied `gate_spec` dicts (such as `yaw/baselines.json` via `yaw.datasets.BASELINES`); `paired_bootstrap_test` returns deterministic `mean_delta`, 95% bootstrap CI (`ci_low`, `ci_high`), and one-sided sign-flip `p_value` for exit-gate verification.

## 3. Verified Measurements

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
- **Known Scope Limits (`Zero-Theater Disclosure`):** Full-scale `512k`-doc ERB (`P8-4`) indexing & `5,755`-query shootout have not yet been run end-to-end on local hardware, and `0.9.0` Scout Pass-1 -> Pass-2 retrieval/QA lift leaves substantial headroom vs. `R@20` (`0.9382`); `1.0.0-rc1` Gates 1–3 in [roadmap.md](roadmap.md) target full-stack end-to-end Scout training, closed-loop recall telemetry, and `<= 125 ms` full-`Keff` latency.

### Coarse 4-Bit IVF & Blocked `rabitq_dot_lut` Scale Probe (`2026-12-01`)
Measured in-process on Windows Python 3.14 (`D = 768`) against `rabitqlib 0.9.0` (`IvfIndex`, `nbits=4`, exact quantization) and `32,768`-blocked single-thread `rabitq_dot_lut`:

| Workload (`D = 768`) | Exact `rabitq_dot_lut` `p50` | `CoarseIvfIndex` (`nbits=4`) Config | IVF Build | IVF `p50` / `p95` | Notes |
| --- | --- | --- | --- | --- | --- |
| Real `93,142` (`embeddinggemma-2`, 7 DBs) | `17.65 ms` (`24.24 ms` p95) | `K=305, nprobe=35, k=610` | `1.08 s` | **`1.11 / 1.46 ms`** | **`R@20 = 0.9335`**, **`R@50 = 0.9376`** vs. exact `f32`; SQLite `sync_full = 4.07 s` (`39.1 MiB`), `cold_load = 98.9 ms`, `10`-chunk delta `920.3 ms` |
| Scaled `500,000` (from `93,142` manifold) | `88.23 ms` | `K=707, nprobe=54, k=1414` | `8.69 s` | **`3.16 / 4.04 ms`** | `+206.6 MiB` RSS |
| Scaled `2,000,000` (from `93,142` manifold) | `405.22 ms` | `K=1414, nprobe=76, k=2828` | `84.03 s` | **`8.68 / 10.26 ms`** | `+1,056.9 MiB` incremental IVF RAM (`220 MiB` at `nbits=1` / `785 MiB` disk at `nbits=4`) |

- Earlier synthetic `N = 2,083,651, D = 768` SoA `1`-bit baseline (`2026-11-26`): `rabitq_dot_lut` `250.8 ms` p50 (`1,017.9 ms` naive 2D gather), `eval_pos_beta_nats_lut` `46.1 ms` p50.

## 4. External Literature References

- HippoRAG (`arXiv:2405.14831v3`): <https://arxiv.org/abs/2405.14831>
- HippoRAG 2 (`arXiv:2502.14802v1`): <https://arxiv.org/abs/2502.14802>
- MaxP Passage Retrieval (`arXiv:1905.01988`): <https://arxiv.org/abs/1905.01988>
- DSPy (`arXiv:2310.03714`) & GEPA (`arXiv:2406.11695`): <https://arxiv.org/abs/2310.03714>, <https://arxiv.org/abs/2406.11695>
