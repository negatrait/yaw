# Benchmarks, QA Harness & Scale Telemetry

| Relation | Links |
| --- | --- |
| Owns code | `yaw/datasets.py`, `yaw/qa.py`, `yaw/optimize.py` |
| Rules | [FOUNDATIONAL.md](../FOUNDATIONAL.md), [AGENTS.md](../AGENTS.md) |
| Peers | [architecture.md](architecture.md), [retrieval-math.md](retrieval-math.md), [roadmap.md](roadmap.md) |

## 1. Tier-1 QA & 4-Stage GEPA Optimization (`yaw/qa.py`, `yaw/optimize.py`)

- **Thin `YawRuntime`-Delegated `dspy.ReAct` QA (`yaw/qa.py`):** Zero `dspy.Module` / `dspy.BaseLM` / `dspy.Adapter` subclasses. Declares OpenAI-compatible function calling via `create_lm` (`yaw/wiki/scout.py`, `dspy.lm15.register_provider`), enforces `tool_choice="required"`, samples at `temperature=1.0`, and builds 4 closure-bound tools (`search_passages`, `lexical_grep`, `expand_neighbors`, `read_chunk`) that delegate via `call_on_loop(rt, ...)` through `L3 yaw/runtime.py`. `aask_runtime` admits runs upfront under `admit_qa_run` (`async_query_sem` + `async_lm_sem`) against a generation-pinned `RetrievalIndex` snapshot and validates every inline `[chunk_id=<int>]` citation and `wiki:` card freshness (`0` SQLite writes during QA).
- **4-Stage Sequential GEPA (`yaw/optimize.py`, `yaw optimize dspy [--stage {all|scout|qa}] [--fresh]`):** Runs inside one isolated canonical `runtime_lifespan(run_cfg, live=True, ready_timeout=None, file_lock=lock)` session (`optimize_yaw.db`, `optimize_scout.json`, `optimize_program.json`, default `opt_dir / "wiki"`):
  1. **Stage 1 (`_collect_split_scout_examples`):** Tier-0 `arecall_payload(..., top_k=5, allow_scout=False)` across `trainset` and `valset`, collecting weak/incomplete-recall and refusal examples via `prepare_scout_context` (`trainset` and `valset` strictly separated).
  2. **Stage 2 (`_run_gepa_compile`):** Compiles bare `dspy.Predict(ScoutCardSignature)` via `dspy.GEPA` (`scout_gepa_metric`: `ABSTAIN` gating, `evaluate_scout_prediction`, and `0.35 * graph_edge_hit + 0.25 * vocab_bridge + 0.25 * source_recall + 0.15 * conciseness`), saving `.yaw/compiled_scout.json` (`optimize_scout.json`).
  3. **Stage 3 (`_warm_trainset_wiki`):** Calls `reload_scout_predictor`, runs live `arecall_payload(..., top_k=5, allow_scout=True)` on `trainset` only (`valset` never writes cards, keeping Stage 4 order-invariant), awaits `wait_for_scout_idle`, and logs Pass-1 vs Pass-2 `trainset` `Recall@5`.
  4. **Stage 4 (`_run_gepa_compile`):** Compiles bare `dspy.ReAct(QASignature)` (`make_qa_tools(rt, allow_scout=False)`) via `dspy.GEPA` over the warmed `RetrievalIndex`, saving `.yaw/compiled_program.json` (`optimize_program.json`) and `dspy_gepa_audit.json`.
- **Singleton `[0, 5+1)` Disjoint GEPA Split (`yaw/datasets.py`):** `select_disjoint_dev_indices(bundle, train_count=5, val_count=1)` + `parse_dataset_slice_spec` (`<dataset>@disjoint:<train>:<val>`) select `enterprise_rag_bench_dev` (`135 + 27`), `narrativeqa` Stories `0`/`1` (`5 + 1`, scoping only selected story docs when `full_corpus=False`), and lowest-index singleton components (`0` shared gold docs with `train`, `val`, or remaining `994 / 1,000` queries) on `musique`, `nq`, `popqa`, `hotpotqa`, and `2wikimultihopqa`. The default joined split yields **`165 train + 33 val = 198`** (`<= 35` GEPA val threshold) while leaving **`99.4%` (`994 / 1,000`)** of every full `1,000`-query benchmark 100% gold-doc-disjoint (with `HELD_OUT_DATASETS` guarded unless explicit `@disjoint`).

## 2. Reproducible Benchmark Commands (`scripts/`)

```powershell
uv run --locked python -m scripts.download_datasets [--dataset all]
uv run --locked python -m scripts.benchmark --dataset sample --mode retrieval [--passes 2] [--disjoint]
uv run --locked python -m scripts.watchdog --once [--artifact-dir PATH]
```

- `scripts/benchmark.py` boots isolated `runtime_lifespan(idx_cfg, live=True, ready_timeout=None)` for `mode in ("retrieval", "eval", "all")` (`mode="retrieval"` sets `enable_scout=False` unless `--passes > 1` or `--enable-scout` is passed; `mode="embeddings"` runs embedder probes directly without `runtime_lifespan`).
- `--passes N` drains queued scout cards via `wait_for_scout_idle(rt)` between passes and emits `pass_history` plus `pass_delta` (Pass-1 -> Final lift across `Recall@{1,2,5}`, `ExactMatch`, `F1`, and `num_wiki_docs`); `--disjoint` excludes the exact `select_disjoint_dev_indices(bundle, 5, 1)` dev indices from full-corpus benchmarks.
- `scripts/benchmark.py` also streams float16 DPR baseline comparison in bounded `65,536`-row blocks (`_score_dpr_batched`, exact `(score DESC, pos ASC)` tie-breaking, `< 300 MiB` peak vs. stacking full `(N, D)` dense matrices in RAM) and evaluates `ExactMatch` / `F1` / `Recall@{1,2,5,10,20}`.
- `scripts/evaluation.py` provides pure parity, Pareto, and integrity checks (`evaluate_benchmark_gate`, `evaluate_pareto_promotion_gate`, `check_benchmark_integrity`) over caller-supplied `gate_spec` dicts (such as `yaw/baselines.json` via `yaw.datasets.BASELINES`).

## 3. Verified Measurements

### Hybrid Retrieval (`M_EPIC4_KEFF`, `embeddinggemma-2`, 768-dim)
- **Sealed 5-Dataset Holdout (`[325, 625)`, `300`/DS = `1,500` queries):** `Pool Recall@5` = **`0.8044`** (`+0.0168` vs `M0_BASE` `0.7876`, `p_holm = 0.0004`, `MH AH@5 = 0.7256`, `MRR = 0.9057`, `49.8 / 88.4 ms` p50/p95; per-dataset `R@5`: `nq 0.7077`, `popqa 0.7067`, `musique 0.7017`, `2wikimultihopqa 0.9608`, `hotpotqa 0.9450`), clearing published `HippoRAG 2` (`7B NV-Embed-v2` + `70B Llama-3.3`, `1,000`/DS in `yaw/baselines.json`) 5-DS mean `Recall@5 = 0.7822`.
- **Untouched `[0, 25)` 5-Dataset Parity Gate (`25`/DS):** 5-DS mean `Recall@{1, 2, 5}` = **`0.4074 / 0.6786 / 0.8282`** (`popqa 0.8400`, `2wikimultihopqa 0.9600`, `hotpotqa 1.0000`, `nq 0.6577`, `musique 0.6833`).
- **Known Scope Limits (`Zero-Theater Disclosure`):** Full-scale `512k`-doc ERB (`P8-4`) indexing & `5,755`-query shootout have not yet been run end-to-end on local hardware, and `M_EPIC4_KEFF` Tier-1 `ReAct@6` + GEPA end-to-end QA lift on the holdout split remains to be measured.

### Synthetic `N = 2,083,651, D = 768` SoA Scale Probe (`2026-11-26`)
Measured in-process on Windows Python 3.14 / NumPy against packed `codes: uint8[96, 2_083_651]` (`190.76 MiB`):
- Baseline 2D fancy gather (`lut[row_idx, codes[:, s:e]].sum(axis=0)`, `block=4096`): `1,017.9 ms` p50 (`908.4 ms` min).
- L1-blocked 1-thread `rabitq_dot_lut` (`block=8192`): **`250.8 ms`** p50 (`250.1 ms` min, `4.06×` speedup, RSS `264.9 -> 296.9 MiB`); `eval_pos_beta_nats_lut` `46.1 ms` p50 (`total = 307.3 ms` p50).
- Rejected alternatives on the same hardware: `np.take(..., out=tmp_view); np.add(...)` (`425.5 ms` p50, `+69.7%`), `lut_rows[b].take` (`785.1 ms` p50), and `4T`/`8T` `ThreadPoolExecutor` (`236.9–408.8 ms` p50, GIL-bound on Python indexing loop).

## 4. External Literature References

- HippoRAG (`arXiv:2405.14831v3`): <https://arxiv.org/abs/2405.14831>
- HippoRAG 2 (`arXiv:2502.14802v1`): <https://arxiv.org/abs/2502.14802>
- MaxP Passage Retrieval (`arXiv:1905.01988`): <https://arxiv.org/abs/1905.01988>
- DSPy (`arXiv:2310.03714`) & GEPA (`arXiv:2406.11695`): <https://arxiv.org/abs/2310.03714>, <https://arxiv.org/abs/2406.11695>
