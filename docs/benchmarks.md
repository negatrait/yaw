# Benchmarks, QA Harness & Scale Telemetry

| Relation | Links |
| --- | --- |
| Owns code | `yaw/datasets.py`, `yaw/qa.py`, `yaw/optimize.py` |
| Rules | [FOUNDATIONAL.md](../FOUNDATIONAL.md), [AGENTS.md](../AGENTS.md) |
| Peers | [architecture.md](architecture.md), [retrieval-math.md](retrieval-math.md), [roadmap.md](roadmap.md) |

## 1. Tier-1 QA & GEPA Optimization (`yaw/qa.py`, `yaw/optimize.py`)

- **Bare `dspy.ReAct` QA (`yaw/qa.py`):** Zero `dspy.Module` / `dspy.BaseLM` / `dspy.Adapter` subclasses. Declares OpenAI-compatible function calling via `dspy.lm15.register_provider`, enforces `tool_choice="required"`, samples at `temperature=1.0`, exposes 4 read-only disk-hydration tools (`search_passages`, `lexical_grep`, `expand_neighbors`, `read_chunk`), and validates every inline `[chunk_id=<int>]` citation against non-`submit` `pred.history.messages` observations (`0` SQLite writes during QA).
- **Reflective Prompt Optimization (`yaw/optimize.py`):** Compiles bare `dspy.ReAct` instructions via `dspy.GEPA` into `.yaw/compiled_program.json` under `FileLock` with slice guards reserving parity/Tier-2 `[0, 10)` and `HELD_OUT_DATASETS`.

## 2. Reproducible Benchmark Commands (`scripts/`)

```powershell
uv run --locked python -m scripts.download_datasets [--dataset all]
uv run --locked python -m scripts.benchmark --dataset sample --mode retrieval
uv run --locked python -m scripts.watchdog --once [--artifact-dir PATH]
```

- `scripts/benchmark.py` streams float16 DPR baseline comparison in bounded `65,536`-row blocks (`_score_dpr_batched`, exact `(score DESC, pos ASC)` tie-breaking, `< 300 MiB` peak vs. stacking full `(N, D)` dense matrices in RAM) and evaluates `ExactMatch` / `F1` / `Recall@{1,2,5,10,20}`.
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
