# EnterpriseRAG-Bench Dataset, Benchmark & Evaluation Plan

Status: active (clean-slate modular `M_FINAL_1B`, `5c4b115`; Sprint `3.1` `L0`–`L6` DAG; Sprint `3.3` `U6` disjoint `enterprise_rag_bench_dev`/`bench` & `ReAct @ 6` `dev` GEPA).

| Relation | Links |
| --- | --- |
| Governed by | [FOUNDATIONAL.md](../FOUNDATIONAL.md), [AGENTS.md](../AGENTS.md), [epic-1-hipporag-daemon.md](epic-1-hipporag-daemon.md) |
| Rules | [tests.md](../.agents/rules/tests.md): `scripts/**/*.py`; [docs.md](../.agents/rules/docs.md): `docs/**/*.md` |
| Owns code | `scripts/benchmark.py`, `scripts/download_datasets.py`, `scripts/verify_paper_parity_gate.py`, `scripts/evaluation.py` |
| Peers | [epic-1-hipporag-daemon.md](epic-1-hipporag-daemon.md): owns `yaw/core/` (`YawConfig`, `configure_logging`, `format_doc_for_embedding`, `format_query_for_embedding`, `write_text_atomic`); [native-cocoindex-indexing.md](native-cocoindex-indexing.md): owns `yaw/datasets.py` & `yaw/pipeline/**/*.py` (bundle preparation/validation, `partition_enterprise_rag_bench`, `prepare_sharded_dataset_bundle`, `build_bundle_benchmark_slice`, `resolve_slice_corpus_scope`, `start_pipeline`, `update_pipeline_once`, `score_retrieval_recalls`, `score_qa_em_f1`, bundled `yaw/baselines.json`); [native-cocoindex-graph.md](native-cocoindex-graph.md): owns `yaw/retrieval/**/*.py` (`build_retrieval_index`, `search_index`, `hydrate_ranked_passages`); [dspy-improvements.md](dspy-improvements.md): owns `yaw/qa.py` & `yaw/optimize.py` (`make_react_instruction_proposer`, `qa_gepa_metric`, `optimize_dspy`, `optimize_program.json`, `.yaw/compiled_program.json`); [epic-3-performance.md](epic-3-performance.md): owns `scripts/watchdog.py` & tracks shipped `M_FINAL_1B` parity benchmarks + post-`E3-P8` `ReAct @ 20` / `bench` shootout; [coverage-plan.md](coverage-plan.md): owns `tests/**/*.py` (`tests/test_benchmark*.py`, `tests/test_download_datasets.py`, `tests/scripts/test_{download_edges,evaluation,parity_rendering}.py`) |
| References | [yaw/baselines.json](../yaw/baselines.json), [outputs/benchmarks/consolidated_historical_baselines.json](../outputs/benchmarks/consolidated_historical_baselines.json), [arxiv-2502.14802v1-hipporag2.md](arxiv-2502.14802v1-hipporag2.md), [archive/pre-epic2-memo.md](archive/pre-epic2-memo.md) (historical context) |
| Records | [evaluation.md](evaluation.md), [bare-bones-replacement-sprint.md](reviews/bare-bones-replacement-sprint.md), [mdl-dag-sprint.md](reviews/mdl-dag-sprint.md), [epic-3-librarian-wiki-sprint.md](reviews/epic-3-librarian-wiki-sprint.md) |

---

## 1. Consolidated Benchmark Reference Targets

Upstream `hipporag` is permanently retired (`0` imports repository-wide). YAW benchmarks compare against **two explicit frozen targets** stored in [yaw/baselines.json](../yaw/baselines.json) and [outputs/benchmarks/consolidated_historical_baselines.json](../outputs/benchmarks/consolidated_historical_baselines.json):

1. **Target 1 (`MONKEYPATCHED_HIPPORAG_BASELINES`):** Historical local runs of upstream HippoRAG 2 on the legacy `Qwen3-4B-Instruct-2507-GGUF` + `embeddinggemma-300m-GGUF` setup (never re-executed).
2. **Target 2 (`PAPER_BASELINES`):** Published HippoRAG 2 paper results (`Llama-3.3-70B-Instruct` + `NV-Embed-v2`, `arXiv:2502.14802v1`).

| Dataset | Eval Queries | Candidate Docs | Target 1: Local Upstream HippoRAG 2 (`Qwen3-4B` + `EmbeddingGemma`) | Target 2: Published Paper SOTA (`Llama-3.3-70B` + `NV-Embed-v2`) |
| :--- | :---: | :---: | :--- | :--- |
| **`popqa`** | 25 | 70 | **R@1**: `0.500` \| **R@2**: `0.580` \| **R@5**: `0.720`<br/>**EM**: `0.360` \| **F1**: `0.5956` | **R@2**: `0.439` \| **R@5**: `0.517`<br/>**EM**: `0.490` \| **F1**: `0.562` |
| **`2wikimultihopqa`** | 25 | 307 | **R@1**: `0.450` \| **R@2**: `0.780` \| **R@5**: `0.960`<br/>**EM**: `0.360` \| **F1**: `0.4923` | **R@2**: `0.762` \| **R@5**: `0.904`<br/>**EM**: `0.650` \| **F1**: `0.710` |
| **`hotpotqa`** | 25 | 344 | **R@1**: `0.400` \| **R@2**: `0.740` \| **R@5**: `0.960`<br/>**EM**: `0.200` \| **F1**: `0.3964` | **R@2**: `0.835` \| **R@5**: `0.963`<br/>**EM**: `0.627` \| **F1**: `0.755` |
| **`musique`** | 10 | 197 | **R@1**: `0.183` \| **R@2**: `0.317` \| **R@5**: `0.542`<br/>**EM**: `0.200` \| **F1**: `0.3000` | **R@2**: `0.456` \| **R@5**: `0.780`<br/>**EM**: `0.485` \| **F1**: `0.633` |
| **`lveval`** | 25 | 70 | **R@1**: `0.440` \| **R@2**: `0.640` \| **R@5**: `0.740`<br/>**EM**: `0.240` \| **F1**: `0.3401` | **EM**: `0.080` \| **F1**: `0.129`<br/>*(Long-Context 256k)* |
| **`narrativeqa`** | 25 | 70 | **R@1**: `0.100` \| **R@2**: `0.160` \| **R@5**: `0.280`<br/>**EM**: `0.080` \| **F1**: `0.1384` | **EM**: `0.180` \| **F1**: `0.259` |
| **`nq`** | 1 | 20 | **R@1**: `0.000` \| **R@2**: `0.000` \| **R@5**: `1.000`<br/>**EM**: `0.000` \| **F1**: `0.0000` | **R@2**: `0.456` \| **R@5**: `0.780`<br/>**EM**: `0.485` \| **F1**: `0.633` |

---

## 2. Owned Benchmark/Dataset Tooling & EnterpriseRAG-Bench Quotas

1. **Prepared v2 `.md` Bundles (`scripts/download_datasets.py`, consuming `yaw/datasets.py` owned by [native-cocoindex-indexing.md](native-cocoindex-indexing.md)):**
   - `scripts/download_datasets.py` streams upstream/parquet datasets directly (or validates local bundles with `--check`) into UTF-8 Markdown files: `documents/<document_filename(doc_id)>.md` for standard corpora, or 2-char hash-sharded `documents/<h[:2]>/<doc_id>.md` (`document_shard_path` + `prepare_sharded_dataset_bundle`) for disjoint `enterprise_rag_bench_dev` / `enterprise_rag_bench_bench` via `partition_enterprise_rag_bench` (`--max-distractors`, `--prune`; legacy `--source-dir` JSON staging and raw-JSON fallback retired), accompanied by `evaluation/questions.json` and SHA-256 `manifest.json`.
   - `DatasetBundle` provides `read_questions`, `read_docs_by_ids`, and `corpus_texts_by_ids` without duplicate `validate_dataset_bundle` passes (`prepare_dataset_bundle` and `validate_dataset_bundle` use `rglob("*")` + `is_relative_to(docs_root)`). `resolve_slice_corpus_scope` emits `("**/*.md",)` for full corpora and `Path(d.path).relative_to("documents").as_posix()` when sliced; `build_bundle_benchmark_slice` loads `manifest.json` directly for `full_corpus_slice: true` corpora, hydrating only `questions.json` + `expected_doc_ids` gold docs (applying proportional `category_quotas` subsampling when `max_queries < len(samples)`).
2. **Disjoint EnterpriseRAG-Bench Partition & Category Quotas (`yaw/baselines.json`):**
   - Replaced `"enterprise_rag_bench"` with disjoint `"enterprise_rag_bench_dev"` (`"held_out": false`, `"full_corpus_slice": true`, `train_partition_size = 135`, `seed = 42`; `135` train / `27` val = `162` queries across 10 categories) and `"enterprise_rag_bench_bench"` (`"held_out": true`, `"full_corpus_slice": true`; `338` held-out `[162:500]` queries + disjoint gold/distractor docs):
     `Basic: [33, 5]`, `Semantic: [25, 4]`, `Intra-Document Reasoning: [15, 3]`, `Project Related: [15, 3]`, `Constrained: [11, 2]`, `Conflicting Info: [8, 2]`, `Completeness: [8, 2]`, `Miscellaneous: [8, 2]`, `Info Not Found: [8, 2]`, `High Level: [4, 2]`.
3. **Evaluation & Gate Harnesses (`scripts/benchmark.py`, `scripts/evaluation.py`, `scripts/verify_paper_parity_gate.py`):**
   - `scripts/benchmark.py` executes single-pass `build_bundle_benchmark_slice` over `yaw/pipeline/`, `yaw/retrieval/` (`RetrievalIndex`), and `yaw/qa.py` (`build_qa_agent`, `ask_question`), adding `--wiki-root`, `--react-max-iters`, `--resume-dir`, shared `_index_cache_fingerprint`, `num_wiki_docs`, and per-query/aggregate token & turn metrics.
   - `scripts/evaluation.py` adds `paired_bootstrap_ci`, `holm_bonferroni`, `evaluate_pareto_promotion_gate`, `run_b5_random_controls`, and `num_wiki_docs` support in `check_benchmark_integrity`, alongside `RetrievalRecall`, `QAExactMatch`, `QAF1Score`, and `evaluate_benchmark_gate`; `scripts/verify_paper_parity_gate.py` compares against Target 1 (`MONKEYPATCHED_HIPPORAG_BASELINES`), Target 2 (`PAPER_BASELINES`), and Standard DPR (`--compiled-program .yaw/compiled_program.json`).
4. **GEPA Optimization Sandbox & `U6` `ReAct @ 6` Run (Peer `yaw/optimize.py`, [dspy-improvements.md](dspy-improvements.md)):**
   - Default `[optimization]` config (`yaw.toml`) targets `datasets = ["enterprise_rag_bench_dev"]`, `max_queries = 162`, `query_offset = 0`, `auto = "light"`, `react_max_iters = 6` inside `.yaw/optimize_*` while sharing `.yaw/coco_lmdb` (`--fresh` wipes `.yaw/optimize_*`), saving `.yaw/optimize_program.json` (promoted to `.yaw/compiled_program.json` SSOT). `_guard_optimization_slice` rejects `HELD_OUT_DATASETS` (`enterprise_rag_bench_bench`), `enterprise_rag_bench_dev` outside `[0:162]`, and parity/Tier-2 `[0, 10)`.
   - **Completed `U6` Dev GEPA (`ReAct @ 6`):** Compiled on `enterprise_rag_bench_dev` (`901` docs with `--max-distractors 2000`, `135` train / `27` val, `wiki_root = None`), evaluating `14` candidates (`P0..P13`) from seed `0.3472` to best `P8 = 0.4703` (`+0.1231`), promoted to `.yaw/compiled_program.json` (`sha256: d8cf4446477a4455b86872b17172aa19535f9b76aa4b84ef7304cae7cec449db`).
   - **`2026-11-25` Scope Decision:** `ReAct @ 20` GEPA compilation, the `5,755`-query `bench` shootout (`Holm m = 2` + Pareto gate), and `--wiki-root` lift are deferred until after `E3-P8` ([epic-3-streaming-scale-plan.md](reviews/epic-3-streaming-scale-plan.md)); `dspy.RLM` remains permanently retired (`G6` Stop Rule).

---

## 3. Domain Containment & Non-Goals

- `yaw/datasets.py` (`L1`, owned by [native-cocoindex-indexing.md](native-cocoindex-indexing.md), bundling `yaw/baselines.json`) and `yaw/optimize.py` (`L5`, owned by [dspy-improvements.md](dspy-improvements.md)) obey `tests/core/test_architecture.py` containment; this spec owns `scripts/{benchmark,download_datasets,evaluation,verify_paper_parity_gate}.py`.
- Zero `hipporag` imports anywhere in `yaw/`, `scripts/`, or `tests/`.
- Zero custom optimization scripts or legacy `yaw/daemon/` / `YawProgram` / `sqlite-vec` / `dspy.RLM` dependencies.

---

## 4. Verification & Quality Gates

1. **Bundle Preparation & Integrity Check:**
   ```powershell
   uv run --offline --locked python -m scripts.download_datasets --dataset enterprise_rag_bench_dev --max-distractors 2000 --prune
   uv run --offline --locked python -m scripts.download_datasets --dataset enterprise_rag_bench_dev --check
   ```
2. **Dev GEPA Compilation (`ReAct @ 6`) & Parity Gate:**
   ```powershell
   uv run --offline --locked yaw optimize dspy --dataset enterprise_rag_bench_dev --fresh
   uv run --offline --locked python -m scripts.verify_paper_parity_gate --compiled-program .yaw/compiled_program.json --mode eval
   ```
3. **Standalone Post-`E3-P8` Commands (`ReAct @ 20` GEPA + `5,755`-Query `bench` + `--wiki-root` Lift):**
   ```powershell
   # 1) Full-corpus ERB dev hydration & ReAct @ 20 GEPA compile (after E3-P8 streaming scale lands)
   uv run --offline --locked python -m scripts.download_datasets --dataset enterprise_rag_bench_dev --prune
   uv run --offline --locked yaw config set inference.react_max_iters 20
   uv run --offline --locked yaw optimize dspy --dataset enterprise_rag_bench_dev --fresh

   # 2) Full-corpus ERB bench + 7 HippoRAG_2 datasets (5,755 queries total; Holm m=2 + Pareto gate via scripts/evaluation.py)
   uv run --offline --locked python -m scripts.download_datasets --dataset enterprise_rag_bench_bench --prune
   uv run --offline --locked python -m scripts.benchmark --dataset enterprise_rag_bench_bench --full-corpus --compiled-program .yaw/compiled_program.json --react-max-iters 6 --resume-dir outputs/benchmarks/u6_bench_react6
   uv run --offline --locked python -m scripts.benchmark --dataset enterprise_rag_bench_bench --full-corpus --compiled-program .yaw/optimize_program.json --react-max-iters 20 --resume-dir outputs/benchmarks/u6_bench_react20

   # 3) Library-card (wiki) lift on held-out bench using the frozen winning compiled program
   uv run --offline --locked python -m scripts.benchmark --dataset enterprise_rag_bench_bench --full-corpus --compiled-program .yaw/compiled_program.json --wiki-root wiki --resume-dir outputs/benchmarks/u6_bench_wiki
   ```
4. **Mandatory Quality Gates:**
   ```powershell
   uv run --offline --locked ty check
   uv run --offline --locked ruff check
   uv run --offline --locked ruff format --check
   uv run --offline --locked pytest -o addopts="" tests/test_datasets.py tests/test_optimize.py
   git diff --check
   ```
