# DSPy QA, `lm15` Provider & GEPA Optimization (`yaw/qa.py`, `yaw/optimize.py`)

Status: active (`CS-4`..`CS-6`, `EVAL-5` `M_FINAL_1B`, `U4` shared `format_recall_text`, & `U6` `collect_tool_history` / `enterprise_rag_bench_dev` `GEPA`).

| Relation | Links |
| --- | --- |
| Governed by | [FOUNDATIONAL.md](../FOUNDATIONAL.md), [AGENTS.md](../AGENTS.md), [epic-1-hipporag-daemon.md](epic-1-hipporag-daemon.md) |
| Rules | [qa.md](../.agents/rules/qa.md): `yaw/qa.py`, `yaw/optimize.py`; [tests.md](../.agents/rules/tests.md): `tests/**/*.py`; [docs.md](../.agents/rules/docs.md): `docs/**/*.md` |
| Owns code | `yaw/qa.py`, `yaw/optimize.py` |
| Peers | [epic-1-hipporag-daemon.md](epic-1-hipporag-daemon.md): owns `yaw/core/` (`YawConfig.for_optimization`, `QAResult`, `YawRuntimeError`, `write_text_atomic`); [native-cocoindex-indexing.md](native-cocoindex-indexing.md): owns `yaw/pipeline/**/*.py` & `yaw/datasets.py` (`start_pipeline`, `update_pipeline_once`, `close_pipeline`, `make_dspy_embed_fn`, `resolve_slice_corpus_scope`, `build_bundle_benchmark_slice`, `compute_qa_em_f1`, bundled `yaw/baselines.json` `135/27` `enterprise_rag_bench_dev` quotas); [native-cocoindex-graph.md](native-cocoindex-graph.md): owns `yaw/retrieval/**/*.py` (`RetrievalIndex`, `search_index`, `lexical_search`, `expand_citation_neighbors`, `hydrate_ranked_passages`, `hydrate_passage`, `build_recall_payload`, `format_recall_text`); [epic-2-fastmcp-http.md](epic-2-fastmcp-http.md): owns `yaw/runtime.py`, `yaw/mcp_server.py` & `yaw/cli.py` (consumes `ask_question`; owns `resolve_program_path`, lazy `yaw optimize dspy`); [enterprise-rag-bench-training-plan.md](enterprise-rag-bench-training-plan.md): owns `scripts/{benchmark,download_datasets,verify_paper_parity_gate,evaluation}.py` consuming `yaw/qa.py`, `.yaw/compiled_program.json` & `yaw/datasets.py` (`135/27` `enterprise_rag_bench_dev` quotas); [epic-3-performance.md](epic-3-performance.md): owns `scripts/watchdog.py` (`dspy_status.json` & `dspy_gepa_audit.json` telemetry), retired `dspy.RLM` (`G6` Stop Rule), & deferred `ReAct @ 20` / `dspy.Flex` / `dspy.BetterTogether` scope; [coverage-plan.md](coverage-plan.md): owns `tests/**/*.py` (`tests/test_qa.py`, `tests/test_optimize.py`) |
| References | [model-evaluation.md](model-evaluation.md) (historical local hardware profiles), [DSPy lm15 migration guide](https://dspy.ai/current/community/normalized-lm-api-migration/), [Unsloth API](https://unsloth.ai/docs/basics/api) |
| Records | [inference-backend.md](reviews/inference-backend.md), [bare-bones-replacement-sprint.md](reviews/bare-bones-replacement-sprint.md), [epic-3-librarian-wiki-sprint.md](reviews/epic-3-librarian-wiki-sprint.md), [evaluation-inference.md](evaluation-inference.md), [evaluation.md](evaluation.md) |

---

<a id="1-zero-shot-optimization-reward-contract--runtime-binding-active-epic-1-rules"></a>

## 1. Bare `dspy.ReAct` QA & Zero Wrapper Subclasses (`yaw/qa.py`)

- **Zero Wrapper Subclasses (`FOUNDATIONAL.md §2`):** Production code never subclasses `dspy.Module`, `dspy.BaseLM`, or `dspy.Adapter`. `build_qa_agent(tools, *, max_iters=6, artifact_path=None) -> dspy.ReAct` instantiates bare `dspy.ReAct(QASignature, tools=list(tools), max_iters=max_iters)`. When loading a compiled artifact, it runs `_validate_compiled_program_schema(artifact_path)` (`"react"` required; `"generate_action"` rejected with `YawRuntimeError("INVALID_INPUT", ...)`), calls `agent.load(str(artifact_path))` and `agent.set_lm(None)` so deployment-owned endpoints and capacities from `yaw.toml` are never overwritten by serialized prompt state, and enforces `agent.react.update_config(tool_choice="required")`.
- **Zero-Shot, `temperature = 1.0` & Zero Silent Truncation:** Both student QA episodes (`yaw/qa.py`) and GEPA reflection (`yaw/optimize.py`) execute unconditionally at `temperature = 1.0` (`create_lm(cfg, temperature=1.0)`) so `gemma-4-e4b` tool calling avoids greedy repetition loops. Prompts, tool outputs, and GEPA instructions are never truncated (`[:max_chars]`); provider context overflows raise `ContextWindowExceededError` -> `YawRuntimeError("MODEL_ERROR", ...)` cleanly. When `cfg.max_output_tokens` is `None`, `max_tokens=None` leaves generation budget to the serving endpoint.
- **Four Read-Only Corpus Tools (`make_qa_tools`):**
  1. `search_passages(query, top_k=8)`: executes `search_index(index, q_vec, query_text=q, conn=db_conn, top_k=k, pool_k=max(k * 4, 50))` (decoupling `top_k` from `pool_k`) followed by `hydrate_ranked_passages(index, res.ranked, corpus_root, top_k=k)` (`max_chars=None` uncropped).
  2. `lexical_grep(query, top_k=10)`: executes zero-embedder `lexical_search` with `pool_k = max(k * 4, 50)` + `hydrate_ranked_passages`.
  3. `expand_neighbors(chunk_id, top_k=6)`: validates `chunk_id` in `index.id_to_pos`, executes `expand_citation_neighbors` with `pool_k = max(k * 4, 50)` + `hydrate_ranked_passages`.
  4. `read_chunk(chunk_id)`: hydrates the exact requested `chunk_id` via `_hydrate_ids` without span deduplication.
  Every DB access uses read-only `?mode=ro` handles (`open_readonly_db`) with zero SQLite writes during QA, and all four tools format results via the shared `L1` renderer `format_recall_text(build_recall_payload(passages))` (rendering `"No matching passages found."` when empty, expanded `(es-ee)` AST-island bounds `[chunk_id=<int>] (<rel_posix_path>:<es>-<ee>) score=<score>:` for `search_passages`/`lexical_grep`/`expand_neighbors` via `hydrate_ranked_passages(..., include_island=True)`, exact `(sl-el)` chunk bounds `[chunk_id=<int>] (<rel_posix_path>:<sl>-<el>) score=<score>:` for `read_chunk` via `_hydrate_ids`, and `[STALE ON DISK] <rel_posix_path>` when `stale=True`). On `Tier F-U4` (`2026-11-24`, `[400, 450) × 4`, `n = 200`, [evaluation-inference.md](evaluation-inference.md#49-tier-f-u4-sparse-slip-qa-ablation--mcp-toolresult-token-gate-2026-11-24)), forwarding `index`/`search_result` (`certainty:` + `next:` + `links:`) into `search_passages` scored `EM 0.4500 vs 0.4150` (`+0.0350 [-0.0150, +0.0850]`) and `F1 0.599426 vs 0.561497` (`+0.037929 [-0.006016, +0.082807]`) while failing both token gates (`total_episode_tokens_ratio = 1.316921 > 1.00`, `mean_obs_tokens_per_call_ratio = 1.496126 > 1.08`), settling **`qa_retained=False`**: `yaw/qa.py` retains `format_recall_text(build_recall_payload(passages))` **without** `certainty:`/`next:`/`links:` annotations.
- **Strict `[chunk_id=<int>]` Citation Grounding (`collect_tool_history`, `_seen_chunks_from_observations`, `ask_question`):**
  - Verifies `termination_reason in (None, "submit", "forced_submit")` and non-empty `answer` (`MODEL_ERROR` otherwise).
  - `ask_question` invokes `pred = agent(question=q)` and `collect_tool_history(pred)`, which reads native `dspy.ReAct` `pred.history.messages` directly via `iter_tool_observations` and `_seen_chunks_from_observations` (zero `BaseCallback` collector required after `dspy.RLM` retirement). Parses `[chunk_id=<int>]` blocks (`_CITATION_BLOCK_RE`, including comma/semicolon lists) and validates every cited integer against observations matching `_PASSAGE_HEAD_RE` (so bare IDs in `next:`/`links:` lines are rejected with `MODEL_ERROR`) and `index.id_to_pos`.
  - Re-hydrates cited passages from disk (`_hydrate_ids`, up to `max_citations=5`); any stale citation (`HydratedPassage.stale_on_disk=True` / payload `"stale": True`, rendered `[STALE ON DISK] <rel_posix_path>`) passes `_PASSAGE_HEAD_RE` and aborts immediately with `YawRuntimeError("CONSISTENCY_ERROR", ...)`. `ABSTAIN_REPLY = "Insufficient references in corpus"`.

---

## 2. Canonical `dspy.GEPA` Instruction Optimization (`yaw/optimize.py`)

- **Rich-Feedback Metric (`qa_gepa_metric`):**
  - 5-argument GEPA metric `(gold, pred, trace, pred_name, pred_trace) -> ScoreWithFeedback`.
  - Evaluates `strip_inline_citations(raw_ans)` against `gold_answers` via `compute_qa_em_f1` (`yaw/datasets.py`), inspects tool calls and observations via `collect_tool_history(pred)` (reading native `pred.history.messages` via `iter_tool_observations` and `_seen_chunks_from_observations`), and scores inline citation grounding `cite_score`.
  - When `gold_docs` are provided, computes `score = 0.55 * f1 + 0.15 * em + 0.15 * cite_score + 0.15 * ev_recall` (otherwise `0.65 * f1 + 0.20 * em + 0.15 * cite_score`) alongside diagnostic feedback on F1/EM, citation grounding, and missing evidence coverage.
- **Bare `dspy.ReAct` Instruction Proposer (`make_react_instruction_proposer`):**
  - Strips duplicated `"tools"` schemas from `reflective_dataset` `Inputs` and exposes `list_examples()` and `inspect_example(index, field="")` tools (raising native `TypeError`/`IndexError`/`KeyError` -> `is_error=True` on invalid arguments) to bare `dspy.ReAct(ProposeInstruction, tools=[list_examples, inspect_example], max_iters=max_iters)` with `tool_choice="required"`.
  - Runs at `temperature = 1.0` under `with dspy.context(lm=reflection_lm):`, rejecting un-submitted trajectories or empty instructions without silent truncation.
- **Sandbox Lifecycle & Held-Out Slice Guard (`optimize_dspy`, `_compile_dspy`):**
  - `optimize_dspy(..., db_override=..., wiki_root=None)` resolves optimization paths via `cfg.for_optimization(db_override=..., wiki_root=...)` relying on `YawConfig.__post_init__` (`_resolve_optional_wiki_root`) as SSOT (`wiki_root` kept outside `_DEFAULT_RELATIVE_PATHS` so `None` survives `replace(...)`): `optimize_yaw.db`, `optimize_program.json` (or `optimize_program_<suffix>.json` in both `db_override is None` and `suffix == ""` branches), `dspy_gepa_audit.json`, `dspy_status.json`, and `gepa_logs/`, while keeping `.yaw/coco_lmdb` shared for memoization, serialized by `FileLock(opt_cfg.lock_path, timeout=0)` (`BUSY` when contended). At inference time, `resolve_program_path` in `yaw/runtime.py` resolves `.yaw/compiled_program.json` exclusively (`.yaw/qa_program.json` fallback retired).
  - Enforces `_guard_optimization_slice`: raises `YawRuntimeError("INVALID_INPUT", ...)` on any `HELD_OUT_DATASETS` corpus (`enterprise_rag_bench_bench` at any offset), on `enterprise_rag_bench_dev` when `query_offset >= 162` or `query_offset + max_queries > 162`, and on `TIER2_CORPORA | DEFAULT_PARITY_DATASETS` when `query_offset < 10`, keeping held-out evaluation strictly uncontaminated.
  - `_load_slice` delegates to `build_bundle_benchmark_slice`; `_build_train_val_splits` honors `spec["train_partition_size"]` (`135` train / `27` val on `enterprise_rag_bench_dev`), indexes prepared v2 `.md` slices via `resolve_slice_corpus_scope` + `start_pipeline` / `update_pipeline_once` (`--fresh` drops & wipes `.yaw/optimize_*`), builds `RetrievalIndex`, runs `_compile_dspy` directly under `with dspy.context(lm=s_lm):` (zero callback collector), saves `optimize_program.json`, and emits `agent_mode`, `max_iters`, and `wiki_root` in `dspy_gepa_audit.json` + atomic `dspy_status.json`.

---

<a id="5-post-epic-2-roadmap-tool-driven-orchestration-via-dspyflex"></a>

## 3. Retired `dspy.RLM` & Deferred `ReAct @ 20` / `dspy.Flex` Scope

`dspy.RLM` (Deno WASM REPL) is permanently retired from `yaw/` under the `G6` Stop Rule ([epic-3-performance.md §Decisions](epic-3-performance.md#decisions)) in favor of bare `dspy.ReAct` over bounded read-only corpus tools; `ReAct @ 20` compilation is deferred until after `E3-P8` ([epic-3-streaming-scale-plan.md](reviews/epic-3-streaming-scale-plan.md)), while `dspy.Flex` / `dspy.BetterTogether` research remains parked in [epic-3-performance.md](epic-3-performance.md).

---

<a id="6-inference-backend-contract-dspy-lm15-zero-provider-plumbing"></a>

## 4. Inference Backend Contract: DSPy `lm15` (`create_lm` in `yaw/qa.py`)

- **Config-Only Backend Selection:** `create_lm(cfg, *, temperature=1.0) -> dspy.LM` targets any OpenAI-compatible `/v1/chat/completions` endpoint via `cfg.provider`, `cfg.qa_model`, `cfg.base_url`, and `cfg.api_key` (`UNSLOTH_STUDIO_AUTH_TOKEN` or `OPENAI_API_KEY`).
- **Native `lm15` Provider Declaration:** When `model.startswith("openai/")`, `create_lm` registers `"yaw-openai"` via public `dspy.lm15.register_provider(ProviderDefinition.chat(AccessPolicy(provider="yaw-openai", base_url=cfg.base_url, supports=EndpointSupport(complete=True), auth_modes=("bearer",)), compat=OpenAIChatCompat(max_tokens_field="max_tokens")), supports=ModelSupport(function_calling=True), replace=True)` and returns `dspy.LM(model, model_type="chat", engine="lm15", temperature=temperature, max_tokens=cfg.max_output_tokens, cache=False, num_retries=3, api_base=cfg.base_url, api_key=cfg.api_key or "yaw")`.
- **Fail-Fast & Zero Custom Plumbing:** Transient retries use `dspy.LM(num_retries=3)` exclusively (`0` custom retry loops, `0` custom `BaseLM` / `Adapter` subclasses, `0` GBNF/XML/token parsers). Exhausted retries, auth errors, or overflow errors propagate immediately as typed failures.

## 5. Quality Gates & Verification

Real-substrate tests live in `tests/test_qa.py` and `tests/test_optimize.py` (loopback HTTP `OpenAI`-compatible chat/tool endpoints, unmocked `RetrievalIndex` + SQLite `?mode=ro` fixtures, shared `format_recall_text(build_recall_payload(...))` + `pool_k` parity, native `pred.history.messages` `collect_tool_history` / `iter_tool_observations` / `_seen_chunks_from_observations` isolation, `_validate_compiled_program_schema` `"generate_action"` rejection, inline `[chunk_id=<int>]` verification, bare-ID `next`/`links` `MODEL_ERROR` rejection, `[STALE ON DISK]` `stale` / `stale_on_disk` `CONSISTENCY_ERROR`, `HELD_OUT_DATASETS` / `enterprise_rag_bench_dev` `162` / `[0, 10)` slice guards, and `FileLock` contention).

```powershell
uv run --offline --locked ty check
uv run --offline --locked ruff check
uv run --offline --locked ruff format --check
uv run --offline --locked pytest -o addopts="" tests/test_qa.py tests/test_optimize.py
git diff --check
```

### Decisions

- 2026-11-12, user: "use lm15 (https://dspy.ai/current/community/normalized-lm-api-migration/) and zero custom plumbing! Spec it."
- 2026-11-12, user: "Would maybe be nice to have a solution that allows changing the inference [...] what if, at some stage, I want to use OpenAI paid API to run yaw? And production usually likes vLLM?"
- 2026-11-12, user: inference backend is Unsloth at `http://127.0.0.1:8888/v1`, aliases `embeddinggemma-2` and `gemma-4-e4b` (implemented in commit `7fbec2b`).
- 2026-11-13, user (pointing at the completions endpoint): "You get logprobs by calling the OpenAI-compatible **completions** endpoint with the `logprobs` parameter, then reading `response.choices[0].logprobs.content[0][\"top_logprobs\"]`."
- 2026-11-13, user *(Superseded by `CS-4` / `EVAL-5`)*: Route B, minimal code change for now. The 150 tok/s average compared to 60 tok/s on lemonade is what I need right now, to be able to pass the epic 1 gates in reasonable time. Might be worth revisiting when epic 1 is officially closed. You'll also need to check the embeddinggemma-2 embedder. Also: The gemma-4 thinking contract requires the <|think|> token as the first token, see the model card.\n- Resolved by the 2026-11-13 decision: structured-output and logprob route is Route B (text completions). Implemented in inference/completions.py:GemmaCompletionsEngine (a dspy.LM(engine=...) that renders the Gemma 4 turn format and posts grammar + integer logprobs to /v1/completions); worker roles only, orchestrator roles keep the chat path. Revisit Route A after Epic 1 closes.\n- Still pending: reasoning mode for orchestrator roles on the chat route, registry preflight (§6.4 Open items). Pre-call sizing was resolved by the bounded-batch decision below.

- 2026-11-13, wiring audit user decision: "Apply the spec’s bounded-batch approach".
  Pre-call exact token counting is retired. Semantic packets use
  `semantic_adjudication_batch_size` pairs. Reflection final formatted requests use
  the explicit `reflection_input_chars` cap (default 65536 characters), without
  claiming equivalence to tokens. Native provider context errors propagate. Actual
  token usage comes only from DSPy response usage; no surrogate tokenizer.

### Generation capacity ownership

Omitted `max_output_tokens` (`None`) passes `max_tokens=None` through `dspy.LM(..., engine="lm15")`, leaving generation capacity to the serving endpoint without automatic output-token scaling. Explicit positive `max_output_tokens` values (`>= 1`, validated in `YawConfig`) are transmitted directly; prompts, tool outputs, and GEPA instructions are never silently truncated (provider context overflows raise `ContextWindowExceededError` -> `YawRuntimeError("MODEL_ERROR", ...)`).
