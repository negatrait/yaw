# Instructions for Coding Agents

> [!NOTE] YAW is the Librarian, not a Chatbot or Memory Bank.
> Read [FOUNDATIONAL.md](FOUNDATIONAL.md) first—it is the Single Source of Truth (SSOT) for system purpose, `L0`–`L7` module boundaries, epistemic hierarchy, and fail-fast policy. Never duplicate its contracts into other docs.

Verify `git branch` and `git status` before editing, and check [architecture.md](docs/architecture.md) and its peer docs under `docs/` when touching an owned subsystem.

## Prime Directive (Anti-Spaghetti Law)

**A minimal line count codebase that fails fast is infinitely better than a fallback-heavy codebase that silently degrades performance to mask failures.**

- **Zero Corporate Boilerplate & Idiomatic Libraries:** Do **not** create manager/factory/helper classes, `ABC`/`Protocol` hierarchies, single-caller wrappers, compatibility shims, or speculative config knobs. Use `dspy`, `cocoindex`, and `fastmcp` native primitives idiomatically (`@coco.fn` / `.as_async`, `build_dspy_tools`, `YawErrorMiddleware`, `dspy.GEPA` native `InstructionProposalSignature`) instead of hand-rolling equivalents. Keep cohesive single-responsibility modules governed by `C901 <= 15` and the monotonic Sentrux quality ratchet (`0` cycles, `0` god files)—never code-golf to meet an arbitrary line-count cap—and use explicit absolute intra-package imports (`from yaw.<pkg>.<submod> import ...`) and cross-package imports through public `_PUBLIC_API` facades. Write flat functions, `frozen=True, slots=True` dataclasses, `stdlib`, and vectorized `NumPy`/`SciPy` kernels.
- **Truthful, Self-Describing Naming:** Name every module, class, function, and variable after what it actually is and does so its role is clear from the name alone; rename atomically whenever an implementation changes (no stale library prefixes like `Dspy*` on non-DSPy code).
- **Exact Math Over Heuristics:** Never replace specified linear algebra (`svd`, `qr`, `nnls`), exact concentration bounds, or Shannon bit costs ($\log_2 N$, $\log_2 \text{df}$) with arbitrary scalar weights or stopword lists.
- **Zero Masked Failures:** Obey [FOUNDATIONAL.md](FOUNDATIONAL.md) §5 strictly—no custom retry loops, no broad `except`, and no degraded Python fallbacks when SQLite or model endpoints fail.
- **Atomic Deletions & DRY Docs:** Delete superseded code, config keys, dead docs, and dead types in the same commit as their replacement. Keep documentation single-owner—each invariant lives in **one** file.
- **Push Back With Proof:** Surface hidden assumptions, degenerate math cases (`N < 8`, `df == 0`, graph cycles, `NaN` norms), and contradictions with evidence before coding.

## Zero-Theater Discipline

- **Real Evidence Over Lab Theater:** Unit tests verify operator and substrate invariants; usefulness, latency, or memory claims require empirical measurements on real repos, cold sessions, or scaled fixtures.
- **Zero Phantom Citations or Confabulation:** State only file paths, symbols, commands, and numbers directly observed in tool output during the current session. Never cite memory as fact.
- **Fresh-Clone & Public Hygiene:** Never commit host-specific filesystem paths, local URI schemes, vendor-specific token defaults, or binary archives (`*.pdf`). Every tracked commit must pass cleanly on a fresh git clone with no gitignored local state.

## Workflow, Host Processes & Review Discipline

- **Environment & Hygiene:** Python `>=3.12,<3.15`; run `uv sync --locked` and `uv run --locked`. Write temporary/runtime artifacts only to ignored `.yaw/`, `outputs/`, or temp dirs; never mutate corpus files without explicit intent. Log via `yaw/core/logger.py` (`FIFOLineRotatingHandler`, 500-line FIFO).
- **Live Process Truth:** Editing code on disk does **not** reload resident `yaw daemon` or `watchdog` processes. Stop stale daemons and verify fresh timestamps/rows before claiming live runtime behavior.
- **Mandatory Critic Audit:** Before committing non-trivial changes, dispatch `critic` (`Model="flash"`) with an unguided prompt naming the changed scope/spec and `git diff`—never pass leading checklists. Fix all findings before committing.

## Mandatory Quality Gates & CLI

Run plain `uv run --locked pytest` (`--testmon` enabled) during iterative development and targeted runs; run **all** gates before every commit (reserving `-o addopts=""` strictly for that final pre-commit/critic gate so SQLite/schema/config changes are never skipped), plus `sentrux gate .` locally when installed (`0` cycles, `0` god files, zero structural degradation, target `>= 7000` quality signal):

```bash
uv run --locked ty check
uv run --locked ruff check --fix
uv run --locked ruff format
uv run --locked pytest -o addopts=""  # final pre-commit/critic gate only; use plain `uv run --locked pytest` (--testmon) when iterating
git diff --check
```

- `uv run --locked yaw --version`: print installed `yaw` version.
- `uv run --locked yaw init [--corpus PATH]`: auto-detect inference / API key, create `.yaw/raw` + `.yaw/wiki`, and write `yaw.toml` atomically.
- `uv run --locked yaw doctor [--json]`: verify inference, embedding dims, SQLite WAL/FTS5, daemon readiness, and MCP `initialize`.
- `uv run --locked yaw daemon {run|start|stop|status}`: Streamable HTTP FastMCP + live CocoIndex daemon.
- `uv run --locked yaw recall "<query>" --top-k 5 [--fast] [--json]`: daemon-backed Tier-0 zero-LLM recall (`POST /_internal/recall`; fails fast with `[NOT_READY]` when daemon is stopped).
- `uv run --locked yaw qa "<question>" [--json]`: daemon-backed Tier-1 `dspy.ReAct` QA (`POST /_internal/qa`).
- `uv run --locked yaw lint [--heal [--max-cards N]] [--json]`: read-only provenance check for `wiki_root` cards (`--heal` queues bounded re-scouts via `POST /_internal/heal`).
- `uv run --locked yaw consolidate [--max-cards N] [--apply] [--json]`: inspect or queue cross-document PMI blind-spot synthesis via `POST /_internal/consolidate`.
- `uv run --locked yaw ingest <file|url>`: convert Markdown/text/HTML/PDF or URL into `.yaw/raw/<slug>.md` with SHA-256 provenance header.
- `uv run --locked yaw hooks {install|run}`: generate harness hook configs or run fail-open JSON-RPC session hook (`yaw.runtime.run_session_hook`).
- `uv run --locked yaw optimize dspy [--stage {all|scout|qa}] [--fresh]`: launch or resume 4-stage `dspy.GEPA` Scout + QA compilation.
- `uv run --locked yaw config {show|get [key]|set <key> <value>}`: inspect or update `yaw.toml` atomically.
- `uv run --locked python -m scripts.watchdog --once [--artifact-dir PATH]`: inspect optimization telemetry.
