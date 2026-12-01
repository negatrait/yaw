# Contributing to YAW

Thank you for helping improve YAW. This repository optimizes for **minimal, mathematically grounded code that fails fast** with real-substrate tests.

## Development Setup

YAW requires **Python `>=3.12,<3.15`** and [`uv`](https://docs.astral.sh/uv/):

```powershell
uv sync --locked
```

## Architectural Rules

Read [FOUNDATIONAL.md](FOUNDATIONAL.md) and [AGENTS.md](AGENTS.md) before modifying code:

- **Layer Containment (`L0`–`L7`):** All production imports under `yaw/` follow the strict monotonic DAG enforced by `tests/core/test_architecture.py` (`yaw/core/` is stdlib-only; `yaw/retrieval/` has zero LLM/HTTP/CocoIndex-flow dependencies). Keep cohesive single-responsibility modules governed by `C901 <= 15` and Sentrux (`0` cycles, `0` god files; never code-golf for arbitrary line counts), explicit absolute intra-package imports (`from yaw.<pkg>.<submod> import ...`), and public `_PUBLIC_API` cross-package facade imports.
- **Zero Corporate Boilerplate or Silent Fallbacks:** Prefer flat functions, `frozen=True, slots=True` dataclasses, idiomatic native `dspy`/`cocoindex`/`fastmcp` primitives, and vectorized NumPy/SciPy over wrapper hierarchies, custom retry loops, broad `except`, or `# noqa` / `# type: ignore` suppressions (`C901 <= 15` is enforced across `yaw/` and `scripts/`).
- **Real-Substrate Testing Only:** Tests under `tests/<domain>/` mirror production packages and exercise real SQLite (`tmp_path`), real filesystem bytes, real CocoIndex targets, and loopback HTTP servers—never mock SQLite or filesystem layers.

## Mandatory Quality Gates

Run all 5 gates locally before opening a pull request (`-o addopts=""` bypasses `--testmon` so SQLite/schema/config changes are always exercised across the full suite), plus `sentrux gate .` when `sentrux` is installed (`0` cycles, `0` god files, zero structural degradation):

```powershell
uv run --locked ty check
uv run --locked ruff check
uv run --locked ruff format --check
uv run --locked pytest -o addopts=""
git diff --check
```
