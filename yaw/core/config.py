"""Frozen YawConfig contract and field validation (stdlib-only)."""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from yaw.core.types import EMBEDDING_TASK_MODES, YawRuntimeError, is_strict_int

DEFAULT_EMBEDDING_MODEL = "embeddinggemma-2"
_INCLUDED_PATTERNS_CSV = (
    "*.md,*.mdx,*.txt,*.rst,*.adoc,*.org,*.py,*.pyi,*.rs,*.ts,*.tsx,*.js,*.jsx,*.mjs,*.cjs,*.go,*.java,*.kt,*.kts,"
    "*.c,*.h,*.cpp,*.hpp,*.cc,*.cs,*.rb,*.php,*.swift,*.scala,*.lua,*.r,*.R,*.sh,*.bash,*.zsh,*.sql,*.graphql,*.proto,"
    "*.yaml,*.yml,*.toml,*.json,*.jsonl,*.xml,*.html,*.css,*.scss,*.tex,*.bib,*.pas,*.dpr,*.f90,*.sol,*.dtd"
)
DEFAULT_INCLUDED_PATTERNS: tuple[str, ...] = tuple(_INCLUDED_PATTERNS_CSV.split(","))
_EXCLUDED_PATTERNS_CSV = (
    "**/.*,**/.*/**,**/__pycache__,**/__pycache__/**,**/build,**/build/**,**/dist,**/dist/**,"
    "**/*.egg-info,**/*.egg-info/**,**/node_modules,**/node_modules/**"
)
DEFAULT_EXCLUDED_PATTERNS: tuple[str, ...] = tuple(_EXCLUDED_PATTERNS_CSV.split(","))

_AUTO_MODES: frozenset[str] = frozenset({"light", "medium", "heavy"})
_DEFAULT_RELATIVE_PATHS: dict[str, str] = {
    "corpus_root": "corpus",
    "db_path": ".yaw/yaw.db",
    "lock_path": ".yaw/yaw.db.lock",
    "state_dir": ".yaw/coco_lmdb",
    "log_path": ".yaw/yaw.log",
    "status_path": ".yaw/status.json",
    "compiled_program_path": ".yaw/compiled_program.json",
    "compiled_scout_path": ".yaw/compiled_scout.json",
}
OPTIONAL_PATH_FIELDS: frozenset[str] = frozenset({"wiki_root", "raw_root"})
OPTIMIZATION_KEY_ALIASES: dict[str, str] = {
    "datasets": "optimize_datasets",
    "max_queries": "optimize_max_queries",
    "query_offset": "optimize_query_offset",
    "auto": "optimize_auto",
}
_SECTION_FIELDS: dict[str, tuple[str, ...]] = {
    "paths": (*_DEFAULT_RELATIVE_PATHS, "wiki_root", "raw_root"),
    "ingestion": ("included_patterns", "excluded_patterns", "chunk_size")
    + ("chunk_overlap", "min_chunk_size", "embed_batch_size"),
    "inference": ("base_url", "api_key", "provider", "embedding_model", "embedding_task_mode")
    + ("embed_max_in_flight", "qa_model", "max_output_tokens", "react_max_iters"),
    "runtime": ("queue_maxsize", "http_host", "http_port", "http_path", "auth_token", "allowed_hosts"),
    "optimization": (
        "optimize_datasets",
        "optimize_max_queries",
        "optimize_query_offset",
        "optimize_auto",
        "reflection_model",
        "reflection_base_url",
    ),
}
ALLOWED_SECTIONS: frozenset[str] = frozenset(_SECTION_FIELDS)
FIELD_TO_SECTION: dict[str, str] = {name: sec for sec, names in _SECTION_FIELDS.items() for name in names}
SEQUENCE_FIELDS: frozenset[str] = frozenset(
    {"included_patterns", "excluded_patterns", "optimize_datasets", "allowed_hosts"}
)
OPTIONAL_INT_FIELDS: frozenset[str] = frozenset({"max_output_tokens"})
INT_FIELDS: frozenset[str] = (
    OPTIONAL_INT_FIELDS
    | {"chunk_size", "chunk_overlap", "min_chunk_size", "embed_batch_size", "embed_max_in_flight"}
    | {"react_max_iters", "queue_maxsize", "http_port", "optimize_max_queries", "optimize_query_offset"}
)
STRING_PATH_FIELDS: frozenset[str] = (frozenset(FIELD_TO_SECTION) | {"workspace_root"}) - SEQUENCE_FIELDS - INT_FIELDS
_STR_FIELDS: frozenset[str] = (
    STRING_PATH_FIELDS - _DEFAULT_RELATIVE_PATHS.keys() - OPTIONAL_PATH_FIELDS - {"workspace_root"}
)


def invalid_config(message: str) -> YawRuntimeError:
    """Build an `INVALID_INPUT` configuration validation error."""
    return YawRuntimeError("INVALID_INPUT", message)


def parse_dataset_list(raw: str | Sequence[str] | None) -> list[str]:
    """Normalize a string or sequence of comma-separated dataset names."""
    if raw is None:
        return []
    items = [raw] if isinstance(raw, str) else raw
    return [s for item in items for part in str(item).split(",") if (s := part.strip())]


def resolve_coco_state_root(state_dir: Path | str) -> Path:
    """Return the persistent CocoIndex LMDB directory (<state_dir>/coco_lmdb)."""
    resolved = Path(state_dir).resolve()
    if resolved.name == "coco_lmdb":
        return resolved
    if resolved.suffix in {".db", ".sqlite", ".sqlite3"} or resolved.is_file():
        return resolved.parent / "coco_lmdb"
    return resolved / "coco_lmdb"


def resolve_path(
    base_dir: Path, raw: object, default_rel: str, *, field_name: str = "path", parents: tuple[str, ...] | None = None
) -> Path:
    """Resolve a relative or absolute config path without creating directories or symlinks."""
    if raw is None or (isinstance(raw, str) and not (raw := raw.strip())):
        val = Path(default_rel)
    elif isinstance(raw, Path):
        if raw == base_dir:
            return base_dir
        val = raw
    elif isinstance(raw, str):
        val = Path(raw)
    else:
        raise invalid_config(f"Configuration field {field_name!r} must be a path string or Path, got {raw!r}")
    cand = val if val.is_absolute() else (base_dir / val)
    ok_parents = parents or (str(base_dir),)
    if not os.path.lexists(cand) and ".." not in cand.parts and str(cand.parent) in ok_parents:
        return cand
    return cand.resolve()


def _normalize_str_tuple(raw: object, default: tuple[str, ...], *, field_name: str) -> tuple[str, ...]:
    if raw is None:
        return default
    if isinstance(raw, str):
        return tuple([s for p in raw.split(",") if (s := p.strip())])
    if isinstance(raw, (list, tuple)):
        cleaned: list[str] = []
        for p in raw:
            if not isinstance(p, str):
                raise invalid_config(f"Configuration field {field_name!r} elements must be strings, got {p!r}")
            if s := p.strip():
                cleaned.append(s)
        return tuple(cleaned)
    raise invalid_config(
        f"Configuration field {field_name!r} must be a list of strings or comma-separated string, got {raw!r}"
    )


def _require_path_arg(raw: Any, name: str) -> Path:
    if isinstance(raw, bool) or not isinstance(raw, (str, Path)) or (isinstance(raw, str) and not raw.strip()):
        raise invalid_config(f"Configuration field {name!r} must be a non-empty path string or Path, got {raw!r}")
    return raw if isinstance(raw, Path) else Path(raw)


def _resolve_optional_root(
    ws: Path,
    raw_val: Any,
    field_name: str,
    *,
    disjoint_from: Sequence[tuple[str, Path | None]],
    dot_dirs_excluded: bool = False,
) -> Path | None:
    if raw_val is None:
        return None
    val = _require_path_arg(raw_val, field_name)
    resolved = val.resolve() if val.is_absolute() else (ws / val).resolve()
    for other_name, other_path in disjoint_from:
        if other_path is None:
            continue
        if resolved == other_path or other_path.is_relative_to(resolved):
            raise invalid_config(
                f"Configuration field {field_name!r} ({resolved}) must be disjoint from {other_name!r} ({other_path})"
            )
        if resolved.is_relative_to(other_path):
            rel_parts = resolved.relative_to(other_path).parts
            if other_name == "corpus_root" and dot_dirs_excluded and rel_parts and rel_parts[0].startswith("."):
                continue
            raise invalid_config(
                f"Configuration field {field_name!r} ({resolved}) must be disjoint from {other_name!r} ({other_path})"
            )
    return resolved


def _normalize_corpus_subpaths(base: Path, raw_entries: object) -> tuple[str, ...]:
    if not isinstance(raw_entries, (list, tuple)) or not raw_entries:
        raise invalid_config("Configuration field 'corpus_root' array must contain at least one path entry.")
    resolved_paths: list[Path] = []
    rels: list[str] = []
    for item in raw_entries:
        rel_arg = _require_path_arg(item, "corpus_root")
        cand = rel_arg.resolve() if rel_arg.is_absolute() else (base / rel_arg).resolve()
        if not cand.is_relative_to(base):
            raise invalid_config(f"Configuration field 'corpus_root' entry escapes workspace_root: {item!r}")
        for prev in resolved_paths:
            if cand.is_relative_to(prev) or prev.is_relative_to(cand):
                raise invalid_config(
                    f"Configuration field 'corpus_root' entries must not overlap or duplicate: {item!r} ({cand})"
                )
        resolved_paths.append(cand)
        rels.append(cand.relative_to(base).as_posix())
    return tuple(rels)


def _resolve_corpus_root_and_subpaths(
    ws: Path,
    raw_root: object,
    raw_subpaths: object,
    *,
    parents: tuple[str, ...],
) -> tuple[Path, tuple[str, ...]]:
    if isinstance(raw_root, (list, tuple)):
        if raw_subpaths:
            raise invalid_config("Configuration field 'corpus_root' array conflicts with explicit 'corpus_subpaths'.")
        rels = _normalize_corpus_subpaths(ws, raw_root)
        return (ws, ()) if rels == (".",) else (ws, rels)
    base = resolve_path(ws, raw_root, "corpus", field_name="corpus_root", parents=parents)
    if not raw_subpaths:
        return base, ()
    rels = _normalize_corpus_subpaths(base, raw_subpaths)
    return (base, ()) if rels == (".",) else (base, rels)


def _validate_int_fields(cfg: YawConfig) -> None:
    for int_field in INT_FIELDS:
        raw_int = getattr(cfg, int_field)
        if raw_int is None:
            if int_field not in OPTIONAL_INT_FIELDS:
                raise invalid_config(f"Configuration field {int_field!r} requires an integer, got None")
            continue
        if not is_strict_int(raw_int):
            raise invalid_config(f"Configuration field {int_field!r} requires an integer, got {raw_int!r}")
        min_v = 0 if int_field in ("chunk_overlap", "optimize_query_offset") else 1
        if raw_int < min_v:
            raise invalid_config(f"YawConfig(): {int_field} must be >= {min_v}")


def _validate_str_and_bounds(cfg: YawConfig) -> None:
    for str_field in _STR_FIELDS:
        if not isinstance(raw_str := getattr(cfg, str_field), str):
            raise invalid_config(f"Configuration field {str_field!r} must be a string, got {raw_str!r}")
    if cfg.chunk_overlap >= cfg.chunk_size:
        raise invalid_config("YawConfig(): chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size")
    if not (1 <= cfg.http_port <= 65535):
        raise invalid_config(f"YawConfig(): http_port must be in 1..65535, got {cfg.http_port!r}")
    if not cfg.http_path.startswith("/"):
        raise invalid_config(f"YawConfig(): http_path must start with '/', got {cfg.http_path!r}")
    if cfg.optimize_auto not in _AUTO_MODES:
        raise invalid_config(f"YawConfig(): Unsupported optimize_auto: {cfg.optimize_auto!r}")
    if cfg.embedding_task_mode not in EMBEDDING_TASK_MODES:
        raise invalid_config(f"YawConfig(): Unsupported embedding_task_mode: {cfg.embedding_task_mode!r}")


def _env_http_port() -> int | None:
    raw = os.environ.get("YAW_HTTP_PORT", "").strip()
    if not raw:
        return None
    if not re.fullmatch(r"-?\d+", raw) or not (1 <= (port := int(raw)) <= 65535):
        raise invalid_config(f"YAW_HTTP_PORT must be an integer in 1..65535, got {raw!r}")
    return port


def _env_allowed_hosts() -> tuple[str, ...] | None:
    raw = os.environ.get("YAW_ALLOWED_HOSTS", "").strip()
    if not raw:
        return None
    return _normalize_str_tuple(raw, (), field_name="allowed_hosts") or None


def apply_runtime_env_overrides(cfg: YawConfig) -> YawConfig:
    """Overlay non-empty `YAW_*` / `OPENAI_API_KEY` environment overrides onto `cfg`."""
    updates: dict[str, Any] = {}
    if host := os.environ.get("YAW_HTTP_HOST", "").strip():
        updates["http_host"] = host
    if (port := _env_http_port()) is not None:
        updates["http_port"] = port
    if (hosts := _env_allowed_hosts()) is not None:
        updates["allowed_hosts"] = hosts
    if auth_token := os.environ.get("YAW_AUTH_TOKEN", "").strip():
        updates["auth_token"] = auth_token
    if base_url := os.environ.get("YAW_BASE_URL", "").strip():
        updates["base_url"] = base_url
    if api_key := (os.environ.get("YAW_API_KEY", "").strip() or os.environ.get("OPENAI_API_KEY", "").strip()):
        updates["api_key"] = api_key
    if embedding_model := os.environ.get("YAW_EMBEDDING_MODEL", "").strip():
        updates["embedding_model"] = embedding_model
    if "YAW_QA_MODEL" in os.environ:
        updates["qa_model"] = os.environ["YAW_QA_MODEL"].strip()
    return replace(cfg, **updates) if updates else cfg


@dataclass(slots=True, frozen=True)
class YawConfig:
    """Immutable daemon, ingestion, inference, runtime, and optimization configuration."""

    workspace_root: Path = field(default_factory=Path.cwd)
    corpus_root: Path | None = None
    corpus_subpaths: tuple[str, ...] = ()
    wiki_root: Path | None = None
    raw_root: Path | None = None
    db_path: Path | None = None
    lock_path: Path | None = None
    state_dir: Path | None = None
    log_path: Path | None = None
    status_path: Path | None = None
    compiled_program_path: Path | None = None
    compiled_scout_path: Path | None = None

    # Ingestion settings ([ingestion])
    included_patterns: tuple[str, ...] = DEFAULT_INCLUDED_PATTERNS
    excluded_patterns: tuple[str, ...] = DEFAULT_EXCLUDED_PATTERNS
    chunk_size: int = 1000
    chunk_overlap: int = 150
    min_chunk_size: int = 100
    embed_batch_size: int = 16

    # Inference settings ([inference])
    base_url: str = field(
        default_factory=lambda: os.environ.get("YAW_BASE_URL", "").strip() or "http://127.0.0.1:8888/v1"
    )
    api_key: str = field(
        default_factory=lambda: (
            (os.environ.get("YAW_API_KEY") or "").strip() or (os.environ.get("OPENAI_API_KEY") or "").strip()
        )
    )
    provider: str = "openai"
    embedding_model: str = field(
        default_factory=lambda: os.environ.get("YAW_EMBEDDING_MODEL", "").strip() or DEFAULT_EMBEDDING_MODEL
    )
    embedding_task_mode: str = "distinct-titled"
    embed_max_in_flight: int = 4
    qa_model: str = field(
        default_factory=lambda: os.environ["YAW_QA_MODEL"].strip() if "YAW_QA_MODEL" in os.environ else "gemma-4-e4b"
    )
    max_output_tokens: int | None = None
    react_max_iters: int = 6

    # Runtime & HTTP transport settings ([runtime])
    queue_maxsize: int = 32
    http_host: str = field(default_factory=lambda: os.environ.get("YAW_HTTP_HOST", "").strip() or "127.0.0.1")
    http_port: int = field(default_factory=lambda: _env_http_port() or 13306)
    http_path: str = "/mcp"
    auth_token: str = field(default_factory=lambda: os.environ.get("YAW_AUTH_TOKEN", "").strip())
    allowed_hosts: tuple[str, ...] = field(default_factory=lambda: _env_allowed_hosts() or ())

    # Prompt optimization settings ([optimization])
    optimize_datasets: tuple[str, ...] = ("enterprise_rag_bench_dev",)
    optimize_max_queries: int = 162
    optimize_query_offset: int = 0
    optimize_auto: Literal["light", "medium", "heavy"] = "light"
    reflection_model: str = ""
    reflection_base_url: str = ""

    def __post_init__(self) -> None:
        ws = _require_path_arg(self.workspace_root, "workspace_root").resolve()
        object.__setattr__(self, "workspace_root", ws)
        yaw_dir = ws / ".yaw"
        yaw_exists = os.path.lexists(yaw_dir)
        resolved_yaw_dir = yaw_dir.resolve() if yaw_exists else yaw_dir
        parent_strs = (str(ws), str(resolved_yaw_dir))
        corpus_base, corpus_subpaths = _resolve_corpus_root_and_subpaths(
            ws, self.corpus_root, self.corpus_subpaths, parents=parent_strs
        )
        object.__setattr__(self, "corpus_root", corpus_base)
        object.__setattr__(self, "corpus_subpaths", corpus_subpaths)
        for attr, default_rel in _DEFAULT_RELATIVE_PATHS.items():
            if attr == "corpus_root":
                continue
            raw = getattr(self, attr)
            if raw is None:
                p = resolved_yaw_dir / default_rel[5:]
                resolved_p = p.resolve() if (yaw_exists and os.path.lexists(p)) else p
            else:
                resolved_p = resolve_path(ws, raw, default_rel, field_name=attr, parents=parent_strs)
            object.__setattr__(self, attr, resolved_p)
        _validate_int_fields(self)
        _validate_str_and_bounds(self)

        for attr, default in (
            ("optimize_datasets", ("enterprise_rag_bench_dev",)),
            ("included_patterns", DEFAULT_INCLUDED_PATTERNS),
            ("excluded_patterns", DEFAULT_EXCLUDED_PATTERNS),
            ("allowed_hosts", ()),
        ):
            val = getattr(self, attr)
            if val is not default:
                object.__setattr__(self, attr, _normalize_str_tuple(val, default, field_name=attr))
        if not self.optimize_datasets:
            raise invalid_config("YawConfig(): optimize_datasets must not be empty")

        assert self.corpus_root is not None
        if self.corpus_subpaths:
            corpus_disjoint: tuple[tuple[str, Path | None], ...] = tuple(
                ("corpus_root", (self.corpus_root / sub).resolve()) for sub in self.corpus_subpaths
            )
            dot_dirs_excluded = False
        else:
            corpus_disjoint = (("corpus_root", self.corpus_root),)
            dot_dirs_excluded = "**/.*" in self.excluded_patterns and "**/.*/**" in self.excluded_patterns
        wiki_resolved = _resolve_optional_root(
            ws,
            self.wiki_root,
            "wiki_root",
            disjoint_from=corpus_disjoint,
            dot_dirs_excluded=dot_dirs_excluded,
        )
        raw_resolved = _resolve_optional_root(
            ws,
            self.raw_root,
            "raw_root",
            disjoint_from=(*corpus_disjoint, ("wiki_root", wiki_resolved)),
            dot_dirs_excluded=dot_dirs_excluded,
        )
        object.__setattr__(self, "wiki_root", wiki_resolved)
        object.__setattr__(self, "raw_root", raw_resolved)

    @property
    def optimization_status_path(self) -> Path:
        """Return the default optimization status JSON path next to db_path without syscalls."""
        return (Path(self.db_path) if self.db_path else Path(".yaw/yaw.db")).parent / "dspy_status.json"

    def for_optimization(
        self,
        db_override: Path | str | None = None,
        *,
        wiki_root: Path | str | None = None,
        raw_root: Path | str | None = None,
    ) -> YawConfig:
        """Derive an isolated configuration for DSPy prompt optimization."""
        base_dir = (Path(self.db_path) if self.db_path else Path(".yaw/yaw.db")).parent
        if db_override is None:
            opt_db = base_dir / "optimize_yaw.db"
            tag = ""
            status_name, prog_name, scout_name = "dspy_status.json", "optimize_program.json", "optimize_scout.json"
        else:
            if not (raw_path := str(db_override).strip()):
                raise invalid_config("for_optimization(): Optimization database path cannot be empty.")
            opt_db = resolve_path(self.workspace_root, raw_path, raw_path, field_name="db_override")
            base_dir = opt_db.parent
            suffix = opt_db.stem.removeprefix("optimize_yaw").removeprefix("yaw_optimize").lstrip("_")
            tag = f"_{suffix}" if suffix else ""
            status_name = f"optimize_status{tag}.json" if suffix else "dspy_status.json"
            prog_name, scout_name = f"optimize_program{tag}.json", f"optimize_scout{tag}.json"
        state_sub = f"optimize_coco{tag}"
        opt_excluded = self.excluded_patterns
        missing_dot = tuple(p for p in ("**/.*", "**/.*/**") if p not in opt_excluded)
        if missing_dot:
            opt_excluded = (*opt_excluded, *missing_dot)
        return replace(
            self,
            corpus_root=self.workspace_root,
            corpus_subpaths=(),
            wiki_root=wiki_root,
            raw_root=raw_root,
            excluded_patterns=opt_excluded,
            db_path=opt_db,
            lock_path=Path(f"{opt_db}.lock"),
            status_path=base_dir / status_name,
            state_dir=base_dir / state_sub / "coco_lmdb",
            compiled_program_path=base_dir / prog_name,
            compiled_scout_path=base_dir / scout_name,
        )


__all__ = [
    "DEFAULT_EXCLUDED_PATTERNS",
    "DEFAULT_INCLUDED_PATTERNS",
    "YawConfig",
    "parse_dataset_list",
    "resolve_coco_state_root",
]
