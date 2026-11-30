"""Frozen TOML configuration contract and loader for YAW (stdlib-only)."""

from __future__ import annotations

import contextlib
import json
import os
import re
import time
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Literal

from .types import EMBEDDING_TASK_MODES, YawRuntimeError, is_strict_int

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
_OPTIONAL_PATH_FIELDS: frozenset[str] = frozenset({"wiki_root", "raw_root"})
_OPTIMIZATION_KEY_ALIASES: dict[str, str] = {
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
_ALLOWED_SECTIONS: frozenset[str] = frozenset(_SECTION_FIELDS)
_FIELD_TO_SECTION: dict[str, str] = {name: sec for sec, names in _SECTION_FIELDS.items() for name in names}


def _invalid(message: str) -> YawRuntimeError:
    return YawRuntimeError("INVALID_INPUT", message)


def write_via_temp_atomic(path: Path | str, write_fn: Callable[[Path], Any], *, retries: int = 6) -> None:
    """Write via a sibling temporary file and atomically replace target."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    suffix = target.suffix or ".tmp"
    tmp = target.with_name(f".{target.stem}.{os.getpid()}.{time.time_ns()}{suffix}")
    max_attempts = max(1, int(retries))
    try:
        write_fn(tmp)
        for attempt in range(max_attempts):
            try:
                tmp.replace(target)
                return
            except PermissionError:
                if attempt == max_attempts - 1:
                    raise
                time.sleep(0.01 * (2**attempt))
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)


def write_text_atomic(
    path: Path | str, content: str, *, encoding: str = "utf-8", retries: int = 6, newline: str | None = None
) -> None:
    """Atomically write UTF-8 text via a sibling temporary file with Windows PermissionError backoff."""
    write_via_temp_atomic(path, lambda t: t.write_text(content, encoding=encoding, newline=newline), retries=retries)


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


def _resolve_path(
    base_dir: Path, raw: object, default_rel: str, *, field_name: str = "path", parents: tuple[str, ...] | None = None
) -> Path:
    if raw is None or (isinstance(raw, str) and not (raw := raw.strip())):
        val = Path(default_rel)
    elif isinstance(raw, Path):
        if raw == base_dir:
            return base_dir
        val = raw
    elif isinstance(raw, str):
        val = Path(raw)
    else:
        raise _invalid(f"Configuration field {field_name!r} must be a path string or Path, got {raw!r}")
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
                raise _invalid(f"Configuration field {field_name!r} elements must be strings, got {p!r}")
            if s := p.strip():
                cleaned.append(s)
        return tuple(cleaned)
    raise _invalid(
        f"Configuration field {field_name!r} must be a list of strings or comma-separated string, got {raw!r}"
    )


def _require_path_arg(raw: Any, name: str) -> Path:
    if isinstance(raw, bool) or not isinstance(raw, (str, Path)) or (isinstance(raw, str) and not raw.strip()):
        raise _invalid(f"Configuration field {name!r} must be a non-empty path string or Path, got {raw!r}")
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
            raise _invalid(
                f"Configuration field {field_name!r} ({resolved}) must be disjoint from {other_name!r} ({other_path})"
            )
        if resolved.is_relative_to(other_path):
            rel_parts = resolved.relative_to(other_path).parts
            if other_name == "corpus_root" and dot_dirs_excluded and rel_parts and rel_parts[0].startswith("."):
                continue
            raise _invalid(
                f"Configuration field {field_name!r} ({resolved}) must be disjoint from {other_name!r} ({other_path})"
            )
    return resolved


def _validate_int_fields(cfg: YawConfig) -> None:
    for int_field in _INT_FIELDS:
        raw_int = getattr(cfg, int_field)
        if raw_int is None:
            if int_field not in _OPTIONAL_INT_FIELDS:
                raise _invalid(f"Configuration field {int_field!r} requires an integer, got None")
            continue
        if not is_strict_int(raw_int):
            raise _invalid(f"Configuration field {int_field!r} requires an integer, got {raw_int!r}")
        min_v = 0 if int_field in ("chunk_overlap", "optimize_query_offset") else 1
        if raw_int < min_v:
            raise _invalid(f"YawConfig(): {int_field} must be >= {min_v}")


def _validate_str_and_bounds(cfg: YawConfig) -> None:
    for str_field in _STR_FIELDS:
        if not isinstance(raw_str := getattr(cfg, str_field), str):
            raise _invalid(f"Configuration field {str_field!r} must be a string, got {raw_str!r}")
    if cfg.chunk_overlap >= cfg.chunk_size:
        raise _invalid("YawConfig(): chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size")
    if not (1 <= cfg.http_port <= 65535):
        raise _invalid(f"YawConfig(): http_port must be in 1..65535, got {cfg.http_port!r}")
    if not cfg.http_path.startswith("/"):
        raise _invalid(f"YawConfig(): http_path must start with '/', got {cfg.http_path!r}")
    if cfg.optimize_auto not in _AUTO_MODES:
        raise _invalid(f"YawConfig(): Unsupported optimize_auto: {cfg.optimize_auto!r}")
    if cfg.embedding_task_mode not in EMBEDDING_TASK_MODES:
        raise _invalid(f"YawConfig(): Unsupported embedding_task_mode: {cfg.embedding_task_mode!r}")


def _env_http_port() -> int | None:
    raw = os.environ.get("YAW_HTTP_PORT", "").strip()
    if not raw:
        return None
    if not re.fullmatch(r"-?\d+", raw) or not (1 <= (port := int(raw)) <= 65535):
        raise _invalid(f"YAW_HTTP_PORT must be an integer in 1..65535, got {raw!r}")
    return port


def _env_allowed_hosts() -> tuple[str, ...] | None:
    raw = os.environ.get("YAW_ALLOWED_HOSTS", "").strip()
    if not raw:
        return None
    return _normalize_str_tuple(raw, (), field_name="allowed_hosts") or None


def _apply_runtime_env_overrides(cfg: YawConfig) -> YawConfig:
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
        default_factory=lambda: os.environ.get("YAW_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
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
        for attr, default_rel in _DEFAULT_RELATIVE_PATHS.items():
            raw = getattr(self, attr)
            if raw is None and attr != "corpus_root":
                p = resolved_yaw_dir / default_rel[5:]
                resolved_p = p.resolve() if (yaw_exists and os.path.lexists(p)) else p
            else:
                resolved_p = _resolve_path(ws, raw, default_rel, field_name=attr, parents=parent_strs)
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
            raise _invalid("YawConfig(): optimize_datasets must not be empty")

        assert self.corpus_root is not None
        dot_dirs_excluded = "**/.*" in self.excluded_patterns and "**/.*/**" in self.excluded_patterns
        wiki_resolved = _resolve_optional_root(
            ws,
            self.wiki_root,
            "wiki_root",
            disjoint_from=(("corpus_root", self.corpus_root),),
            dot_dirs_excluded=dot_dirs_excluded,
        )
        raw_resolved = _resolve_optional_root(
            ws,
            self.raw_root,
            "raw_root",
            disjoint_from=(("corpus_root", self.corpus_root), ("wiki_root", wiki_resolved)),
            dot_dirs_excluded=dot_dirs_excluded,
        )
        object.__setattr__(self, "wiki_root", wiki_resolved)
        object.__setattr__(self, "raw_root", raw_resolved)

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
                raise _invalid("for_optimization(): Optimization database path cannot be empty.")
            opt_db = _resolve_path(self.workspace_root, raw_path, raw_path, field_name="db_override")
            base_dir = opt_db.parent
            suffix = opt_db.stem.removeprefix("optimize_yaw").removeprefix("yaw_optimize").lstrip("_")
            tag = f"_{suffix}" if suffix else ""
            status_name = f"optimize_status{tag}.json" if suffix else "dspy_status.json"
            prog_name, scout_name = f"optimize_program{tag}.json", f"optimize_scout{tag}.json"
        state_sub = f"optimize_coco{tag}"
        return replace(
            self,
            corpus_root=self.workspace_root,
            wiki_root=wiki_root,
            raw_root=raw_root,
            db_path=opt_db,
            lock_path=Path(f"{opt_db}.lock"),
            status_path=base_dir / status_name,
            state_dir=base_dir / state_sub / "coco_lmdb",
            compiled_program_path=base_dir / prog_name,
            compiled_scout_path=base_dir / scout_name,
        )


_SEQUENCE_FIELDS: frozenset[str] = frozenset(
    {"included_patterns", "excluded_patterns", "optimize_datasets", "allowed_hosts"}
)
_OPTIONAL_INT_FIELDS: frozenset[str] = frozenset({"max_output_tokens"})
_INT_FIELDS: frozenset[str] = (
    _OPTIONAL_INT_FIELDS
    | {"chunk_size", "chunk_overlap", "min_chunk_size", "embed_batch_size", "embed_max_in_flight"}
    | {"react_max_iters", "queue_maxsize", "http_port", "optimize_max_queries", "optimize_query_offset"}
)
_STRING_PATH_FIELDS: frozenset[str] = (
    (frozenset(_FIELD_TO_SECTION) | {"workspace_root"}) - _SEQUENCE_FIELDS - _INT_FIELDS
)
_STR_FIELDS: frozenset[str] = (
    _STRING_PATH_FIELDS - _DEFAULT_RELATIVE_PATHS.keys() - _OPTIONAL_PATH_FIELDS - {"workspace_root"}
)


def _strict_toml_value(val_str: str, cleaned: str) -> Any:
    try:
        parsed = tomllib.loads(f"v = {cleaned}")
    except tomllib.TOMLDecodeError as exc:
        raise _invalid(f"_strict_toml_value(): Invalid TOML scalar value: {val_str!r}") from exc
    if len(parsed) != 1:
        raise _invalid(f"_strict_toml_value(): Invalid TOML scalar value: {val_str!r}")
    return parsed["v"]


def _parse_config_scalar(val_str: str, field_name: str) -> Any:
    cleaned = val_str.strip()
    if field_name in _SEQUENCE_FIELDS:
        if not cleaned or cleaned[0] not in ("[", '"', "'"):
            return cleaned
        val = _strict_toml_value(val_str, cleaned)
        if not isinstance(val, str) and not (isinstance(val, list) and all(isinstance(x, str) for x in val)):
            raise _invalid(f"_parse_config_scalar(): {field_name!r} requires a string or list of strings, got {val!r}")
        return val
    if field_name in _STRING_PATH_FIELDS:
        if field_name in _OPTIONAL_PATH_FIELDS and cleaned.lower() in ("none", "null"):
            return None
        if len(cleaned) >= 2 and (cleaned[0] == cleaned[-1] and cleaned[0] in ('"', "'")):
            return _strict_toml_value(val_str, cleaned)
        return cleaned
    if field_name in _INT_FIELDS:
        if field_name in _OPTIONAL_INT_FIELDS and cleaned.lower() in ("none", "null"):
            return None
        val = _strict_toml_value(val_str, cleaned)
        if not is_strict_int(val):
            raise _invalid(f"_parse_config_scalar(): {field_name!r} requires an integer, got {val!r}")
        return val
    raise _invalid(f"_parse_config_scalar(): Unsupported scalar field: {field_name!r}")


def _format_toml_scalar(val: Any) -> str:
    if isinstance(val, str):
        return json.dumps(val)
    if is_strict_int(val):
        return str(val)
    if isinstance(val, (list, tuple)):
        return f"[{', '.join([_format_toml_scalar(x) for x in val])}]"
    raise _invalid(f"_format_toml_scalar(): Unsupported TOML scalar type {type(val).__name__}: {val!r}")


def _extract_toml_section_name(line: str) -> str | None:
    stripped = line.strip()
    if not stripped.startswith("[") or stripped.startswith("[[") or (close_idx := stripped.find("]")) == -1:
        return None
    trailing = stripped[close_idx + 1 :].strip()
    return stripped[1:close_idx].strip() or None if (not trailing or trailing.startswith("#")) else None


_TOML_SCAN_RE = re.compile(r'"(?:\\.|[^"\\])*"|\'[^\']*\'|#.*$|(\[)|(\])')


def _toml_bracket_delta(line: str) -> int:
    return sum([1 if m.group(1) else -1 for m in _TOML_SCAN_RE.finditer(line) if m.group(1) or m.group(2)])


def _resolve_toml_target(
    path: Path | str | None, workspace_override: Path | str | None, *, require_exists: bool, caller: str
) -> tuple[Path, Path | None]:
    toml_file: Path | None = None
    if path is not None:
        toml_file = (path if isinstance(path, Path) else Path(path)).resolve()
        if not toml_file.exists():
            raise _invalid(f"{caller}(): Configuration file not found: {toml_file}")
        if workspace_override is None:
            return toml_file.parent, toml_file
    base_dir = (
        Path(workspace_override) if (workspace_override is not None and bool(workspace_override)) else Path.cwd()
    ).resolve()
    if toml_file is not None:
        return base_dir, toml_file
    candidate = base_dir / "yaw.toml"
    if candidate.exists():
        return base_dir, candidate
    if require_exists:
        raise _invalid(f"{caller}(): Configuration file not found: {candidate}")
    return base_dir, None


def _parse_toml_config(raw_text: str, source_label: Path | None, base_dir: Path, has_ws_override: bool) -> YawConfig:
    try:
        data = tomllib.loads(raw_text)
    except tomllib.TOMLDecodeError as exc:
        raise _invalid(f"load_config(): Invalid TOML in {source_label}: {exc}") from exc

    kwargs: dict[str, Any] = {}
    for sec_name, section in data.items():
        if not isinstance(section, dict):
            raise _invalid(
                f"load_config(): [{sec_name}] in {source_label} must be a table, got {type(section).__name__}"
            )
        if "embed_batch_chars" in section:
            raise _invalid("load_config(): embed_batch_chars is retired; use embed_batch_size and embed_max_in_flight")
        if sec_name not in _ALLOWED_SECTIONS:
            for k in section:
                if k in _FIELD_TO_SECTION:
                    raise _invalid(f"load_config(): {k} belongs in [{_FIELD_TO_SECTION[k]}], not [{sec_name}]")
            raise _invalid(f"load_config(): Unknown or retired section: [{sec_name}]")

        for k, v in section.items():
            mapped_k = _OPTIMIZATION_KEY_ALIASES.get(k, k) if sec_name == "optimization" else k
            expected_sec = "paths" if mapped_k == "workspace_root" else _FIELD_TO_SECTION.get(mapped_k)
            if expected_sec is None:
                if k in _OPTIMIZATION_KEY_ALIASES:
                    raise _invalid(f"load_config(): {k} belongs in [optimization], not [{sec_name}]")
                raise _invalid(f"load_config(): Unknown or retired key: {sec_name}.{k}")
            if sec_name != expected_sec:
                raise _invalid(f"load_config(): {k} belongs in [{expected_sec}], not [{sec_name}]")
            if mapped_k == "optimize_datasets":
                if isinstance(v, str) or (isinstance(v, list) and all(isinstance(item, str) for item in v)):
                    kwargs[mapped_k] = tuple(parse_dataset_list(v))
                else:
                    raise _invalid(f"load_config(): 'optimize_datasets' must be a string or list of strings, got {v!r}")
            else:
                kwargs[mapped_k] = tuple(v) if isinstance(v, list) else v

    ws_raw = kwargs.pop("workspace_root", None)
    use_ws_raw = ws_raw is not None and not has_ws_override
    kwargs["workspace_root"] = (
        _resolve_path(base_dir, ws_raw, ".", field_name="workspace_root") if use_ws_raw else base_dir
    )
    return YawConfig(**kwargs)


def load_config(path: Path | str | None = None, *, workspace_override: Path | str | None = None) -> YawConfig:
    """Load and validate a YawConfig from a TOML file (defaults to ./yaw.toml if present)."""
    base_dir, toml_file = _resolve_toml_target(path, workspace_override, require_exists=False, caller="load_config")
    if toml_file is None:
        return YawConfig(workspace_root=base_dir)
    cfg = _parse_toml_config(toml_file.read_text(encoding="utf-8"), toml_file, base_dir, bool(workspace_override))
    return _apply_runtime_env_overrides(cfg)


def _serialize_config_value(val: Any) -> Any:
    if isinstance(val, Path):
        return str(val)
    if isinstance(val, tuple):
        return list(val)
    return val


def _resolve_config_key(key: str, *, caller: str, allow_workspace_root: bool) -> tuple[str, str, str]:
    cleaned = key.strip()
    sec_part: str | None = None
    prop_name = cleaned
    if "." in cleaned:
        s_raw, p_raw = cleaned.split(".", 1)
        sec_part, prop_name = s_raw.strip(), p_raw.strip()
        if sec_part not in _ALLOWED_SECTIONS:
            raise _invalid(f"{caller}(): Unknown section: [{sec_part}]")
    field_name = (
        _OPTIMIZATION_KEY_ALIASES.get(prop_name, prop_name) if sec_part in (None, "optimization") else prop_name
    )
    resolved_sec = (
        "paths" if (allow_workspace_root and field_name == "workspace_root") else _FIELD_TO_SECTION.get(field_name)
    )
    if resolved_sec is None:
        raise _invalid(f"{caller}(): Unknown configuration key: {key!r}")
    if sec_part is not None and sec_part != resolved_sec:
        raise _invalid(f"{caller}(): {prop_name} belongs in [{resolved_sec}], not [{sec_part}]")
    return resolved_sec, prop_name, field_name


def get_config_value(
    path: Path | str | None = None, key: str | None = None, *, workspace_override: Path | str | None = None
) -> Any:
    """Read a specific key or all configuration values from yaw.toml with resolved YawConfig defaults."""
    cfg = load_config(path, workspace_override=workspace_override)
    if key is None:
        return {f.name: _serialize_config_value(getattr(cfg, f.name)) for f in fields(cfg)}
    _, _, field_name = _resolve_config_key(key, caller="get_config_value", allow_workspace_root=True)
    return _serialize_config_value(getattr(cfg, field_name))


def set_config_value(
    key: str, raw_value: str, path: Path | str | None = None, *, workspace_override: Path | str | None = None
) -> tuple[str, Any]:
    """Safely update a configuration key in yaw.toml, verifying validity before atomic commit."""
    base_dir, toml_path = _resolve_toml_target(path, workspace_override, require_exists=True, caller="set_config_value")
    assert toml_path is not None

    resolved_section, prop_name, field_name = _resolve_config_key(
        key, caller="set_config_value", allow_workspace_root=False
    )
    parsed_val = _parse_config_scalar(raw_value, field_name)
    target_prop = prop_name.removeprefix("optimize_") if prop_name.startswith("optimize_") else prop_name
    formatted_val = None if parsed_val is None else _format_toml_scalar(parsed_val)

    new_lines: list[str] = []
    current_sec: str | None = None
    key_written = False
    skip_depth = 0
    for line in toml_path.read_text(encoding="utf-8").splitlines():
        if skip_depth > 0:
            skip_depth = max(0, skip_depth + _toml_bracket_delta(line))
            continue
        if (sec_hdr := _extract_toml_section_name(line)) is not None:
            if formatted_val is not None and current_sec == resolved_section and not key_written:
                new_lines.append(f"{target_prop} = {formatted_val}")
                key_written = True
            current_sec = sec_hdr
            new_lines.append(line)
            continue
        if current_sec == resolved_section:
            parts = line.strip().split("=", 1)
            if len(parts) == 2 and parts[0].strip() in (target_prop, prop_name):
                skip_depth = max(0, _toml_bracket_delta(parts[1]))
                if formatted_val is not None:
                    new_lines.append(f"{target_prop} = {formatted_val}")
                    key_written = True
                continue
        new_lines.append(line)

    if formatted_val is not None and not key_written:
        if current_sec != resolved_section:
            new_lines.append(f"\n[{resolved_section}]")
        new_lines.append(f"{target_prop} = {formatted_val}")

    updated_text = "\n".join(new_lines) + "\n"
    _parse_toml_config(updated_text, toml_path, base_dir, bool(workspace_override))
    write_text_atomic(toml_path, updated_text, newline="\n")
    return f"{resolved_section}.{target_prop}", parsed_val


__all__ = [
    "DEFAULT_EXCLUDED_PATTERNS",
    "DEFAULT_INCLUDED_PATTERNS",
    "YawConfig",
    "get_config_value",
    "load_config",
    "parse_dataset_list",
    "resolve_coco_state_root",
    "set_config_value",
    "write_text_atomic",
    "write_via_temp_atomic",
]
