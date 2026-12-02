"""Atomic temporary file writes and TOML configuration reader/updater (stdlib-only)."""

from __future__ import annotations

import contextlib
import json
import os
import re
import time
import tomllib
from collections.abc import Callable
from dataclasses import fields
from pathlib import Path
from typing import Any

from yaw.core.config import (
    ALLOWED_SECTIONS,
    FIELD_TO_SECTION,
    INT_FIELDS,
    OPTIMIZATION_KEY_ALIASES,
    OPTIONAL_INT_FIELDS,
    OPTIONAL_PATH_FIELDS,
    SEQUENCE_FIELDS,
    STRING_PATH_FIELDS,
    YawConfig,
    apply_runtime_env_overrides,
    invalid_config,
    parse_dataset_list,
    resolve_path,
)
from yaw.core.types import is_strict_int

_TOML_SCAN_RE = re.compile(r'"(?:\\.|[^"\\])*"|\'[^\']*\'|#.*$|(\[)|(\])')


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


def _strict_toml_value(val_str: str, cleaned: str) -> Any:
    try:
        parsed = tomllib.loads(f"v = {cleaned}")
    except tomllib.TOMLDecodeError as exc:
        raise invalid_config(f"_strict_toml_value(): Invalid TOML scalar value: {val_str!r}") from exc
    if len(parsed) != 1:
        raise invalid_config(f"_strict_toml_value(): Invalid TOML scalar value: {val_str!r}")
    return parsed["v"]


def parse_config_scalar(val_str: str, field_name: str) -> Any:
    """Parse a raw CLI string scalar for `field_name` according to TOML and YawConfig schema."""
    cleaned = val_str.strip()
    if field_name in SEQUENCE_FIELDS:
        if not cleaned or cleaned[0] not in ("[", '"', "'"):
            return cleaned
        val = _strict_toml_value(val_str, cleaned)
        if not isinstance(val, str) and not (isinstance(val, list) and all(isinstance(x, str) for x in val)):
            raise invalid_config(
                f"parse_config_scalar(): {field_name!r} requires a string or list of strings, got {val!r}"
            )
        return val
    if field_name in STRING_PATH_FIELDS:
        if field_name == "corpus_root" and cleaned.startswith("["):
            val = _strict_toml_value(val_str, cleaned)
            if not isinstance(val, list) or not val or not all(isinstance(x, str) for x in val):
                raise invalid_config(
                    f"parse_config_scalar(): {field_name!r} requires a non-empty string or list of strings, got {val!r}"
                )
            return val
        if field_name in OPTIONAL_PATH_FIELDS and cleaned.lower() in ("none", "null"):
            return None
        if len(cleaned) >= 2 and (cleaned[0] == cleaned[-1] and cleaned[0] in ('"', "'")):
            return _strict_toml_value(val_str, cleaned)
        return cleaned
    if field_name in INT_FIELDS:
        if field_name in OPTIONAL_INT_FIELDS and cleaned.lower() in ("none", "null"):
            return None
        val = _strict_toml_value(val_str, cleaned)
        if not is_strict_int(val):
            raise invalid_config(f"parse_config_scalar(): {field_name!r} requires an integer, got {val!r}")
        return val
    raise invalid_config(f"parse_config_scalar(): Unsupported scalar field: {field_name!r}")


def format_toml_scalar(val: Any) -> str:
    """Serialize a validated config scalar or string sequence to TOML syntax."""
    if isinstance(val, str):
        return json.dumps(val)
    if is_strict_int(val):
        return str(val)
    if isinstance(val, (list, tuple)):
        return f"[{', '.join([format_toml_scalar(x) for x in val])}]"
    raise invalid_config(f"format_toml_scalar(): Unsupported TOML scalar type {type(val).__name__}: {val!r}")


def _extract_toml_section_name(line: str) -> str | None:
    stripped = line.strip()
    if not stripped.startswith("[") or stripped.startswith("[[") or (close_idx := stripped.find("]")) == -1:
        return None
    trailing = stripped[close_idx + 1 :].strip()
    return stripped[1:close_idx].strip() or None if (not trailing or trailing.startswith("#")) else None


def _toml_bracket_delta(line: str) -> int:
    return sum([1 if m.group(1) else -1 for m in _TOML_SCAN_RE.finditer(line) if m.group(1) or m.group(2)])


def _resolve_toml_target(
    path: Path | str | None, workspace_override: Path | str | None, *, require_exists: bool, caller: str
) -> tuple[Path, Path | None]:
    toml_file: Path | None = None
    if path is not None:
        toml_file = (path if isinstance(path, Path) else Path(path)).resolve()
        if not toml_file.exists():
            raise invalid_config(f"{caller}(): Configuration file not found: {toml_file}")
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
        raise invalid_config(f"{caller}(): Configuration file not found: {candidate}")
    return base_dir, None


def _validate_toml_section(sec_name: str, section: Any, source_label: Path | None) -> dict[str, Any]:
    if not isinstance(section, dict):
        raise invalid_config(
            f"load_config(): [{sec_name}] in {source_label} must be a table, got {type(section).__name__}"
        )
    if "embed_batch_chars" in section:
        raise invalid_config(
            "load_config(): embed_batch_chars is retired; use embed_batch_size and embed_max_in_flight"
        )
    if sec_name not in ALLOWED_SECTIONS:
        for k in section:
            if k in FIELD_TO_SECTION:
                raise invalid_config(f"load_config(): {k} belongs in [{FIELD_TO_SECTION[k]}], not [{sec_name}]")
        raise invalid_config(f"load_config(): Unknown or retired section: [{sec_name}]")
    return section


def _parse_toml_section_entries(sec_name: str, section: dict[str, Any], kwargs: dict[str, Any]) -> None:
    for k, v in section.items():
        mapped_k = OPTIMIZATION_KEY_ALIASES.get(k, k) if sec_name == "optimization" else k
        expected_sec = "paths" if mapped_k == "workspace_root" else FIELD_TO_SECTION.get(mapped_k)
        if expected_sec is None:
            if k in OPTIMIZATION_KEY_ALIASES:
                raise invalid_config(f"load_config(): {k} belongs in [optimization], not [{sec_name}]")
            raise invalid_config(f"load_config(): Unknown or retired key: {sec_name}.{k}")
        if sec_name != expected_sec:
            raise invalid_config(f"load_config(): {k} belongs in [{expected_sec}], not [{sec_name}]")
        if mapped_k == "optimize_datasets":
            if isinstance(v, str) or (isinstance(v, list) and all(isinstance(item, str) for item in v)):
                kwargs[mapped_k] = tuple(parse_dataset_list(v))
            else:
                raise invalid_config(
                    f"load_config(): 'optimize_datasets' must be a string or list of strings, got {v!r}"
                )
        else:
            kwargs[mapped_k] = tuple(v) if isinstance(v, list) else v


def _parse_toml_config(raw_text: str, source_label: Path | None, base_dir: Path, has_ws_override: bool) -> YawConfig:
    try:
        data = tomllib.loads(raw_text)
    except tomllib.TOMLDecodeError as exc:
        raise invalid_config(f"load_config(): Invalid TOML in {source_label}: {exc}") from exc

    kwargs: dict[str, Any] = {}
    for sec_name, raw_section in data.items():
        section = _validate_toml_section(sec_name, raw_section, source_label)
        _parse_toml_section_entries(sec_name, section, kwargs)

    ws_raw = kwargs.pop("workspace_root", None)
    use_ws_raw = ws_raw is not None and not has_ws_override
    kwargs["workspace_root"] = (
        resolve_path(base_dir, ws_raw, ".", field_name="workspace_root") if use_ws_raw else base_dir
    )
    return YawConfig(**kwargs)


def load_config(path: Path | str | None = None, *, workspace_override: Path | str | None = None) -> YawConfig:
    """Load and validate a YawConfig from a TOML file (defaults to ./yaw.toml if present)."""
    base_dir, toml_file = _resolve_toml_target(path, workspace_override, require_exists=False, caller="load_config")
    if toml_file is None:
        return YawConfig(workspace_root=base_dir)
    cfg = _parse_toml_config(toml_file.read_text(encoding="utf-8"), toml_file, base_dir, bool(workspace_override))
    return apply_runtime_env_overrides(cfg)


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
        if sec_part not in ALLOWED_SECTIONS:
            raise invalid_config(f"{caller}(): Unknown section: [{sec_part}]")
    field_name = OPTIMIZATION_KEY_ALIASES.get(prop_name, prop_name) if sec_part in (None, "optimization") else prop_name
    resolved_sec = (
        "paths" if (allow_workspace_root and field_name == "workspace_root") else FIELD_TO_SECTION.get(field_name)
    )
    if resolved_sec is None:
        raise invalid_config(f"{caller}(): Unknown configuration key: {key!r}")
    if sec_part is not None and sec_part != resolved_sec:
        raise invalid_config(f"{caller}(): {prop_name} belongs in [{resolved_sec}], not [{sec_part}]")
    return resolved_sec, prop_name, field_name


def _serialized_config_field(cfg: YawConfig, field_name: str) -> Any:
    if field_name == "corpus_root" and cfg.corpus_subpaths:
        assert cfg.corpus_root is not None
        return [str(cfg.corpus_root / sub) for sub in cfg.corpus_subpaths]
    return _serialize_config_value(getattr(cfg, field_name))


def get_config_value(
    path: Path | str | None = None, key: str | None = None, *, workspace_override: Path | str | None = None
) -> Any:
    """Read a specific key or all configuration values from yaw.toml with resolved YawConfig defaults."""
    cfg = load_config(path, workspace_override=workspace_override)
    if key is None:
        return {f.name: _serialized_config_field(cfg, f.name) for f in fields(cfg) if f.name != "corpus_subpaths"}
    _, _, field_name = _resolve_config_key(key, caller="get_config_value", allow_workspace_root=True)
    return _serialized_config_field(cfg, field_name)


def set_config_value(
    key: str, raw_value: str, path: Path | str | None = None, *, workspace_override: Path | str | None = None
) -> tuple[str, Any]:
    """Safely update a configuration key in yaw.toml, verifying validity before atomic commit."""
    base_dir, toml_path = _resolve_toml_target(path, workspace_override, require_exists=True, caller="set_config_value")
    assert toml_path is not None

    resolved_section, prop_name, field_name = _resolve_config_key(
        key, caller="set_config_value", allow_workspace_root=False
    )
    parsed_val = parse_config_scalar(raw_value, field_name)
    target_prop = prop_name.removeprefix("optimize_") if prop_name.startswith("optimize_") else prop_name
    formatted_val = None if parsed_val is None else format_toml_scalar(parsed_val)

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
    "format_toml_scalar",
    "get_config_value",
    "load_config",
    "parse_config_scalar",
    "set_config_value",
    "write_text_atomic",
    "write_via_temp_atomic",
]
