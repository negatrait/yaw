"""Stdlib-only transcript tail reading, read-path extraction, and mid-turn pivot query helpers."""

from __future__ import annotations

import contextlib
import json
import os
import posixpath
import re
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

from yaw.runtime.hook_mcp import redact_text

_READ_TOOL_NAMES = frozenset({"read_file", "view_file", "read_chunk", "Read", "View"})
_PATH_ARG_KEYS = ("path", "file_path", "Path", "AbsolutePath", "target_file", "rel_path", "rel_posix_path")
_ERROR_LINE_RE = re.compile(
    r"(?:\bTraceback\b|\bFAILED\s+"
    r"|\b(?:[a-z_][a-z0-9_]*\.)*[A-Z][A-Za-z0-9_]*(?:Error|Exception)\s*:"
    r"|\b(?:Error|Exception)\s*:)"
)
_BACKTICK_IDENT_RE = re.compile(r"(?<!`)`([A-Za-z0-9_./\\-]{4,})`(?!`)")
_READ_CHUNK_HEADER_RE = re.compile(r"\[chunk_id=\d+\]\s+\(([^\n()]+?):\d+-\d+\)")
_TOKEN_RE = re.compile(r"[a-z0-9_]{2,}")
_FENCE_RE = re.compile(r"```+")


def _parse_jsonl_lines(raw: bytes) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for raw_line in raw.decode("utf-8", errors="replace").splitlines():
        if line := raw_line.strip():
            with contextlib.suppress(json.JSONDecodeError):
                entry = json.loads(line)
                if isinstance(entry, dict):
                    entries.append(entry)
    return entries


def read_recent_transcript_entries(
    transcript_path: Path | None,
    *,
    max_bytes: int = 65536,
) -> list[dict[str, Any]]:
    """Read valid JSON object lines from at most the last `max_bytes` bytes of a JSONL transcript."""
    if transcript_path is None or max_bytes <= 0:
        return []
    with contextlib.suppress(OSError):
        if not transcript_path.is_file():
            return []
        with transcript_path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            offset = max(0, fh.tell() - max_bytes)
            fh.seek(offset, os.SEEK_SET)
            raw = fh.read()
        if offset > 0:
            _, sep, raw = raw.partition(b"\n")
            if not sep:
                return []
        return _parse_jsonl_lines(raw)
    return []


def _clean_rel_fragment(rel: str) -> str | None:
    posix = rel.strip().replace("\\", "/")
    if not posix:
        return None
    norm = posixpath.normpath(posix)
    while norm.startswith("./"):
        norm = norm[2:]
    if norm in {"", "."} or norm == ".." or norm.startswith(("../", "/")):
        return None
    return norm.casefold()


def _candidate_root_strings(root: Path) -> list[str]:
    candidates = [str(root).replace("\\", "/")]
    with contextlib.suppress(OSError):
        resolved = str(root.resolve()).replace("\\", "/")
        if resolved not in candidates:
            candidates.append(resolved)
    return candidates


def _match_root_prefix(norm_abs: str, root_str: str, *, is_win_abs: bool) -> str | None:
    root_norm = posixpath.normpath(root_str).rstrip("/")
    root_is_win = len(root_norm) >= 3 and root_norm[0].isalpha() and root_norm[1:3] == ":/"
    prefix = "/" if root_norm in {"", "/"} else f"{root_norm}/"
    case_insensitive = is_win_abs or root_is_win
    if norm_abs.startswith(prefix) or (case_insensitive and norm_abs.casefold().startswith(prefix.casefold())):
        return _clean_rel_fragment(norm_abs[len(prefix) :])
    return None


def _resolve_disk_relative(raw_path: str, root: Path) -> str | None:
    with contextlib.suppress(OSError, ValueError):
        raw_obj = Path(raw_path)
        if raw_obj.is_absolute():
            return _clean_rel_fragment(raw_obj.resolve().relative_to(root.resolve()).as_posix())
    return None


def _resolve_abs_rel_path(posix_path: str, raw_path: str, workspace_roots: Sequence[Path]) -> str | None:
    norm_abs = posixpath.normpath(posix_path)
    is_win_abs = len(norm_abs) >= 3 and norm_abs[0].isalpha() and norm_abs[1:3] == ":/"
    for root in workspace_roots or (Path.cwd(),):
        for root_str in _candidate_root_strings(root):
            if (rel := _match_root_prefix(norm_abs, root_str, is_win_abs=is_win_abs)) is not None:
                return rel
        if (rel := _resolve_disk_relative(raw_path, root)) is not None:
            return rel
    return None


def _normalize_rel_path(raw_path: str, *, workspace_roots: Sequence[Path] = ()) -> str | None:
    cleaned = raw_path.strip()
    if not cleaned:
        return None
    posix = cleaned.replace("\\", "/")
    if posix.startswith(("raw:", "wiki:")):
        scheme, rest = posix.split(":", 1)
        clean_rest = _clean_rel_fragment(rest)
        return f"{scheme}:{clean_rest}" if clean_rest is not None else None
    is_win_abs = len(posix) >= 3 and posix[0].isalpha() and posix[1:3] == ":/"
    if is_win_abs or posix.startswith("/"):
        return _resolve_abs_rel_path(posix, cleaned, workspace_roots)
    return _clean_rel_fragment(posix)


def _add_normalized_path(out: set[str], candidate: Any, workspace_roots: Sequence[Path]) -> None:
    if (
        isinstance(candidate, str)
        and (norm := _normalize_rel_path(candidate, workspace_roots=workspace_roots)) is not None
    ):
        out.add(norm)


def _iter_tool_call_records(entry: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    records: list[Mapping[str, Any]] = []
    for key in ("tool_calls", "toolCalls"):
        raw_calls = entry.get(key)
        if isinstance(raw_calls, Sequence) and not isinstance(raw_calls, (str, bytes)):
            records.extend(item for item in raw_calls if isinstance(item, Mapping))
    content = entry.get("content")
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
        records.extend(
            block
            for block in content
            if isinstance(block, Mapping)
            and (block.get("type") in {"tool_use", "function", "tool_call"} or "function" in block)
        )
    if entry.get("type") in {"TOOL_CALL", "tool_call", "tool_use"}:
        records.append(entry)
    return records


def _unwrap_tool_call(tc: Mapping[str, Any]) -> tuple[str, Any, str | None]:
    raw_id = tc.get("id") or tc.get("call_id") or tc.get("tool_use_id")
    call_id = str(raw_id) if isinstance(raw_id, str) and raw_id else None
    fn = tc.get("function")
    if isinstance(fn, Mapping):
        name = str(fn.get("name") or "").strip()
        raw_args = fn.get("arguments") if "arguments" in fn else fn.get("input")
        return name, raw_args, call_id
    name = str(tc.get("name") or tc.get("toolName") or tc.get("tool") or "").strip()
    for arg_key in ("arguments", "input", "args", "parameters"):
        if arg_key in tc:
            return name, tc.get(arg_key), call_id
    return name, None, call_id


def _parse_tool_args(raw_args: Any) -> Mapping[str, Any] | None:
    if isinstance(raw_args, Mapping):
        return raw_args
    if isinstance(raw_args, str):
        with contextlib.suppress(json.JSONDecodeError):
            parsed = json.loads(raw_args)
            if isinstance(parsed, Mapping):
                return parsed
    return None


def _extract_result_mapping_paths(data: Mapping[str, Any], workspace_roots: Sequence[Path]) -> set[str]:
    found: set[str] = set()
    for key in ("rel_posix_path", "rel_path", "path"):
        _add_normalized_path(found, data.get(key), workspace_roots)
    for nested_key in ("source", "structuredContent", "output", "result"):
        nested = data.get(nested_key)
        if isinstance(nested, Mapping):
            found.update(_extract_result_mapping_paths(nested, workspace_roots))
    results = data.get("results")
    if isinstance(results, Sequence) and not isinstance(results, (str, bytes)):
        for item in results:
            if isinstance(item, Mapping):
                found.update(_extract_result_mapping_paths(item, workspace_roots))
    return found


def _read_chunk_result_candidates(entry: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    candidates: list[Mapping[str, Any]] = []
    if entry.get("type") in {"TOOL_RESULT", "tool_result"} or entry.get("role") == "tool":
        candidates.append(entry)
    for container_key in ("content", "tool_call_results"):
        raw_items = entry.get(container_key)
        if isinstance(raw_items, Sequence) and not isinstance(raw_items, (str, bytes)):
            candidates.extend(
                item
                for item in raw_items
                if isinstance(item, Mapping)
                and (container_key == "tool_call_results" or item.get("type") == "tool_result")
            )
    return candidates


def _append_mapping_texts(out: list[str], val: Mapping[str, Any]) -> None:
    out.extend(_extract_block_texts(val.get("content"), include_tool_results=True))
    if isinstance(txt := val.get("text"), str) and txt.strip():
        out.append(txt)


def _read_chunk_candidate_texts(cand: Mapping[str, Any]) -> list[str]:
    texts = _extract_block_texts(cand.get("content"), include_tool_results=True)
    for key in ("text", "output", "result"):
        val = cand.get(key)
        if isinstance(val, str) and val.strip():
            texts.append(val)
        elif key in ("output", "result") and isinstance(val, Mapping):
            _append_mapping_texts(texts, val)
    return texts


def _extract_read_chunk_text_paths(text: str, workspace_roots: Sequence[Path]) -> set[str]:
    found: set[str] = set()
    with contextlib.suppress(json.JSONDecodeError):
        parsed = json.loads(text)
        if isinstance(parsed, Mapping):
            found.update(_extract_result_mapping_paths(parsed, workspace_roots))
    for raw_rel in _READ_CHUNK_HEADER_RE.findall(text):
        _add_normalized_path(found, raw_rel, workspace_roots)
    return found


def _collect_read_chunk_result_paths(
    entry: Mapping[str, Any],
    read_chunk_ids: set[str],
    workspace_roots: Sequence[Path],
) -> set[str]:
    paths: set[str] = set()
    for cand in _read_chunk_result_candidates(entry):
        cand_name = str(cand.get("name") or "").strip()
        cand_id = cand.get("tool_call_id") or cand.get("call_id") or cand.get("tool_use_id")
        if cand_name != "read_chunk" and not (isinstance(cand_id, str) and cand_id in read_chunk_ids):
            continue
        paths.update(_extract_result_mapping_paths(cand, workspace_roots))
        for text in _read_chunk_candidate_texts(cand):
            paths.update(_extract_read_chunk_text_paths(text, workspace_roots))
    return paths


def _extract_read_call_paths(
    tc: Mapping[str, Any],
    read_chunk_ids: set[str],
    workspace_roots: Sequence[Path],
) -> set[str]:
    name, raw_args, call_id = _unwrap_tool_call(tc)
    if name not in _READ_TOOL_NAMES:
        return set()
    if name == "read_chunk" and call_id is not None:
        read_chunk_ids.add(call_id)
    args = _parse_tool_args(raw_args)
    if args is None:
        return set()
    found: set[str] = set()
    for key in _PATH_ARG_KEYS:
        _add_normalized_path(found, args.get(key), workspace_roots)
    if name == "read_chunk" and isinstance(args.get("source"), Mapping):
        _add_normalized_path(found, args["source"].get("rel_posix_path"), workspace_roots)
    return found


def extract_read_rel_paths(
    entries: Sequence[Mapping[str, Any]],
    *,
    workspace_roots: Sequence[Path] = (),
) -> set[str]:
    """Extract normalized lowercase POSIX repo-relative file paths read in transcript tool calls."""
    opened: set[str] = set()
    read_chunk_ids: set[str] = set()
    for entry in entries:
        for tc in _iter_tool_call_records(entry):
            opened.update(_extract_read_call_paths(tc, read_chunk_ids, workspace_roots))
        opened.update(_collect_read_chunk_result_paths(entry, read_chunk_ids, workspace_roots))
    return opened


def _is_user_input_entry(entry: Mapping[str, Any]) -> bool:
    if entry.get("type") == "USER_INPUT":
        return True
    if entry.get("role") != "user":
        return False
    content = entry.get("content")
    if isinstance(content, list):
        has_tool_result = any(isinstance(b, Mapping) and b.get("type") == "tool_result" for b in content)
        has_user_text = any(
            isinstance(b, Mapping) and b.get("type") == "text" and str(b.get("text") or "").strip() for b in content
        )
        if has_tool_result and not has_user_text:
            return False
    return True


def _extract_single_block_texts(item: Mapping[str, Any], *, include_tool_results: bool) -> list[str]:
    btype = item.get("type")
    if btype == "text":
        txt = item.get("text")
        return [txt] if isinstance(txt, str) and txt.strip() else []
    if include_tool_results and btype == "tool_result":
        parts = _extract_block_texts(item.get("content"), include_tool_results=False)
        txt = item.get("text")
        if isinstance(txt, str) and txt.strip():
            parts.append(txt)
        return parts
    return []


def _extract_block_texts(raw_content: Any, *, include_tool_results: bool) -> list[str]:
    if isinstance(raw_content, str):
        return [raw_content] if raw_content.strip() else []
    if not isinstance(raw_content, list):
        return []
    parts: list[str] = []
    for item in raw_content:
        if isinstance(item, Mapping):
            parts.extend(_extract_single_block_texts(item, include_tool_results=include_tool_results))
    return parts


def _extract_result_item_texts(res: Any) -> list[str]:
    if isinstance(res, str):
        return [res] if res.strip() else []
    if not isinstance(res, Mapping):
        return []
    texts: list[str] = []
    for key in ("content", "output", "stderr", "error", "text", "result"):
        val = res.get(key)
        if isinstance(val, str) and val.strip():
            texts.append(val)
        elif key == "content":
            texts.extend(_extract_block_texts(val, include_tool_results=True))
    return texts


def _extract_tool_call_result_texts(raw_results: Any) -> list[str]:
    if not isinstance(raw_results, Sequence) or isinstance(raw_results, (str, bytes)):
        return []
    texts: list[str] = []
    for res in raw_results:
        texts.extend(_extract_result_item_texts(res))
    return texts


def _collect_assistant_tool_texts(entry: Mapping[str, Any]) -> list[str]:
    if _is_user_input_entry(entry):
        return []
    texts: list[str] = []
    etype, erole = entry.get("type"), entry.get("role")
    is_tool_entry = etype in {"TOOL_RESULT", "tool_result"} or erole in {"tool", "user"}
    if etype == "PLANNER_RESPONSE" or erole == "assistant" or is_tool_entry:
        texts.extend(_extract_block_texts(entry.get("content"), include_tool_results=True))
    if is_tool_entry:
        texts.extend(
            val
            for k in ("output", "stderr", "error", "text", "result")
            if isinstance(val := entry.get(k), str) and val.strip()
        )
    texts.extend(_extract_tool_call_result_texts(entry.get("tool_call_results")))
    return texts


def _extract_novel_error_lines(texts: Sequence[str], user_tokens: set[str]) -> list[str]:
    specific: list[str] = []
    generic_tb: list[str] = []
    seen_cf: set[str] = set()
    for text in texts:
        for raw_line in text.splitlines():
            line = " ".join(raw_line.split())
            if not line or (match := _ERROR_LINE_RE.search(line)) is None:
                continue
            err_phrase = line[match.start() :]
            novel = set(_TOKEN_RE.findall(err_phrase.casefold())) - user_tokens
            if not novel or (len(novel) < 2 and max(len(tok) for tok in novel) < 4):
                continue
            cf = err_phrase.casefold()
            if cf in seen_cf:
                continue
            seen_cf.add(cf)
            (generic_tb if cf.startswith("traceback (most recent call last)") else specific).append(err_phrase)
    return [*specific, *generic_tb]


def _extract_novel_backtick_idents(texts: Sequence[str], user_cf: str, opened_cf: set[str]) -> list[str]:
    novel: list[str] = []
    seen_cf: set[str] = set()
    for text in texts:
        masked = _FENCE_RE.sub("   ", text)
        for raw_ident in _BACKTICK_IDENT_RE.findall(masked):
            norm = raw_ident.strip().replace("\\", "/")
            while norm.startswith("./"):
                norm = norm[2:]
            norm_cf = norm.casefold()
            if len(norm) < 4 or not any(ch.isalnum() for ch in norm):
                continue
            if norm_cf in user_cf or raw_ident.casefold() in user_cf or norm_cf in opened_cf:
                continue
            if norm_cf not in seen_cf:
                seen_cf.add(norm_cf)
                novel.append(norm)
    return novel


def _extract_user_entry_text(entry: Mapping[str, Any]) -> str:
    return "\n".join(_extract_block_texts(entry.get("content"), include_tool_results=False))


def _collect_turn_output_texts(entries: Sequence[Mapping[str, Any]]) -> tuple[str, list[str]]:
    turn_start = 0
    for idx in range(len(entries) - 1, -1, -1):
        if _is_user_input_entry(entries[idx]):
            turn_start = idx + 1
            break
    turn_user_text = _extract_user_entry_text(entries[turn_start - 1]) if turn_start > 0 else ""
    texts: list[str] = []
    for entry in entries[turn_start:]:
        texts.extend(_collect_assistant_tool_texts(entry))
    return turn_user_text, texts


def _format_pivot_query(error_lines: list[str], novel_idents: list[str], max_chars: int) -> str:
    err_joined_cf = " ".join(error_lines).replace("\\", "/").casefold()
    parts = [*error_lines, *(ident for ident in novel_idents if ident.casefold() not in err_joined_cf)]
    cleaned = " ".join(redact_text(" ".join(parts)).split())
    if len(cleaned) > max_chars:
        cut = cleaned.rfind(" ", 0, max_chars + 1)
        cleaned = cleaned[: cut if cut >= max_chars // 2 else max_chars].rstrip()
    return cleaned if len(cleaned) >= 8 else ""


def extract_midturn_pivot_query(
    entries: Sequence[Mapping[str, Any]],
    *,
    last_user_input: str,
    opened_paths: Collection[str],
    max_chars: int = 300,
) -> str:
    """Derive a zero-parameter mid-turn pivot query from newly surfaced errors or >=2 novel backticked symbols."""
    if max_chars < 8 or not entries:
        return ""
    turn_user_text, texts = _collect_turn_output_texts(entries)
    if not texts:
        return ""
    combined_user = f"{last_user_input}\n{turn_user_text}" if turn_user_text else last_user_input
    user_tokens = set(_TOKEN_RE.findall(combined_user.casefold()))
    user_cf = " ".join(combined_user.split()).replace("\\", "/").casefold()
    opened_cf = {norm for p in opened_paths if p and (norm := _clean_rel_fragment(p) or p.strip().casefold())}

    error_lines = _extract_novel_error_lines(texts, user_tokens)
    novel_idents = _extract_novel_backtick_idents(texts, user_cf, opened_cf)
    if not error_lines and len(novel_idents) < 2:
        return ""
    return _format_pivot_query(error_lines, novel_idents, max_chars)
