"""Canonical typed contracts and pure deterministic helpers for Yaw."""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, TypeGuard

type EmbedFn = Callable[[list[str]], Any]

ErrorCode = Literal[
    "BUSY",
    "CONSISTENCY_ERROR",
    "EMPTY_INDEX",
    "INDEX_NOT_READY",
    "INVALID_INPUT",
    "MODEL_ERROR",
    "NOT_READY",
    "SHUTTING_DOWN",
]


class YawRuntimeError(RuntimeError):
    """Structured runtime failure carrying a stable machine-readable error code."""

    def __init__(self, code: ErrorCode, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code: ErrorCode = code
        self.detail: str = message


def is_strict_int(val: object, *, min_value: int | None = None, max_value: int | None = None) -> TypeGuard[int]:
    """Return True when `val` is a strict non-bool integer within optional inclusive bounds."""
    if isinstance(val, bool) or not isinstance(val, int):
        return False
    if min_value is not None and val < min_value:
        return False
    return max_value is None or val <= max_value


def require_strict_int(val: object, label: str, *, min_value: int | None = None, max_value: int | None = None) -> int:
    """Validate a strict non-bool integer within optional inclusive bounds or raise INVALID_INPUT."""
    if not is_strict_int(val, min_value=min_value, max_value=max_value):
        raise YawRuntimeError("INVALID_INPUT", f"{label} must be a valid integer, got {val!r}.")
    return val


def normalize_lf(text: str) -> str:
    """Normalize CRLF and CR line endings strictly to LF."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def read_utf8_lf(path: Path, *, label: str = "source file") -> str:
    """Read a UTF-8 file with LF-normalized line endings or raise CONSISTENCY_ERROR."""
    try:
        return normalize_lf(path.read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError) as exc:
        raise YawRuntimeError("CONSISTENCY_ERROR", f"Invalid UTF-8 or unreadable {label} {path}: {exc}") from exc


def strip_host_brackets(host: str) -> str:
    """Strip enclosing `[...]` brackets from an IPv6 host literal if present."""
    return host[1:-1] if host.startswith("[") and host.endswith("]") else host


def require_path(path: Path | None, label: str) -> Path:
    """Resolve a required configuration path or raise INVALID_INPUT when omitted."""
    if path is None:
        raise YawRuntimeError("INVALID_INPUT", f"require_path(): YawConfig.{label} must not be None.")
    return Path(path).resolve()


_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+")
_SK_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{6,}\b")
_URL_USERINFO_RE = re.compile(r"(https?://)([^:/@\s]+):([^@/\s]+)@")
_API_KEY_KV_RE = re.compile(
    r"(?i)([\"']?(?:\b|_)(?:api_key|auth_token)\b[\"']?\s*[=:]\s*)(?:\"[^\"\n]*\"|'[^'\n]*'|[^\s\"',;{}\[\]]+)"
)


def redact_secrets(text: str, api_key: str = "", auth_token: str = "") -> str:
    """Mask configured API keys, auth tokens, Bearer tokens, OpenAI keys, and URL credentials."""
    if not text:
        return text
    cleaned = text
    for secret in sorted((api_key, auth_token), key=len, reverse=True):
        if secret and len(secret) >= 4:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    cleaned = _BEARER_RE.sub("Bearer [REDACTED]", cleaned)
    cleaned = _SK_RE.sub("[REDACTED]", cleaned)
    cleaned = _URL_USERINFO_RE.sub(r"\1[REDACTED]@", cleaned)
    return _API_KEY_KV_RE.sub(r"\1[REDACTED]", cleaned)


def canonical_chunk_span_key(
    rel_path: str, start_line: int, end_line: int, char_start: int = 0, char_end: int = 0, source_hash: str = ""
) -> str:
    """Build the canonical provenance span key for deterministic chunk identity."""
    norm_path = rel_path.replace("\\", "/") if "\\" in rel_path else rel_path
    extra = f":{int(char_start)}:{int(char_end)}" if (char_start or char_end) else ""
    span = f"{norm_path}:{int(start_line)}:{int(end_line)}{extra}"
    return f"{span}:{source_hash}" if source_hash else span


def compute_chunk_int_id(
    rel_path: str, start_line: int, end_line: int, char_start: int = 0, char_end: int = 0, source_hash: str = ""
) -> int:
    """Compute positive signed 63-bit integer primary key from canonical chunk span."""
    key = canonical_chunk_span_key(rel_path, start_line, end_line, char_start, char_end, source_hash)
    return (int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") & 0x7FFFFFFFFFFFFFFF) or 1


def inclusive_end_line(start_line: int, end_line: int, end_column: int) -> int:
    """Convert half-open splitter end line/column into 1-indexed inclusive end line."""
    if end_column == 1 and end_line > start_line:
        return end_line - 1
    return max(start_line, end_line)


def split_lf_lines(text: str) -> list[str]:
    """Split normalized LF text strictly on `\\n` to stay 1-to-1 with byte/line numbers."""
    if not text:
        return []
    return text[:-1].split("\n") if text.endswith("\n") else text.split("\n")


CTRL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
DASH_RE = re.compile(r"[\u2010-\u2015\u2212]")
_LEADING_ATX_RE = re.compile(r"^#+\s*")
_CLOSING_ATX_RE = re.compile(r"(?:^|\s+)#+$")
_TITLE_TRAILING_SEP_RE = re.compile(r"(?:\s+-+|\s*[:{]+)+\s*$")
_TITLE_TAG_PREFIX_RE = re.compile(r"^\[[^\]]+\]\s+(.+)$")


def normalize_ast_heading(raw_line: str) -> str:
    """Normalize a Markdown heading or code declaration header into a clean title."""
    first = ""
    for ln in split_lf_lines(raw_line):
        if ln.strip():
            first = ln
            break
    head = " ".join(first.split())
    if not head:
        return ""
    if head.startswith("#"):
        head = _CLOSING_ATX_RE.sub("", _LEADING_ATX_RE.sub("", head)).strip()
    head = DASH_RE.sub("-", head)
    if m := _TITLE_TAG_PREFIX_RE.match(head):
        raw_grp = m.group(1)
        if isinstance(raw_grp, str) and (stripped := raw_grp.strip()):
            head = stripped
    head = _TITLE_TRAILING_SEP_RE.sub("", head)
    return " ".join(head.split())


def _strip_commonmark_indent(raw_line: str) -> str | None:
    stripped = raw_line.lstrip(" ")
    return None if raw_line.startswith("\t") or len(raw_line) - len(stripped) > 3 else stripped


def _atx_level(stripped: str) -> int:
    hashes = len(stripped) - len(stripped.lstrip("#"))
    return hashes if 1 <= hashes <= 6 and (len(stripped) == hashes or stripped[hashes] in (" ", "\t")) else 0


def advance_markdown_fence(raw_line: str, fence: tuple[str, int]) -> tuple[tuple[str, int], bool]:
    """Advance CommonMark fenced code block state for `raw_line`, returning `(next_fence, is_delimiter)`."""
    if (stripped := _strip_commonmark_indent(raw_line)) is None:
        return fence, False
    f_ch, f_len = fence
    if not f_ch and stripped.startswith(("```", "~~~")):
        ch = stripped[0]
        return (ch, len(stripped) - len(stripped.lstrip(ch))), True
    if f_ch and stripped.startswith(f_ch * f_len) and not stripped.strip(f_ch + " \t"):
        return ("", 0), True
    return fence, False


def leading_frontmatter_end(lines: Sequence[str], max_el: int | None = None) -> int:
    """Return the 0-based line index immediately after leading YAML frontmatter, or 0 if absent."""
    limit = len(lines) if max_el is None else min(len(lines), max(0, int(max_el)))
    first_idx = -1
    for i in range(limit):
        if lines[i].strip():
            first_idx = i
            break
    if first_idx < 0 or lines[first_idx].strip() != "---" or first_idx + 1 >= limit or not lines[first_idx + 1].strip():
        return 0
    for j in range(first_idx + 1, limit):
        ln = lines[j]
        s = ln.strip()
        if s in ("---", "..."):
            return j + 1
        if s and not (ln[0].isspace() or s[0] in ("#", "-") or ":" in s):
            return 0
    return 0


def _is_setext_underline(raw_line: str, ch: str) -> bool:
    if (stripped := _strip_commonmark_indent(raw_line)) is None:
        return False
    u = stripped.strip()
    return bool(u) and set(u) == {ch}


def _is_paragraph_interrupter(raw_line: str) -> bool:
    if (stripped := _strip_commonmark_indent(raw_line)) is None:
        return False
    if stripped.startswith(("```", "~~~", ">")) or _atx_level(stripped):
        return True
    u = stripped.strip()
    if u in ("-", "*", "+") or (len(stripped) >= 2 and stripped[0] in ("-", "*", "+") and stripped[1] in (" ", "\t")):
        return True
    no_ws = u.replace(" ", "").replace("\t", "")
    return len(no_ws) >= 3 and len(set(no_ws)) == 1 and no_ws[0] in ("-", "*", "_")


def markdown_heading_level(lines: Sequence[str], frame_line: int, *, frontmatter_end: int | None = None) -> int | None:
    """Return CommonMark ATX (1..6) or Setext (1..2) heading level for 1-indexed `frame_line`, or None."""
    if frame_line < 1 or frame_line > len(lines):
        return None
    raw = lines[frame_line - 1]
    if not raw.strip() or (stripped := _strip_commonmark_indent(raw)) is None:
        return None
    fm_end = leading_frontmatter_end(lines) if frontmatter_end is None else frontmatter_end
    if stripped.startswith(("```", "~~~", ">")) or frame_line <= fm_end:
        return None
    if lvl := _atx_level(stripped):
        return lvl
    if stripped.startswith(("-", "*", "+", "#")) or frame_line >= len(lines):
        return None
    no_ws0 = stripped.strip().replace(" ", "").replace("\t", "")
    if len(no_ws0) >= 3 and len(set(no_ws0)) == 1 and no_ws0[0] == "_":
        return None
    for idx in range(frame_line, min(len(lines), frame_line + 3)):
        cand = lines[idx]
        if not cand.strip():
            break
        if _is_setext_underline(cand, "="):
            return 1
        if _is_setext_underline(cand, "-"):
            return 2
        if _is_paragraph_interrupter(cand):
            break
    return None


def resolve_h1_at(lines: Sequence[str], idx: int, *, frontmatter_end: int | None = None) -> tuple[str, int] | None:
    """Resolve an ATX `#` or Setext `=` H1 heading at 0-based `idx`, returning `(title, next_line_idx)`."""
    if markdown_heading_level(lines, idx + 1, frontmatter_end=frontmatter_end) != 1:
        return None
    if lines[idx].lstrip(" ").startswith("#"):
        title = normalize_ast_heading(lines[idx])
        return (title, idx + 1) if title else None
    for u_idx in range(idx + 1, min(len(lines), idx + 4)):
        cand = lines[u_idx]
        if not cand.strip():
            break
        if _is_setext_underline(cand, "="):
            title = normalize_ast_heading(" ".join(lines[idx:u_idx]))
            return (title, u_idx + 1) if title else None
    return None


def resolve_corpus_path(corpus_root: Path | str, rel_path: str, *, resolved_root: bool = False) -> Path:
    """Resolve `rel_path` strictly inside `corpus_root`, rejecting traversal or absolute paths."""
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ValueError("Relative corpus path must be a non-empty string.")
    norm = rel_path.replace("\\", "/") if "\\" in rel_path else rel_path
    if norm.startswith("/") or (len(norm) >= 2 and norm[1] == ":"):
        raise ValueError(f"Absolute path not allowed: {rel_path!r}")
    if ".." in norm.split("/"):
        raise ValueError(f"Parent traversal not allowed: {rel_path!r}")
    root_str = (
        os.fspath(corpus_root)
        if (resolved_root and isinstance(corpus_root, Path))
        else os.path.realpath(os.fspath(corpus_root))
    )
    cand = os.path.realpath(f"{root_str.rstrip(os.sep)}{os.sep}{norm}")
    root_nc = os.path.normcase(root_str)
    try:
        if os.path.commonpath((root_nc, os.path.normcase(cand))) != root_nc:
            raise ValueError(f"Path escapes corpus root: {rel_path!r}")
    except ValueError:
        raise ValueError(f"Path escapes corpus root: {rel_path!r}") from None
    return Path(cand)


def require_corpus_dir(corpus_root: Path | str) -> Path:
    """Validate that `corpus_root` names an existing directory, resolving it or raising CONSISTENCY_ERROR."""
    if not isinstance(corpus_root, (Path, str)) or not str(corpus_root).strip():
        raise YawRuntimeError("CONSISTENCY_ERROR", "Valid corpus_root directory is required.")
    resolved = Path(corpus_root).resolve()
    if not resolved.is_dir():
        raise YawRuntimeError("CONSISTENCY_ERROR", f"corpus_root does not exist or is not a directory: {resolved}")
    return resolved


WIKI_REL_PREFIX = "wiki:"
RAW_REL_PREFIX = "raw:"


def is_wiki_rel_path(rel_path: str) -> bool:
    """Return whether `rel_path` carries the canonical `wiki:` provenance prefix."""
    return isinstance(rel_path, str) and rel_path.startswith(WIKI_REL_PREFIX)


def is_raw_rel_path(rel_path: str) -> bool:
    """Return whether `rel_path` carries the canonical `raw:` provenance prefix."""
    return isinstance(rel_path, str) and rel_path.startswith(RAW_REL_PREFIX)


def _make_prefixed_rel_path(rel_path: str, prefix: str, kind: str) -> str:
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ValueError(f"Relative {kind} path must be a non-empty string.")
    if CTRL_CHAR_RE.search(rel_path):
        raise ValueError(f"Control characters not allowed in {kind} path: {rel_path!r}")
    norm = rel_path.replace("\\", "/")
    if norm.startswith(prefix):
        raise ValueError(f"{kind.capitalize()} path is already prefixed: {rel_path!r}")
    raw_rel = Path(norm)
    if raw_rel.is_absolute() or norm.startswith("/") or (len(norm) >= 2 and norm[1] == ":"):
        raise ValueError(f"Absolute path not allowed: {rel_path!r}")
    if ".." in norm.split("/") or not raw_rel.parts or norm.endswith("/"):
        raise ValueError(f"Invalid relative {kind} path: {rel_path!r}")
    return f"{prefix}{norm}"


def _strip_prefixed_rel_path(rel_path: str, prefix: str, kind: str) -> str:
    if not isinstance(rel_path, str) or not rel_path.startswith(prefix):
        raise ValueError(f"Expected {prefix!r}-prefixed path, got {rel_path!r}")
    suffix = rel_path[len(prefix) :]
    if not suffix.strip():
        raise ValueError(f"{kind.capitalize()} path suffix must not be empty: {rel_path!r}")
    return suffix


def make_wiki_rel_path(rel_path: str) -> str:
    """Normalize `\\` to `/` and prefix a validated relative wiki path with `wiki:`."""
    return _make_prefixed_rel_path(rel_path, WIKI_REL_PREFIX, "wiki")


def make_raw_rel_path(rel_path: str) -> str:
    """Normalize `\\` to `/` and prefix a validated relative raw path with `raw:`."""
    return _make_prefixed_rel_path(rel_path, RAW_REL_PREFIX, "raw")


def strip_wiki_rel_path(rel_path: str) -> str:
    """Strip the `wiki:` prefix from a wiki relative path, raising ValueError if invalid."""
    return _strip_prefixed_rel_path(rel_path, WIKI_REL_PREFIX, "wiki")


def strip_raw_rel_path(rel_path: str) -> str:
    """Strip the `raw:` prefix from a raw relative path, raising ValueError if invalid."""
    return _strip_prefixed_rel_path(rel_path, RAW_REL_PREFIX, "raw")


def resolve_source_path(
    rel_path: str,
    corpus_root: Path | str,
    wiki_root: Path | str | None = None,
    raw_root: Path | str | None = None,
) -> Path:
    """Resolve a corpus, `wiki:`-, or `raw:`-prefixed relative path against its configured root."""
    if is_wiki_rel_path(rel_path):
        if wiki_root is None:
            raise YawRuntimeError(
                "CONSISTENCY_ERROR", f"Cannot resolve wiki path {rel_path!r} when wiki_root is not configured."
            )
        return resolve_corpus_path(wiki_root, strip_wiki_rel_path(rel_path))
    if is_raw_rel_path(rel_path):
        if raw_root is None:
            raise YawRuntimeError(
                "CONSISTENCY_ERROR", f"Cannot resolve raw path {rel_path!r} when raw_root is not configured."
            )
        return resolve_corpus_path(raw_root, strip_raw_rel_path(rel_path))
    return resolve_corpus_path(corpus_root, rel_path)


@dataclass(frozen=True, slots=True)
class ChunkPointer:
    """Zero-copy provenance pointer referencing a disk-backed source span."""

    chunk_id: int
    rel_path: str
    source_hash: str
    start_line: int
    end_line: int
    char_start: int = 0
    char_end: int = 0
    ast_island_start: int = 1
    ast_island_end: int = 1
    title: str = ""

    @property
    def rel_posix_path(self) -> str:
        return self.rel_path.replace("\\", "/")

    @property
    def provenance(self) -> Literal["corpus", "wiki", "raw"]:
        rel = self.rel_posix_path
        if is_wiki_rel_path(rel):
            return "wiki"
        if is_raw_rel_path(rel):
            return "raw"
        return "corpus"

    @property
    def span_label(self) -> str:
        base = f"{self.rel_posix_path}:{self.start_line}-{self.end_line}"
        return f"{base}@{self.char_start}-{self.char_end}" if (self.char_start or self.char_end) else base


@dataclass(frozen=True, slots=True)
class HydratedPassage:
    """Disk-hydrated passage paired with its provenance pointer and retrieval score."""

    pointer: ChunkPointer
    text: str
    score: float
    stale_on_disk: bool = False
    hydrated_start_line: int | None = None
    hydrated_end_line: int | None = None

    @property
    def resolved_start_line(self) -> int:
        return self.pointer.start_line if self.hydrated_start_line is None else self.hydrated_start_line

    @property
    def resolved_end_line(self) -> int:
        return self.pointer.end_line if self.hydrated_end_line is None else self.hydrated_end_line


@dataclass(frozen=True, slots=True)
class QAResult:
    """Grounded question-answering output with provenance citations."""

    question: str
    answer: str
    citations: tuple[str, ...] = ()
    passages: tuple[HydratedPassage, ...] = ()
    latency_ms: float = 0.0
    turns: int = 0


@dataclass(frozen=True, slots=True)
class DaemonStatus:
    """Non-blocking daemon lifecycle, sync state, and chunk count snapshot."""

    lifecycle: str = "stopped"
    provider_ready: bool = False
    sync_state: str = "idle"
    queue_depth: int = 0
    active_op: str | None = None
    last_error: str | None = None
    last_sync_at: float | None = None
    pid: int | None = None
    num_chunks: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_ALREADY_PREFIXED_DOC_RE = re.compile(r"^title: (?:none|[^\r\n]+?) \| text: ")
_MAX_EMBED_TITLE_CHARS = 256
_QUERY_PREFIXES: dict[str, str] = {
    "search": "task: search result | query: ",
    "titled": "task: search result | query: ",
    "qa": "task: question answering | query: ",
    "distinct": "task: question answering | query: ",
    "distinct-titled": "task: question answering | query: ",
    "fact": "task: fact checking | query: ",
}
EMBEDDING_TASK_MODES: frozenset[str] = frozenset(_QUERY_PREFIXES)
_QUERY_PREFIX_VALUES: tuple[str, ...] = tuple(frozenset(_QUERY_PREFIXES.values()))
_DOCUMENT_PREFIX = "title: none | text: "


def render_document_text(title: str, body: str) -> str:
    """Render benchmark dataset fields once, preserving an already present title line."""
    if title and body != title and not body.startswith((title + "\n", title + "\r\n")):
        return f"{title}\n{body}"
    return body


def format_query_for_embedding(query: str, task_mode: str = "distinct-titled") -> str:
    """Format a query string using the EmbeddingGemma task prefix configured for Yaw."""
    if not isinstance(query, str):
        raise TypeError("Embedding query must be a string.")
    if task_mode not in _QUERY_PREFIXES:
        raise ValueError(f"Unsupported embedding task_mode: {task_mode!r}")
    if query.startswith(_QUERY_PREFIX_VALUES):
        raise ValueError("Pass raw query text, not an already prefixed embedding input.")
    return _QUERY_PREFIXES[task_mode] + query


def format_doc_for_embedding(text: str, title: str = "", task_mode: str = "distinct-titled") -> str:
    """Wrap passage `text` with an explicit known `title`, or `title: none` when unknown."""
    if not isinstance(text, str):
        raise TypeError("Embedding document text must be a string.")
    if task_mode not in _QUERY_PREFIXES:
        raise ValueError(f"Unsupported embedding task_mode: {task_mode!r}")
    if text.startswith(_DOCUMENT_PREFIX) or _ALREADY_PREFIXED_DOC_RE.match(text):
        raise ValueError("Pass raw document text, not an already prefixed embedding input.")
    if task_mode in ("titled", "distinct-titled") and title:
        clean_title = " ".join(title.split()).replace(" | text: ", " - text: ")
        if clean_title and len(clean_title) <= _MAX_EMBED_TITLE_CHARS:
            return f"title: {clean_title} | text: {text}"
    return _DOCUMENT_PREFIX + text


CITATION_BLOCK_RE = re.compile(r"\[(?:chunk_id=\d+(?:\s*[,;]\s*(?:chunk_id=)?\d+)*)\]")
_CHUNK_NUM_RE = re.compile(r"\d+")
_PUNCT_WS_RE = re.compile(r"\s+([.,;:!?])")
_HSPACE_PUNCT_RE = re.compile(r"[ \t]+([.,;:!?])")
_WIKI_SOURCES_SECTION_RE = re.compile(r"(?im)^[ \t]*##\s+Sources\s*$")
_WIKI_SOURCE_DEF_RE = re.compile(r"(?m)^[ \t]*\[\d+\]:[ \t]+\S+.*$")
_WIKI_LEADING_REF_RE = re.compile(r"(?m)^[ \t]*\[\d+\][ \t]*")
_WIKI_INLINE_REF_RE = re.compile(r"[ \t]*\[\d+\]")
_FENCED_OR_INLINE_CODE_RE = re.compile(r"```[\s\S]*?```|~~~[\s\S]*?~~~|`[^`\n]+`")
_MULTI_HSPACE_RE = re.compile(r"[ \t]{2,}")


def _strip_wiki_refs_segment(seg: str) -> str:
    cleaned = _WIKI_INLINE_REF_RE.sub("", _WIKI_LEADING_REF_RE.sub("", _WIKI_SOURCE_DEF_RE.sub("", seg)))
    return _HSPACE_PUNCT_RE.sub(r"\1", _MULTI_HSPACE_RE.sub(" ", cleaned))


def strip_wiki_sources_for_indexing(text: str) -> str:
    """Strip CommonMark `## Sources` definitions and outside-code `[n]` refs before indexing/scoring."""
    if not text:
        return text
    head = text[: m.start()].rstrip() if (m := _WIKI_SOURCES_SECTION_RE.search(text)) is not None else text
    if not head.strip():
        return ""
    parts: list[str] = []
    pos = 0
    for code_m in _FENCED_OR_INLINE_CODE_RE.finditer(head):
        if code_m.start() > pos:
            parts.append(_strip_wiki_refs_segment(head[pos : code_m.start()]))
        parts.append(code_m.group(0))
        pos = code_m.end()
    if pos < len(head):
        parts.append(_strip_wiki_refs_segment(head[pos:]))
    return "\n".join(ln.rstrip() for ln in "".join(parts).splitlines()).strip()


def extract_inline_chunk_ids(text: str) -> list[int]:
    """Return deduplicated `[chunk_id=<int>]` identifiers in order of appearance."""
    if "[chunk_id=" not in text:
        return []
    return list(
        dict.fromkeys([int(n) for m in CITATION_BLOCK_RE.finditer(text) for n in _CHUNK_NUM_RE.findall(m.group(0))])
    )


def strip_inline_citations(text: str) -> str:
    """Remove inline `[chunk_id=<int>]` markers from an answer string."""
    cleaned = CITATION_BLOCK_RE.sub("", text) if "[chunk_id=" in text else text
    return _PUNCT_WS_RE.sub(r"\1", " ".join(cleaned.split()))


__all__ = [
    "CITATION_BLOCK_RE",
    "CTRL_CHAR_RE",
    "ChunkPointer",
    "DASH_RE",
    "DaemonStatus",
    "EMBEDDING_TASK_MODES",
    "EmbedFn",
    "ErrorCode",
    "HydratedPassage",
    "QAResult",
    "RAW_REL_PREFIX",
    "WIKI_REL_PREFIX",
    "YawRuntimeError",
    "advance_markdown_fence",
    "canonical_chunk_span_key",
    "compute_chunk_int_id",
    "extract_inline_chunk_ids",
    "format_doc_for_embedding",
    "format_query_for_embedding",
    "inclusive_end_line",
    "is_raw_rel_path",
    "is_strict_int",
    "is_wiki_rel_path",
    "leading_frontmatter_end",
    "make_raw_rel_path",
    "make_wiki_rel_path",
    "markdown_heading_level",
    "normalize_ast_heading",
    "normalize_lf",
    "read_utf8_lf",
    "redact_secrets",
    "render_document_text",
    "require_corpus_dir",
    "require_path",
    "require_strict_int",
    "resolve_corpus_path",
    "resolve_h1_at",
    "resolve_source_path",
    "split_lf_lines",
    "strip_host_brackets",
    "strip_inline_citations",
    "strip_raw_rel_path",
    "strip_wiki_rel_path",
    "strip_wiki_sources_for_indexing",
]
