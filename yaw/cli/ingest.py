"""Bounded source ingestion (`yaw ingest`) for local files, HTTP(S) URLs, HTML, and PDFs."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, override

from yaw.cli.http_client import is_loopback_netloc, require_non_empty_str
from yaw.core import YawConfig, YawRuntimeError, normalize_lf, redact_secrets

MAX_INGEST_BYTES = 20 * 1024 * 1024
_PYPDF_EXTRACT_SCRIPT = (
    "import io, pypdf, sys; "
    "r = pypdf.PdfReader(io.BytesIO(sys.stdin.buffer.read())); "
    "pages = [str(p.extract_text() or '').strip() for p in r.pages]; "
    "sys.stdout.write('\\n\\n'.join(t for t in pages if t))"
)


class _HtmlToMarkdownParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self._row_has_cell = False
        self._between_cells = False
        self.title_parts: list[str] = []
        self._chunks: list[str] = []

    @override
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        _ = attrs
        t = tag.lower()
        if t in ("script", "style", "noscript", "svg"):
            self._skip_depth += 1
            return
        if t == "title":
            self._in_title = True
        elif self._skip_depth == 0:
            if t in ("h1", "h2", "h3", "h4", "h5", "h6"):
                self._chunks.append(f"\n\n{'#' * int(t[1])} ")
            elif t == "li":
                self._chunks.append("\n- ")
            elif t == "tr":
                self._chunks.append("\n\n")
                self._row_has_cell = False
                self._between_cells = True
            elif t in ("td", "th"):
                if self._row_has_cell:
                    self._chunks.append(" | ")
                self._row_has_cell = True
                self._between_cells = False
            elif t in ("p", "div", "section", "article", "blockquote", "pre"):
                self._chunks.append("\n\n")
            elif t == "br":
                self._chunks.append("\n")

    @override
    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("script", "style", "noscript", "svg"):
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if t == "title":
            self._in_title = False
        elif self._skip_depth == 0:
            if t in ("td", "th"):
                self._between_cells = True
            elif t == "tr":
                self._row_has_cell = False
                self._between_cells = False
            elif t in (
                "h1",
                "h2",
                "h3",
                "h4",
                "h5",
                "h6",
                "p",
                "div",
                "pre",
                "blockquote",
                "ul",
                "ol",
            ):
                self._chunks.append("\n\n")

    @override
    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self.title_parts.append(data)
        elif self._between_cells and not data.strip():
            return
        else:
            self._chunks.append(data)

    def render(self) -> tuple[str, str]:
        raw = "".join(self._chunks)
        lines = [line.rstrip() for line in normalize_lf(raw).splitlines()]
        collapsed: list[str] = []
        blank_run = 0
        for line in lines:
            if not line.strip():
                blank_run += 1
                if blank_run <= 1 and collapsed:
                    collapsed.append("")
            else:
                blank_run = 0
                collapsed.append(line)
        title = " ".join("".join(self.title_parts).split()).strip()
        return title, "\n".join(collapsed).strip()


def _derive_ingest_slug(raw_name: str) -> str:
    cleaned = re.sub(r"[^a-z0-9_-]+", "-", raw_name.strip().lower()).strip("-_")
    return (cleaned or "ingested")[:64]


def load_ingest_bytes(source: str, cfg: YawConfig) -> tuple[bytes, str, str, str, str]:
    """Load bounded source bytes and metadata from a local file or http(s) URL."""
    parsed = urllib.parse.urlsplit(source)
    if parsed.scheme in ("http", "https"):
        if not parsed.netloc:
            raise YawRuntimeError("INVALID_INPUT", f"Invalid URL: {source!r}")
        opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({}))
            if is_loopback_netloc(source)
            else urllib.request.build_opener()
        )
        req = urllib.request.Request(source, headers={"User-Agent": "yaw-ingest/1.0"})
        safe_url = redact_secrets(source, cfg.api_key, cfg.auth_token)
        try:
            with opener.open(req, timeout=30.0) as resp:
                raw_bytes = bytes(resp.read(MAX_INGEST_BYTES + 1))
                ctype = str(resp.headers.get_content_type() or "").lower()
        except (OSError, urllib.error.URLError) as exc:
            raise YawRuntimeError("INVALID_INPUT", f"Failed to fetch URL {safe_url}: {exc}") from exc
        if len(raw_bytes) > MAX_INGEST_BYTES:
            raise YawRuntimeError(
                "INVALID_INPUT",
                f"Source {safe_url} exceeds maximum ingest size of {MAX_INGEST_BYTES} bytes.",
            )
        url_path = Path(parsed.path)
        stem = url_path.stem or (parsed.hostname or "ingested")
        return raw_bytes, url_path.suffix.lower(), ctype, safe_url, stem
    if parsed.scheme and len(parsed.scheme) > 1:
        raise YawRuntimeError("INVALID_INPUT", f"Unsupported source URI scheme: {parsed.scheme!r}")
    src_path = Path(source).resolve()
    if not src_path.is_file():
        raise YawRuntimeError("INVALID_INPUT", f"Source file not found: {source}")
    try:
        rel_src = src_path.relative_to(cfg.workspace_root).as_posix()
    except ValueError:
        rel_src = src_path.name
    if src_path.stat().st_size > MAX_INGEST_BYTES:
        raise YawRuntimeError(
            "INVALID_INPUT",
            f"Source file {rel_src} exceeds maximum ingest size of {MAX_INGEST_BYTES} bytes.",
        )
    with src_path.open("rb") as fh:
        raw_bytes = fh.read(MAX_INGEST_BYTES + 1)
    if len(raw_bytes) > MAX_INGEST_BYTES:
        raise YawRuntimeError(
            "INVALID_INPUT",
            f"Source file {rel_src} exceeds maximum ingest size of {MAX_INGEST_BYTES} bytes.",
        )
    return raw_bytes, src_path.suffix.lower(), "", rel_src, src_path.stem


def convert_ingest_bytes(raw_bytes: bytes, suffix: str, content_type: str) -> tuple[str, str]:
    """Convert raw ingested bytes (PDF, HTML, or UTF-8 text) into `(title, body)`."""
    if suffix == ".pdf" or content_type == "application/pdf":
        if importlib.util.find_spec("pypdf") is None:
            raise YawRuntimeError(
                "INVALID_INPUT",
                "PDF ingestion requires optional 'pypdf' package; install pypdf or ingest Markdown/HTML/text.",
            )
        try:
            proc = subprocess.run(
                [sys.executable, "-c", _PYPDF_EXTRACT_SCRIPT],
                input=raw_bytes,
                capture_output=True,
                timeout=30,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise YawRuntimeError("INVALID_INPUT", "Timed out extracting PDF text.") from exc
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise YawRuntimeError("INVALID_INPUT", f"Failed to extract PDF text: {err or 'unknown error'}")
        body = proc.stdout.decode("utf-8", errors="replace").strip()
        if not body:
            raise YawRuntimeError("INVALID_INPUT", "PDF contained no extractable text.")
        return "", body

    try:
        decoded = normalize_lf(raw_bytes.decode("utf-8"))
    except UnicodeDecodeError as exc:
        raise YawRuntimeError("INVALID_INPUT", f"Source is not valid UTF-8 text: {exc}") from exc

    if suffix in (".html", ".htm") or content_type in ("text/html", "application/xhtml+xml"):
        parser = _HtmlToMarkdownParser()
        parser.feed(decoded)
        parser.close()
        title, body = parser.render()
        if not body:
            raise YawRuntimeError("INVALID_INPUT", "HTML source contained no extractable text.")
        return title, body

    lines = decoded.splitlines()
    extracted_title = ""
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("# "):
            extracted_title = stripped[2:].strip()
        break
    body = decoded.strip()
    if not body:
        raise YawRuntimeError("INVALID_INPUT", "Source file is empty.")
    return extracted_title, body


def cmd_ingest(args: argparse.Namespace, cfg: YawConfig) -> tuple[dict[str, Any], str]:
    """Execute `yaw ingest` writing a provenance-stamped raw Markdown note."""
    from yaw.wiki import validate_wiki_slug, write_raw_note

    source = require_non_empty_str(str(args.source), "source")
    raw_bytes, suffix, ctype, safe_src, default_stem = load_ingest_bytes(source, cfg)
    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    extracted_title, body_text = convert_ingest_bytes(raw_bytes, suffix, ctype)
    raw_slug = str(args.slug).strip() if args.slug is not None else _derive_ingest_slug(default_stem)
    slug = validate_wiki_slug(raw_slug)
    title = (
        require_non_empty_str(str(args.title), "title")
        if args.title is not None
        else (extracted_title or slug.replace("-", " ").replace("_", " ").title())
    )
    kind = require_non_empty_str(str(args.kind), "kind")
    raw_root = cfg.raw_root if cfg.raw_root is not None else (cfg.workspace_root / ".yaw" / "raw").resolve()
    raw_root.mkdir(parents=True, exist_ok=True)
    provenance_body = f"> Source: {safe_src}\n> SHA-256: {sha256_hex}\n\n{body_text}"
    target_path, changed = write_raw_note(raw_root, slug, title, provenance_body, kind=kind)
    watched = cfg.raw_root is not None
    payload = {
        "path": str(target_path),
        "slug": slug,
        "title": title,
        "kind": kind,
        "source": safe_src,
        "sha256": sha256_hex,
        "changed": changed,
        "watched": watched,
    }
    msg = f"Ingested {safe_src} -> {target_path} (sha256={sha256_hex[:12]})"
    if not watched:
        msg += f"\nWarning: paths.raw_root is not configured; {raw_root} is not watched by yaw daemon."
    return payload, msg
