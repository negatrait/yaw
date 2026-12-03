"""Native CocoIndex AST code import/symbol citation and Markdown relative-link graph extractor."""

from __future__ import annotations

import posixpath
import re
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from cocoindex.ops.code import CodeMatch, CodePattern, CodeSource, index_terms
from cocoindex.ops.text import detect_code_language

from yaw.core import advance_markdown_fence, is_raw_rel_path, is_wiki_rel_path
from yaw.retrieval import CodeEdgeFn

_DATA_SUFFIXES = (".json", ".toml", ".yaml", ".yml")
_MARKDOWN_SUFFIXES = (".md", ".markdown", ".mdx")
_PY_SUFFIXES = (".py", ".pyi")
_JS_TS_EXTS = (".ts", ".tsx", ".js", ".jsx", ".mts", ".cts", ".mjs", ".cjs")
_JS_INDEX_EXTS = (".ts", ".tsx", ".js", ".jsx")

_DECL_TITLE_RE = re.compile(
    r"^(?:"
    r"(?:async\s+)?def"
    r"|(?:export\s+(?:default\s+)?)?(?:declare\s+)?(?:abstract\s+|async\s+)?(?:function\*?|class|interface|type)"
    r"|(?:pub(?:\([^)]*\))?\s+)?(?:async\s+|unsafe\s+|const\s+)*(?:fn|struct|enum|trait)"
    r"|func(?:\s*\([^)]+\))?"
    r")\s+([A-Za-z_$][A-Za-z0-9_$]*)\b"
)
_IDENT_RE = re.compile(r"^[A-Za-z_$][A-Za-z0-9_$]*$")
_MD_LINK_RE = re.compile(r"(?<!!)\[[^\]]+\]\(([^)]+)\)")
_BACKTICK_RE = re.compile(r"`([^`\n]+)`")
_EXTERNAL_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
_GO_QUOTED_RE = re.compile(r'"([^"\n]+)"')
_RUST_BRACES_RE = re.compile(r"^(.*)::\{([^}]+)\}$")


def _build_js_ts_patterns(lang: str) -> tuple[tuple[str, CodePattern], ...]:
    pats: list[tuple[str, CodePattern]] = [
        ("js_from", CodePattern(r"import \X from \SRC", lang)),
        ("js_export", CodePattern(r"export \X from \SRC", lang)),
        ("js_side", CodePattern(r"import \SRC", lang)),
        ("js_req", CodePattern(r"require(\SRC)", lang)),
    ]
    if lang in {"typescript", "tsx"}:
        pats.extend(
            (
                ("ts_type", CodePattern(r"import type \X from \SRC", lang)),
                ("ts_export_type", CodePattern(r"export type \X from \SRC", lang)),
            )
        )
    return tuple(pats)


_LANG_IMPORT_PATTERNS: dict[str, tuple[tuple[str, CodePattern], ...]] = {
    "python": (
        ("py_from", CodePattern(r"from \MOD import \(NAMES*\)", "python")),
        ("py_import", CodePattern(r"import \(MODS*\)", "python")),
    ),
    **{lang: _build_js_ts_patterns(lang) for lang in ("javascript", "typescript", "tsx")},
    "rust": (
        ("rs_use", CodePattern(r"use \PATH;", "rust")),
        ("rs_mod", CodePattern(r"mod \NAME;", "rust")),
    ),
    "go": (("go_import", CodePattern(r"import \PKG", "go")),),
}


@dataclass(frozen=True, slots=True)
class _PathIndex:
    full_paths: dict[str, int]
    unique_stems: dict[str, int]
    unique_names: dict[str, int]
    py_modules: dict[str, int]
    go_pkg_dirs: dict[str, tuple[int, ...]]
    go_pkg_suffixes: dict[str, tuple[int, ...]]


def _is_ignored_rel(rel: str) -> bool:
    return is_wiki_rel_path(rel) or is_raw_rel_path(rel)


def _is_data_path(rel: str) -> bool:
    return rel.lower().endswith(_DATA_SUFFIXES)


def _is_markdown_rel(rel: str) -> bool:
    return rel.lower().endswith(_MARKDOWN_SUFFIXES)


def _extract_declared_symbol(title: str) -> str | None:
    if not (stripped := title.strip()):
        return None
    if (m := _DECL_TITLE_RE.match(stripped)) is None:
        return None
    name = str(m.group(1))
    if len(name) < 4 or name.startswith("_"):
        return None
    return name


def _load_selective_symbols(conn: sqlite3.Connection) -> dict[str, tuple[str, ...]]:
    sym_to_files: dict[str, set[str]] = {}
    for raw_rel, raw_title in conn.execute("SELECT DISTINCT rel_path, title FROM chunks"):
        if not raw_rel or not raw_title:
            continue
        rel = str(raw_rel).replace("\\", "/")
        if _is_ignored_rel(rel) or _is_data_path(rel):
            continue
        if (sym := _extract_declared_symbol(str(raw_title))) is not None:
            sym_to_files.setdefault(sym, set()).add(rel)
    return {sym: tuple(sorted(files)) for sym, files in sym_to_files.items() if 1 <= len(files) <= 2}


def _build_go_pkg_indexes(
    go_dirs_tmp: dict[str, list[int]],
) -> tuple[dict[str, tuple[int, ...]], dict[str, tuple[int, ...]]]:
    go_pkg_dirs = {k: tuple(sorted(set(v))) for k, v in go_dirs_tmp.items()}
    suffix_candidates: dict[str, list[tuple[int, ...]]] = {}
    for pkg_dir, docs in go_pkg_dirs.items():
        parts = pkg_dir.split("/")
        for idx in range(len(parts)):
            sfx = "/".join(parts[idx:])
            suffix_candidates.setdefault(sfx, []).append(docs)
    go_pkg_suffixes = {sfx: cands[0] for sfx, cands in suffix_candidates.items() if len(cands) == 1}
    return go_pkg_dirs, go_pkg_suffixes


def _record_lang_module(
    rel: str,
    base: str,
    doc_pos: int,
    py_modules: dict[str, int],
    go_dirs_tmp: dict[str, list[int]],
) -> None:
    if rel.endswith(_PY_SUFFIXES):
        if base in ("__init__.py", "__init__.pyi"):
            if pkg := posixpath.dirname(rel):
                py_modules[pkg.replace("/", ".")] = doc_pos
        else:
            py_modules[rel.rsplit(".", 1)[0].replace("/", ".")] = doc_pos
    elif rel.endswith(".go") and not rel.endswith("_test.go") and (pkg_dir := posixpath.dirname(rel)):
        go_dirs_tmp.setdefault(pkg_dir, []).append(doc_pos)


def _build_path_index(path_to_doc: Mapping[str, int]) -> _PathIndex:
    full_paths: dict[str, int] = {}
    stem_docs: dict[str, list[int]] = {}
    name_docs: dict[str, list[int]] = {}
    py_modules: dict[str, int] = {}
    go_dirs_tmp: dict[str, list[int]] = {}

    for raw_rel, doc_pos in path_to_doc.items():
        if _is_ignored_rel(raw_rel):
            continue
        rel = raw_rel.replace("\\", "/")
        full_paths[rel] = doc_pos
        if _is_data_path(rel):
            continue
        base = posixpath.basename(rel)
        stem = base.rsplit(".", 1)[0] if "." in base else base
        if stem and stem != "__init__":
            stem_docs.setdefault(stem, []).append(doc_pos)
            name_docs.setdefault(base, []).append(doc_pos)
        _record_lang_module(rel, base, doc_pos, py_modules, go_dirs_tmp)

    unique_stems = {k: v[0] for k, v in stem_docs.items() if len(v) == 1}
    unique_names = {k: v[0] for k, v in name_docs.items() if len(v) == 1}
    go_pkg_dirs, go_pkg_suffixes = _build_go_pkg_indexes(go_dirs_tmp)
    return _PathIndex(full_paths, unique_stems, unique_names, py_modules, go_pkg_dirs, go_pkg_suffixes)


def _valid_spans(chunk_spans: Sequence[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
    return [(int(u), int(sl), int(el)) for u, sl, el in chunk_spans if int(u) >= 0 and 1 <= int(sl) <= int(el)]


def _attribute_line(
    edges: dict[int, set[int]],
    spans: Sequence[tuple[int, int, int]],
    line_no: int,
    dsts: Sequence[int],
    doc_pos: int,
) -> None:
    filtered = [d for d in dsts if d >= 0 and d != doc_pos]
    if not filtered:
        return
    for u, sl, el in spans:
        if sl <= line_no <= el:
            edges.setdefault(u, set()).update(filtered)


def _parse_py_imported_names(raw_names: str) -> list[str]:
    cleaned = raw_names.strip().lstrip("(").rstrip(")")
    names: list[str] = []
    for part in cleaned.split(","):
        head = part.strip().split(" as ", 1)[0].strip()
        if head and head != "*" and _IDENT_RE.match(head):
            names.append(head)
    return names


def _resolve_py_relative_mod(rel_dir: str, mod_text: str) -> str | None:
    dots = len(mod_text) - len(mod_text.lstrip("."))
    base = rel_dir
    for _ in range(dots - 1):
        if not base:
            return None
        base = posixpath.dirname(base)
    rem = mod_text[dots:].replace(".", "/")
    if base and rem:
        return f"{base}/{rem}"
    return base or rem


def _resolve_py_from(match: CodeMatch, rel: str, pidx: _PathIndex) -> list[int]:
    mod_caps = match.captures.get("MOD")
    if mod_caps is None or not mod_caps:
        return []
    mod_text = mod_caps[0].text.strip()
    names_caps = match.captures.get("NAMES")
    names = _parse_py_imported_names(names_caps[0].text) if (names_caps is not None and names_caps) else []
    if mod_text.startswith("."):
        base_pkg = _resolve_py_relative_mod(posixpath.dirname(rel), mod_text)
        if base_pkg is None:
            return []
        cands = [f"{base_pkg}.py", f"{base_pkg}/__init__.py"] if base_pkg else []
        for nm in names:
            sub = f"{base_pkg}/{nm}" if base_pkg else nm
            cands.extend((f"{sub}.py", f"{sub}/__init__.py"))
        return [dst for cand in cands if (dst := pidx.full_paths.get(cand)) is not None]
    targets: list[int] = []
    if (dst := pidx.py_modules.get(mod_text)) is not None:
        targets.append(dst)
    targets.extend(dst for nm in names if (dst := pidx.py_modules.get(f"{mod_text}.{nm}")) is not None)
    return targets


def _resolve_py_import(match: CodeMatch, pidx: _PathIndex) -> list[int]:
    if match.kind != "import_statement":
        return []
    mods_caps = match.captures.get("MODS")
    if mods_caps is None or not mods_caps:
        return []
    targets: list[int] = []
    for part in mods_caps[0].text.split(","):
        mod_name = part.strip().split(" as ", 1)[0].strip()
        if mod_name and (dst := pidx.py_modules.get(mod_name)) is not None:
            targets.append(dst)
    return targets


def _resolve_js_spec(spec: str, rel: str, pidx: _PathIndex) -> list[int]:
    if not spec:
        return []
    if spec.startswith(("./", "../")) or spec in {".", ".."}:
        joined = posixpath.normpath(posixpath.join(posixpath.dirname(rel), spec))
        if joined.startswith(".."):
            return []
    else:
        joined = spec.lstrip("/")
    if joined == ".":
        cands = [f"index{ext}" for ext in _JS_INDEX_EXTS]
    else:
        cands = [joined]
        if joined.endswith((".js", ".jsx")):
            stem = joined.rsplit(".", 1)[0]
            cands.extend((f"{stem}.ts", f"{stem}.tsx"))
        cands.extend(f"{joined}{ext}" for ext in _JS_TS_EXTS)
        cands.extend(f"{joined}/index{ext}" for ext in _JS_INDEX_EXTS)
    for cand in cands:
        if (dst := pidx.full_paths.get(cand)) is not None:
            return [dst]
    return []


def _resolve_js_match(match: CodeMatch, rel: str, pidx: _PathIndex) -> list[int]:
    src_caps = match.captures.get("SRC")
    if src_caps is None or not src_caps:
        return []
    raw_src = src_caps[0].text.strip()
    if len(raw_src) < 2 or raw_src[0] != raw_src[-1] or raw_src[0] not in "\"'`":
        return []
    return _resolve_js_spec(raw_src[1:-1].strip(), rel, pidx)


def _expand_rust_use_paths(raw_path: str) -> list[str]:
    clean = raw_path.strip()
    if (brace := _RUST_BRACES_RE.match(clean)) is None:
        return [clean.split(" as ", 1)[0].strip()]
    prefix, inner = str(brace.group(1)).strip(), str(brace.group(2))
    out: list[str] = [prefix]
    for item in inner.split(","):
        leaf = item.strip().split(" as ", 1)[0].strip()
        if leaf and leaf != "*":
            out.append(f"{prefix}::{leaf}")
    return out


def _rust_module_candidates(rel: str, segs: Sequence[str]) -> list[str]:
    if not segs:
        return []
    if segs[0] == "crate":
        tail = "/".join(segs[1:])
        bases = [tail, f"src/{tail}"] if tail else []
    elif segs[0] == "self":
        cur = posixpath.dirname(rel)
        tail = "/".join(segs[1:])
        bases = [f"{cur}/{tail}" if cur else tail] if tail else []
    elif segs[0] == "super":
        up_dir = posixpath.dirname(posixpath.dirname(rel))
        tail = "/".join(segs[1:])
        bases = [f"{up_dir}/{tail}" if up_dir else tail] if tail else []
    else:
        tail = "/".join(segs)
        bases = [tail, f"src/{tail}"]
    cands: list[str] = []
    for base in bases:
        cands.extend((f"{base}.rs", f"{base}/mod.rs"))
    return cands


def _resolve_rust_match(tag: str, match: CodeMatch, rel: str, pidx: _PathIndex) -> list[int]:
    if tag == "rs_mod":
        caps = match.captures.get("NAME")
        if caps is None or not caps:
            return []
        mod_name = caps[0].text.strip()
        cur = posixpath.dirname(rel)
        base = f"{cur}/{mod_name}" if cur else mod_name
        for cand in (f"{base}.rs", f"{base}/mod.rs"):
            if (dst := pidx.full_paths.get(cand)) is not None:
                return [dst]
        return []
    caps = match.captures.get("PATH")
    if caps is None or not caps:
        return []
    targets: list[int] = []
    for path_expr in _expand_rust_use_paths(caps[0].text):
        segs = [s.strip() for s in path_expr.split("::") if s.strip() and s.strip() != "*"]
        for probe in (segs, segs[:-1]):
            for cand in _rust_module_candidates(rel, probe):
                if (dst := pidx.full_paths.get(cand)) is not None:
                    targets.append(dst)
                    break
    return targets


def _resolve_go_import_lines(match: CodeMatch, pidx: _PathIndex) -> list[tuple[int, list[int]]]:
    caps = match.captures.get("PKG")
    if caps is None or not caps:
        return []
    pkg_chunk = caps[0]
    base_line = int(pkg_chunk.start.line)
    hits: list[tuple[int, list[int]]] = []
    for offset, ln_text in enumerate(pkg_chunk.text.splitlines()):
        for m in _GO_QUOTED_RE.finditer(ln_text):
            pkg = str(m.group(1)).strip().strip("/")
            if not pkg:
                continue
            dsts = pidx.go_pkg_dirs.get(pkg)
            if dsts is None:
                parts = pkg.split("/")
                for idx in range(1, len(parts)):
                    if (dsts := pidx.go_pkg_suffixes.get("/".join(parts[idx:]))) is not None:
                        break
            if dsts is not None and dsts:
                hits.append((base_line + offset, list(dsts)))
    return hits


def _extract_code_import_edges(
    src: CodeSource,
    lang: str,
    rel: str,
    doc_pos: int,
    spans: Sequence[tuple[int, int, int]],
    pidx: _PathIndex,
    edges: dict[int, set[int]],
) -> None:
    for tag, pat in _LANG_IMPORT_PATTERNS.get(lang, ()):
        for match in pat.match_source(src):
            if tag == "go_import":
                for line_no, dsts in _resolve_go_import_lines(match, pidx):
                    _attribute_line(edges, spans, line_no, dsts, doc_pos)
                continue
            if not match.chunks:
                continue
            line_no = int(match.chunks[0].start.line)
            if tag == "py_from":
                dsts = _resolve_py_from(match, rel, pidx)
            elif tag == "py_import":
                dsts = _resolve_py_import(match, pidx)
            elif lang in {"javascript", "typescript", "tsx"}:
                dsts = _resolve_js_match(match, rel, pidx)
            else:
                dsts = _resolve_rust_match(tag, match, rel, pidx)
            if dsts:
                _attribute_line(edges, spans, line_no, dsts, doc_pos)


def _resolve_selective_sym(
    sym: str,
    rel: str,
    doc_pos: int,
    pidx: _PathIndex,
    selective_syms: Mapping[str, tuple[str, ...]],
) -> list[int]:
    if (files := selective_syms.get(sym)) is None:
        return []
    return [
        dst for t_rel in files if t_rel != rel and (dst := pidx.full_paths.get(t_rel)) is not None and dst != doc_pos
    ]


def _extract_code_symbol_edges(
    src: CodeSource,
    lang: str,
    rel: str,
    doc_pos: int,
    lines: Sequence[str],
    spans: Sequence[tuple[int, int, int]],
    pidx: _PathIndex,
    selective_syms: Mapping[str, tuple[str, ...]],
    edges: dict[int, set[int]],
) -> None:
    try:
        file_terms = index_terms(src, min_len=4)
    except ValueError:
        return
    hit_sym_targets = {
        term: dsts for term in file_terms if (dsts := _resolve_selective_sym(term, rel, doc_pos, pidx, selective_syms))
    }
    if not hit_sym_targets:
        return
    n_lines = len(lines)
    sym_keys = tuple(hit_sym_targets)
    for u, sl, el in spans:
        if el > n_lines:
            continue
        chunk_text = "\n".join(lines[sl - 1 : el])
        if not any(sym in chunk_text for sym in sym_keys):
            continue
        for term in index_terms(chunk_text, language=lang, min_len=4):
            if (dsts := hit_sym_targets.get(term)) is not None:
                edges.setdefault(u, set()).update(dsts)


def _resolve_md_link_target(raw_target: str, rel: str, pidx: _PathIndex) -> int | None:
    target = raw_target.strip()
    if not target or target.startswith("#") or _EXTERNAL_SCHEME_RE.match(target):
        return None
    target = target[1 : target.index(">")].strip() if target.startswith("<") and ">" in target else target.split()[0]
    target = target.split("#", 1)[0].split("?", 1)[0].strip()
    if not target or target.startswith("#") or _EXTERNAL_SCHEME_RE.match(target):
        return None
    joined = (
        posixpath.normpath(target.lstrip("/"))
        if target.startswith("/")
        else posixpath.normpath(posixpath.join(posixpath.dirname(rel), target))
    )
    if joined.startswith(".."):
        return None
    return pidx.full_paths.get(joined)


def _resolve_path_or_module(clean_path: str, rel: str, pidx: _PathIndex) -> int | None:
    if (dst := pidx.full_paths.get(clean_path)) is not None:
        return dst
    if "/" in clean_path and not clean_path.startswith("/"):
        joined = posixpath.normpath(posixpath.join(posixpath.dirname(rel), clean_path))
        if not joined.startswith("..") and (dst := pidx.full_paths.get(joined)) is not None:
            return dst
    if (dst := pidx.py_modules.get(clean_path)) is not None:
        return dst
    return pidx.unique_names.get(clean_path)


def _resolve_backtick_token(
    raw_token: str,
    rel: str,
    doc_pos: int,
    pidx: _PathIndex,
    selective_syms: Mapping[str, tuple[str, ...]],
) -> list[int]:
    token = raw_token.strip().split("(", 1)[0].strip()
    if not token or any(ch.isspace() for ch in token):
        return []
    clean_path = token.split("#", 1)[0].split(":", 1)[0].strip()
    if (dst := _resolve_path_or_module(clean_path, rel, pidx)) is not None:
        return [dst] if dst != doc_pos else []
    if dsts := _resolve_selective_sym(token, rel, doc_pos, pidx, selective_syms):
        return dsts
    if "." in token and (dsts := _resolve_selective_sym(token.rsplit(".", 1)[-1], rel, doc_pos, pidx, selective_syms)):
        return dsts
    if len(token) >= 4 and (dst := pidx.unique_stems.get(token)) is not None:
        return [dst] if dst != doc_pos else []
    return []


def _extract_markdown_edges(
    rel: str,
    doc_pos: int,
    lines: Sequence[str],
    spans: Sequence[tuple[int, int, int]],
    pidx: _PathIndex,
    selective_syms: Mapping[str, tuple[str, ...]],
) -> dict[int, set[int]]:
    edges: dict[int, set[int]] = {}
    fence: tuple[str, int] = ("", 0)
    for line_no, line in enumerate(lines, start=1):
        fence, is_delim = advance_markdown_fence(line, fence)
        if is_delim or fence[0]:
            continue
        prose_line = _BACKTICK_RE.sub(" ", line)
        dsts = [
            dst
            for m in _MD_LINK_RE.finditer(prose_line)
            if (dst := _resolve_md_link_target(str(m.group(1)), rel, pidx)) is not None
        ]
        for m in _BACKTICK_RE.finditer(line):
            dsts.extend(_resolve_backtick_token(str(m.group(1)), rel, doc_pos, pidx, selective_syms))
        if dsts:
            _attribute_line(edges, spans, line_no, dsts, doc_pos)
    return edges


def build_code_edge_extractor(conn: sqlite3.Connection) -> CodeEdgeFn:
    """Build a reusable AST code-citation and Markdown-link edge extractor backed by `chunks`."""
    selective_syms = _load_selective_symbols(conn)
    cached_map: Mapping[str, int] | None = None
    cached_index: _PathIndex | None = None

    def _extract(
        doc_pos: int,
        rel: str,
        lines: Sequence[str],
        chunk_spans: Sequence[tuple[int, int, int]],
        path_to_doc: Mapping[str, int],
    ) -> dict[int, set[int]]:
        nonlocal cached_map, cached_index
        norm_rel = rel.replace("\\", "/")
        if doc_pos < 0 or _is_ignored_rel(norm_rel) or _is_data_path(norm_rel) or not lines:
            return {}
        spans = _valid_spans(chunk_spans)
        if not spans:
            return {}
        if cached_index is None or path_to_doc is not cached_map:
            cached_map = path_to_doc
            cached_index = _build_path_index(path_to_doc)
        pidx = cached_index

        if _is_markdown_rel(norm_rel):
            return _extract_markdown_edges(norm_rel, doc_pos, lines, spans, pidx, selective_syms)

        lang = detect_code_language(filename=norm_rel)
        if lang is None or lang in {"markdown", "json", "toml", "yaml"}:
            return {}

        edges: dict[int, set[int]] = {}
        src = CodeSource("\n".join(lines), language=lang)
        _extract_code_import_edges(src, lang, norm_rel, doc_pos, spans, pidx, edges)
        _extract_code_symbol_edges(src, lang, norm_rel, doc_pos, lines, spans, pidx, selective_syms, edges)
        return edges

    return _extract
