"""FTS5 unicode61 query primitives, POSIX glob eligibility mask, diacritic folding, and vocab DF lookup."""

from __future__ import annotations

import operator
import re
import sqlite3
import unicodedata
from collections import OrderedDict
from collections.abc import Collection, Sequence

import numpy as np
from numpy.typing import NDArray

from yaw.retrieval.db import iter_sql_in_batches
from yaw.retrieval.types import CACHE_LOCK, CACHE_MAX_ENTRIES, RetrievalIndex, trim_fifo_cache

EMPTY_I32: NDArray[np.int32] = np.zeros(0, dtype=np.int32)
_ASCII_NORM_TRANS = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"})
_ITEM0 = operator.itemgetter(0)
_U61_FOLD_TABLE = str.maketrans(
    {
        cp: "".join(c for c in unicodedata.normalize("NFD", chr(cp)) if unicodedata.category(c) != "Mn")
        for cp in range(0x00C0, 0x0250)
    }
)


def _glob_char_class(seg: str, start: int) -> tuple[str, int]:
    j = start + 1
    n = len(seg)
    if j < n and seg[j] in ("!", "^"):
        j += 1
    if j < n and seg[j] == "]":
        j += 1
    end = seg.find("]", j)
    if end == -1:
        return r"\[", start + 1
    inner = seg[start + 1 : end]
    if inner.startswith("!"):
        inner = "^" + inner[1:]
    return f"(?!/)[{inner}]", end + 1


def _glob_seg_to_regex(seg: str) -> str:
    out: list[str] = []
    i = 0
    n = len(seg)
    while i < n:
        ch = seg[i]
        if ch == "*":
            out.append("[^/]*")
            i += 1
        elif ch == "?":
            out.append("[^/]")
            i += 1
        elif ch == "[":
            cls, i = _glob_char_class(seg, i)
            out.append(cls)
        else:
            out.append(re.escape(ch))
            i += 1
    return "".join(out)


def _compile_posix_glob(pattern: str) -> re.Pattern[str]:
    segs: list[str] = []
    for s in pattern.replace("\\", "/").split("/"):
        if not (s == "**" and segs and segs[-1] == "**"):
            segs.append(s)
    if segs == ["**"]:
        return re.compile(r"^.*$")
    parts: list[str] = ["^"]
    n_segs = len(segs)
    for idx_s, seg in enumerate(segs):
        if seg == "**":
            if idx_s == 0:
                parts.append("(?:.*/)?")
            elif idx_s == n_segs - 1:
                parts.append("/.*")
            else:
                parts.append("/(?:.*/)?")
        else:
            if idx_s > 0 and segs[idx_s - 1] != "**":
                parts.append("/")
            parts.append(_glob_seg_to_regex(seg))
    parts.append("$")
    return re.compile("".join(parts))


def eligible_mask(
    idx: RetrievalIndex,
    *,
    path_glob: str | None = None,
    masked_rel_paths: Collection[str] | None = None,
) -> NDArray[np.bool_]:
    """Compute boolean chunk mask applying path glob and masked relative paths."""
    if path_glob is None and not bool(masked_rel_paths):
        return np.ones(idx.size, dtype=bool)
    masked_set = {p.replace("\\", "/") for p in masked_rel_paths} if masked_rel_paths is not None else set()
    glob_re = _compile_posix_glob(path_glob) if path_glob is not None else None
    allowed_paths = np.array(
        [(p not in masked_set) and (glob_re is None or glob_re.match(p) is not None) for p in idx.distinct_paths],
        dtype=bool,
    )
    return allowed_paths[idx.path_idx]


def fts_quote(term: str) -> str:
    """Quote a literal token or phrase safely for FTS5 MATCH queries."""
    return '"' + term.replace('"', '""') + '"'


def match_postings(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    eligible: NDArray[np.bool_],
    expr: str,
    *,
    row_limit: int | None = None,
    all_eligible: bool | None = None,
) -> tuple[NDArray[np.int32], bool]:
    """Execute one FTS5 MATCH query and map matching rowids to sorted int32 eligible positions."""
    if not expr:
        return EMPTY_I32, False
    sql = "SELECT rowid FROM chunk_fts WHERE chunk_fts MATCH ?"
    rows = conn.execute(
        sql if row_limit is None else f"{sql} LIMIT ?", (expr,) if row_limit is None else (expr, row_limit)
    ).fetchall()
    if row_limit is not None and len(rows) >= row_limit:
        return EMPTY_I32, True
    cids = idx.chunk_ids
    if not rows or cids.size == 0:
        return EMPTY_I32, False
    is_all = bool(eligible.all()) if all_eligible is None else all_eligible
    if len(rows) == 1:
        pos = idx.pos_of(rows[0][0])
        if pos is not None and (is_all or bool(eligible[pos])):
            return np.array([pos], dtype=np.int32), False
        return EMPTY_I32, False
    rids = np.fromiter(map(_ITEM0, rows), dtype=np.int64, count=len(rows))
    pos_arr = cids.searchsorted(rids)
    in_bounds = pos_arr < cids.size
    if not bool(in_bounds.all()):
        pos_arr = pos_arr[in_bounds]
        rids = rids[in_bounds]
    matched = pos_arr[cids[pos_arr] == rids].astype(np.int32, copy=False)
    if not is_all:
        matched = matched[eligible[matched]]
    if matched.size > 1 and not bool(np.all(matched[:-1] < matched[1:])):
        matched = np.unique(matched)
    return matched, False


def _filter_cached_postings(
    cached: NDArray[np.int32], eligible: NDArray[np.bool_], is_all: bool, row_limit: int | None
) -> tuple[NDArray[np.int32], bool]:
    hits = cached if is_all else cached[eligible[cached]]
    if row_limit is not None and hits.size >= row_limit:
        return EMPTY_I32, True
    return hits, False


def lru_match_postings(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    eligible: NDArray[np.bool_],
    expr: str,
    cache: OrderedDict[str, NDArray[np.int32]],
    *,
    row_limit: int | None = None,
    all_eligible: bool | None = None,
) -> tuple[NDArray[np.int32], bool]:
    """LRU-cached wrapper over `match_postings` for unfiltered FTS5 expressions."""
    is_all = bool(eligible.all()) if all_eligible is None else all_eligible
    with CACHE_LOCK:
        cached = cache.get(expr)
        if cached is not None:
            cache.move_to_end(expr)
    if cached is not None:
        return _filter_cached_postings(cached, eligible, is_all, row_limit)
    cache_all = row_limit is None and not is_all
    out, truncated = match_postings(conn, idx, eligible, expr, row_limit=row_limit, all_eligible=is_all or cache_all)
    if (is_all or cache_all) and not truncated:
        with CACHE_LOCK:
            cache[expr] = out
            cache.move_to_end(expr)
            while len(cache) > CACHE_MAX_ENTRIES:
                cache.popitem(last=False)
        if cache_all:
            return out[eligible[out]], False
    return out, truncated


def lookup_u61_postings(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    eligible: NDArray[np.bool_],
    term: str,
    *,
    is_cjk: bool = False,
    prefix: bool = False,
    postings_cache: dict[tuple[str, bool, bool], NDArray[np.int32]],
    row_limit: int | None = None,
    oversized_keys: set[tuple[str, bool, bool]],
    all_eligible: bool,
    lru_cache: OrderedDict[str, NDArray[np.int32]] | None = None,
) -> NDArray[np.int32]:
    """Cached unicode61 FTS5 postings lookup supporting CJK bigrams and prefix stems."""
    if not term:
        return EMPTY_I32
    cache_key = (term, is_cjk, prefix)
    if (cached := postings_cache.get(cache_key)) is not None:
        return cached
    if row_limit is not None and cache_key in oversized_keys:
        return EMPTY_I32

    if prefix or (is_cjk and len(term) == 1):
        expr = f"{fts_quote(term)}*"
    elif is_cjk and len(term) >= 3:
        expr = fts_quote(" ".join(term[i : i + 2] for i in range(len(term) - 1)))
    else:
        expr = fts_quote(term)

    if lru_cache is not None:
        out, truncated = lru_match_postings(
            conn, idx, eligible, expr, lru_cache, row_limit=row_limit, all_eligible=all_eligible
        )
    else:
        out, truncated = match_postings(conn, idx, eligible, expr, row_limit=row_limit, all_eligible=all_eligible)
    if truncated:
        oversized_keys.add(cache_key)
        return EMPTY_I32
    postings_cache[cache_key] = out
    return out


def u61_vocab_key(w: str) -> str:
    """Fold Latin-1/Extended-A diacritics (U+00C0..U+024F) to match FTS5 unicode61 remove_diacritics=1."""
    return w if w.isascii() else w.translate(_U61_FOLD_TABLE)


def fetch_vocab_docs(conn: sqlite3.Connection, terms: Sequence[str], target: dict[str, int]) -> None:
    """Populate `target` with `chunk_vocab` document counts for any uncached `terms`."""
    if not terms:
        return
    with CACHE_LOCK:
        missing = list(dict.fromkeys(t for t in terms if t not in target))
    if not missing:
        return
    fetched: dict[str, int] = {}
    for batch_t, ph in iter_sql_in_batches(missing):
        for term_s, doc_cnt in conn.execute(
            f"SELECT term, doc FROM main.chunk_vocab WHERE term IN ({ph})",
            batch_t,
        ).fetchall():
            fetched[str(term_s)] = int(doc_cnt)
    with CACHE_LOCK:
        preloaded = len(target) > CACHE_MAX_ENTRIES
        for k in missing:
            target.setdefault(k, fetched.get(k, 0))
        if not preloaded:
            trim_fifo_cache(target)


def umlaut_primary_variants(tok: str) -> list[str]:
    """Return `[tok]` plus ASCII-folded umlaut/sharp-s variant when different."""
    variants = [tok]
    folded = tok.translate(_ASCII_NORM_TRANS)
    if folded != tok:
        variants.append(folded)
    return variants


def umlaut_reverse_variant(tok: str) -> str | None:
    """Reverse-fold `ae`/`oe`/`ue` digraphs to `ä`/`ö`/`ü` when changed."""
    rev = tok.replace("ae", "ä").replace("oe", "ö").replace("ue", "ü")
    return rev if rev != tok else None
