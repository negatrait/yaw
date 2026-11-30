"""Multilingual unicode61 FTS5 lexical search, compound decompounding, and title matching."""

from __future__ import annotations

import math
import operator
import re
import sqlite3
import unicodedata
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from yaw.core import YawRuntimeError, is_strict_int

from .db import iter_sql_in_batches, snapshot_tx
from .graph import match_title_keys
from .types import CACHE_LOCK, CJK_RUN_RE, WORD_TOK_RE, RetrievalIndex, trim_fifo_cache

_EMPTY_I32: NDArray[np.int32] = np.zeros(0, dtype=np.int32)
_ASCII_NORM_TRANS = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"})
_ITEM0 = operator.itemgetter(0)
_U61_FOLD_TABLE = str.maketrans(
    {
        cp: "".join(c for c in unicodedata.normalize("NFD", chr(cp)) if unicodedata.category(c) != "Mn")
        for cp in range(0x00C0, 0x0250)
    }
)


@dataclass(slots=True)
class _AnchorCtx:
    conn: sqlite3.Connection
    idx: RetrievalIndex
    eligible: NDArray[np.bool_]
    n_eff: int
    all_eligible: bool
    max_df_filter: int | None
    word_row_limit: int | None
    vocab_doc_counts: dict[str, int] | None
    cache: dict[tuple[str, bool, bool], NDArray[np.int32]] = field(default_factory=dict)
    oversized: set[tuple[str, bool, bool]] = field(default_factory=set)
    anchors: dict[str, NDArray[np.int32]] = field(default_factory=dict)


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
        return _EMPTY_I32, False
    sql = "SELECT rowid FROM chunk_fts WHERE chunk_fts MATCH ?"
    rows = conn.execute(
        sql if row_limit is None else f"{sql} LIMIT ?", (expr,) if row_limit is None else (expr, row_limit)
    ).fetchall()
    if row_limit is not None and len(rows) >= row_limit:
        return _EMPTY_I32, True
    cids = idx.chunk_ids
    if not rows or cids.size == 0:
        return _EMPTY_I32, False
    is_all = bool(eligible.all()) if all_eligible is None else all_eligible
    if len(rows) == 1:
        pos = idx.pos_of(rows[0][0])
        if pos is not None and (is_all or bool(eligible[pos])):
            return np.array([pos], dtype=np.int32), False
        return _EMPTY_I32, False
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
) -> NDArray[np.int32]:
    """Cached unicode61 FTS5 postings lookup supporting CJK bigrams and prefix stems."""
    if not term:
        return _EMPTY_I32
    cache_key = (term, is_cjk, prefix)
    if (cached := postings_cache.get(cache_key)) is not None:
        return cached
    if row_limit is not None and cache_key in oversized_keys:
        return _EMPTY_I32

    if prefix or (is_cjk and len(term) == 1):
        expr = f"{fts_quote(term)}*"
    elif is_cjk and len(term) >= 3:
        expr = fts_quote(" ".join(term[i : i + 2] for i in range(len(term) - 1)))
    else:
        expr = fts_quote(term)

    out, truncated = match_postings(conn, idx, eligible, expr, row_limit=row_limit, all_eligible=all_eligible)
    if truncated:
        oversized_keys.add(cache_key)
        return _EMPTY_I32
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
        for k in missing:
            target.setdefault(k, fetched.get(k, 0))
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


def _add_anchor(ctx: _AnchorCtx, label: str, postings: NDArray[np.int32]) -> None:
    if postings.size == 0:
        return
    if ctx.max_df_filter is not None and int(postings.size) > ctx.max_df_filter:
        return
    prev = ctx.anchors.get(label)
    ctx.anchors[label] = postings if prev is None else np.union1d(prev, postings)


def _lookup_anchor_term(
    ctx: _AnchorCtx,
    term: str,
    *,
    is_cjk: bool = False,
    prefix: bool = False,
    row_limit: int | None = None,
) -> NDArray[np.int32]:
    return lookup_u61_postings(
        ctx.conn,
        ctx.idx,
        ctx.eligible,
        term,
        is_cjk=is_cjk,
        prefix=prefix,
        postings_cache=ctx.cache,
        row_limit=row_limit,
        oversized_keys=ctx.oversized,
        all_eligible=ctx.all_eligible,
    )


def _ub_word_variant(ctx: _AnchorCtx, w: str) -> int:
    pkey = (w, False, False)
    if (cached := ctx.cache.get(pkey)) is not None:
        return int(cached.size)
    if ctx.word_row_limit is not None and pkey in ctx.oversized:
        return ctx.max_df_filter + 1 if ctx.max_df_filter is not None else ctx.n_eff
    if ctx.vocab_doc_counts is None or not w.isalnum():
        return ctx.n_eff
    vk = u61_vocab_key(w)
    with CACHE_LOCK:
        return ctx.vocab_doc_counts.get(vk, 0)


def _vocab_prunes_variant(ctx: _AnchorCtx, w: str) -> bool:
    if ctx.vocab_doc_counts is None or not w.isalnum():
        return False
    pkey = (w, False, False)
    if pkey in ctx.cache:
        return False
    ub_v = _ub_word_variant(ctx, w)
    if ub_v == 0:
        return True
    if ctx.max_df_filter is not None and ctx.n_eff == ctx.idx.size and ub_v > ctx.max_df_filter:
        ctx.oversized.add(pkey)
        return True
    return False


def _prefix_df(pref_terms: list[tuple[str, int]], prefix: str) -> int:
    total = 0
    for t, d in pref_terms:
        if t.startswith(prefix):
            total += d
    return total


def _find_best_stem_anchor(
    ctx: _AnchorCtx,
    w: str,
    pref_terms: list[tuple[str, int]],
    min_stem_df: int,
) -> tuple[str, NDArray[np.int32]] | None:
    for cut in range(len(w) - 1, 3, -1):
        if _prefix_df(pref_terms, u61_vocab_key(w[:cut])) < min_stem_df:
            continue
        s_pts = _lookup_anchor_term(ctx, w[:cut], prefix=True, row_limit=ctx.word_row_limit)
        if int(s_pts.size) >= min_stem_df and (ctx.max_df_filter is None or int(s_pts.size) <= ctx.max_df_filter):
            return f"stem:{w[:cut]}", s_pts
    return None


def _find_best_decomp_split(
    ctx: _AnchorCtx,
    w: str,
    pref_terms: list[tuple[str, int]],
    min_split_df: int,
) -> tuple[float, str, NDArray[np.int32], str, NDArray[np.int32]] | None:
    best_split: tuple[float, str, NDArray[np.int32], str, NDArray[np.int32]] | None = None
    for a in range(4, len(w) - 3):
        if _prefix_df(pref_terms, u61_vocab_key(w[:a])) < min_split_df:
            continue
        rk = u61_vocab_key(w[a:])
        r_cnt_row = ctx.conn.execute(
            "SELECT COALESCE(SUM(doc), 0) FROM main.chunk_vocab WHERE term >= ? AND term < ?",
            (rk, rk + "\U0010ffff"),
        ).fetchone()
        if (int(r_cnt_row[0]) if r_cnt_row is not None else 0) < min_split_df:
            continue
        left_pts = _lookup_anchor_term(ctx, w[:a], prefix=True, row_limit=ctx.word_row_limit)
        if int(left_pts.size) < min_split_df or (
            ctx.max_df_filter is not None and int(left_pts.size) > ctx.max_df_filter
        ):
            continue
        right_pts = _lookup_anchor_term(ctx, w[a:], prefix=True, row_limit=ctx.word_row_limit)
        if int(right_pts.size) < min_split_df or (
            ctx.max_df_filter is not None and int(right_pts.size) > ctx.max_df_filter
        ):
            continue
        score = math.sqrt(float(left_pts.size) * float(right_pts.size))
        if best_split is None or score > best_split[0]:
            best_split = (score, w[:a], left_pts, w[a:], right_pts)
    return best_split


def _decomp_word(ctx: _AnchorCtx, w: str, pts: NDArray[np.int32]) -> None:
    if len(w) < 6 or int(pts.size) >= 2:
        return
    full_df = int(pts.size)
    if (ctx.max_df_filter is not None and full_df > ctx.max_df_filter) or not w.isalnum():
        return
    pref4 = u61_vocab_key(w[:4])
    pref_rows = ctx.conn.execute(
        "SELECT term, doc FROM main.chunk_vocab WHERE term >= ? AND term < ?",
        (pref4, pref4 + "\U0010ffff"),
    ).fetchall()
    pref_terms = [(str(r[0]), int(r[1])) for r in pref_rows]
    if not pref_terms:
        return

    min_stem_df = 1 if full_df == 0 else max(2, 2 * full_df)
    if (best_stem := _find_best_stem_anchor(ctx, w, pref_terms, min_stem_df)) is not None:
        _add_anchor(ctx, best_stem[0], best_stem[1])

    if len(w) >= 8:
        min_split_df = max(full_df + 1, 1)
        if (best_split := _find_best_decomp_split(ctx, w, pref_terms, min_split_df)) is not None:
            _add_anchor(ctx, f"decomp:{best_split[1]}", best_split[2])
            _add_anchor(ctx, f"decomp:{best_split[3]}", best_split[4])


def _process_one_word_anchors(ctx: _AnchorCtx, raw_w: str, word_postings: dict[str, NDArray[np.int32]]) -> None:
    cands = umlaut_primary_variants(raw_w)
    n_prim = len(cands)
    if (rev := umlaut_reverse_variant(raw_w)) is not None:
        cands.append(rev)
    decomp_candidates: list[tuple[str, NDArray[np.int32]]] = []
    for idx_v, w in enumerate(cands):
        is_rev = idx_v >= n_prim
        if is_rev and (prev_wp := word_postings.get(raw_w)) is not None and prev_wp.size > 0:
            break
        pts = _EMPTY_I32 if _vocab_prunes_variant(ctx, w) else _lookup_anchor_term(ctx, w, row_limit=ctx.word_row_limit)
        if pts.size > 0:
            prev_wp = word_postings.get(raw_w)
            word_postings[raw_w] = pts if prev_wp is None else np.union1d(prev_wp, pts)
            _add_anchor(ctx, raw_w, pts)
        if (w, False, False) not in ctx.oversized:
            if is_rev and pts.size > 0:
                decomp_candidates = [(w, pts)]
            elif pts.size > 0 or len(w) >= 6:
                decomp_candidates.append((w, pts))

    for w, pts in decomp_candidates:
        _decomp_word(ctx, w, pts)


def _collect_word_anchors(ctx: _AnchorCtx, words: list[str]) -> dict[str, NDArray[np.int32]]:
    unique_words = list(dict.fromkeys(words))
    if ctx.vocab_doc_counts is not None and unique_words:
        probe_terms: list[str] = []
        for raw_w in unique_words:
            cand_vs = umlaut_primary_variants(raw_w)
            if (rev := umlaut_reverse_variant(raw_w)) is not None:
                cand_vs.append(rev)
            probe_terms.extend(
                u61_vocab_key(w)
                for w in cand_vs
                if (w, False, False) not in ctx.cache and (w, False, False) not in ctx.oversized and w.isalnum()
            )
        fetch_vocab_docs(ctx.conn, probe_terms, ctx.vocab_doc_counts)
    ordered_words = (
        sorted(
            unique_words,
            key=lambda rw: (min(_ub_word_variant(ctx, v) for v in umlaut_primary_variants(rw)), -len(rw), rw),
        )
        if ctx.vocab_doc_counts is not None
        else unique_words
    )
    word_postings: dict[str, NDArray[np.int32]] = {}
    for raw_w in ordered_words:
        _process_one_word_anchors(ctx, raw_w, word_postings)
    return word_postings


def _collect_word_bigram_pmi_anchors(
    ctx: _AnchorCtx,
    words: list[str],
    word_postings: dict[str, NDArray[np.int32]],
) -> None:
    if len(words) < 2:
        return
    n_eff = ctx.n_eff
    seen_pairs: set[tuple[str, str]] = set()
    for i in range(len(words) - 1):
        pair = (words[i], words[i + 1])
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        p1, p2 = word_postings.get(pair[0]), word_postings.get(pair[1])
        if p1 is None or p1.size == 0 or p2 is None or p2.size == 0:
            continue
        l1, l2 = int(p1.size), int(p2.size)
        if 2 * l1 > n_eff or 2 * l2 > n_eff:
            continue
        rhs = 2 * l1 * l2
        if ctx.max_df_filter is not None and rhs > n_eff * ctx.max_df_filter:
            continue
        inter_arr = np.intersect1d(p1, p2, assume_unique=True)
        inter = int(inter_arr.size)
        if inter == 0 or n_eff * inter < rhs:
            continue
        phrase = f"{pair[0]} {pair[1]}"
        p12 = _lookup_anchor_term(ctx, phrase, row_limit=ctx.word_row_limit) if len(phrase) >= 3 else inter_arr
        if p12.size > 0 and n_eff * int(p12.size) >= rhs:
            _add_anchor(ctx, f"pmi:{phrase}", p12)


def _collect_cjk_run_anchors(ctx: _AnchorCtx, run: str) -> None:
    if len(run) == 1:
        _add_anchor(ctx, run, _lookup_anchor_term(ctx, run, is_cjk=True))
        return
    bigrams: dict[str, NDArray[np.int32]] = {}
    for i in range(len(run) - 1):
        bg = run[i : i + 2]
        if (b_pts := _lookup_anchor_term(ctx, bg, is_cjk=True)).size > 0:
            bigrams[bg] = b_pts
            _add_anchor(ctx, bg, b_pts)
    if len(run) < 3:
        return
    for span_len in (3, 4):
        for i in range(len(run) - span_len + 1):
            sub = run[i : i + span_len]
            b_left, b_right = bigrams.get(sub[:2]), bigrams.get(sub[-2:])
            if (
                b_left is not None
                and b_left.size > 0
                and b_right is not None
                and b_right.size > 0
                and (s_pts := _lookup_anchor_term(ctx, sub, is_cjk=True)).size > 0
                and ctx.n_eff * int(s_pts.size) >= 2 * int(b_left.size) * int(b_right.size)
            ):
                _add_anchor(ctx, f"cjk_pmi:{sub}", s_pts)


def extract_multilingual_anchors(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    eligible: NDArray[np.bool_],
    query_text: str,
    *,
    max_df_filter: int | None = None,
    all_eligible: bool | None = None,
    n_eff: int | None = None,
) -> list[tuple[str, NDArray[np.int32]]]:
    """Extract multilingual anchors: unicode61 words, umlauts, decompounds, PMI bigrams, and CJK spans."""
    q_cf = query_text.casefold()
    n_eff_val = int(np.count_nonzero(eligible)) if n_eff is None else n_eff
    if n_eff_val == 0 or not q_cf.strip():
        return []

    is_all = (n_eff_val == idx.size) if all_eligible is None else all_eligible
    words = WORD_TOK_RE.findall(q_cf)
    ctx = _AnchorCtx(
        conn=conn,
        idx=idx,
        eligible=eligible,
        n_eff=n_eff_val,
        all_eligible=is_all,
        max_df_filter=max_df_filter,
        word_row_limit=max_df_filter + 1 if (max_df_filter is not None and is_all) else None,
        vocab_doc_counts=idx.vocab_doc_cache if (max_df_filter is not None and bool(words)) else None,
    )
    word_postings = _collect_word_anchors(ctx, words)
    _collect_word_bigram_pmi_anchors(ctx, words, word_postings)
    for run in CJK_RUN_RE.findall(q_cf):
        _collect_cjk_run_anchors(ctx, run)
    return sorted(ctx.anchors.items(), key=lambda kv: (int(kv[1].size), kv[0]))


def extract_title_references(
    text: str,
    idx: RetrievalIndex,
    conn: sqlite3.Connection,
    eligible: NDArray[np.bool_],
    n_eff: int,
    d_query: int,
    d_bridge: int,
    *,
    all_eligible: bool,
) -> list[tuple[str, tuple[int, ...], float, int]]:
    """Extract and IDF-score document title references matched in query text."""
    title_tbl = idx.title_by_first_word
    if not title_tbl or n_eff <= 0 or not text.strip():
        return []
    matched_keys = match_title_keys(text.casefold(), title_tbl)
    if not matched_keys:
        return []
    filtered: list[tuple[tuple[str, ...], tuple[int, ...]]] = []
    probe_terms: list[str] = []
    for tk in matched_keys:
        pos_tup = title_tbl[tk[0]][1][tk]
        cand_pos = pos_tup if all_eligible else tuple(v for v in pos_tup if bool(eligible[v]))
        if not cand_pos or len(cand_pos) > d_bridge:
            continue
        filtered.append((tk, cand_pos))
        probe_terms.extend(u61_vocab_key(w) for w in tk if CJK_RUN_RE.fullmatch(w) is None)
    if not filtered:
        return []
    fetch_vocab_docs(conn, probe_terms, idx.vocab_doc_cache)
    out: list[tuple[str, tuple[int, ...], float, int]] = []
    vcache = idx.vocab_doc_cache
    with CACHE_LOCK:
        for tk, cand_pos in filtered:
            df_title = len(cand_pos)
            word_ubs = [vcache.get(u61_vocab_key(w), n_eff) for w in tk if CJK_RUN_RE.fullmatch(w) is None]
            df_body_hat = max(df_title, min(word_ubs)) if word_ubs else df_title
            if df_body_hat > (d_bridge if len(tk) == 1 else d_query):
                continue
            mi_ref = math.log(max(1.0, (float(n_eff) + 1.0) / (float(min(df_body_hat, n_eff)) + 0.5)))
            out.append((" ".join(tk), cand_pos, mi_ref, df_title))
    out.sort(key=lambda item: (-item[2], item[3], item[0]))
    return out


def lexical_search(
    idx: RetrievalIndex,
    query_text: str,
    conn: sqlite3.Connection | None,
    *,
    top_k: int = 10,
    path_glob: str | None = None,
    masked_rel_paths: Collection[str] | None = None,
    max_df_filter: int | None = None,
) -> list[tuple[int, float]]:
    """Rank eligible chunks by pure RSJ IDF over multilingual unicode61 + PMI + decompounded anchors."""
    if not is_strict_int(top_k, min_value=1) or idx.size == 0 or not query_text.strip():
        return []
    if conn is None:
        raise YawRuntimeError("CONSISTENCY_ERROR", "lexical_search requires an active SQLite connection.")
    elig = eligible_mask(idx, path_glob=path_glob, masked_rel_paths=masked_rel_paths)
    all_elig = path_glob is None and not bool(masked_rel_paths)
    n_eff = idx.size if all_elig else int(np.count_nonzero(elig))
    if n_eff == 0:
        return []

    with snapshot_tx(conn, require_fts=True):
        anchors = extract_multilingual_anchors(
            conn,
            idx,
            elig,
            query_text,
            max_df_filter=max_df_filter,
            all_eligible=all_elig,
            n_eff=n_eff,
        )
    if not anchors:
        return []

    scores = np.zeros(idx.size, dtype=np.float64)
    for _, postings in anchors:
        df = int(postings.size)
        if df == 0:
            continue
        idf = math.log(1.0 + (n_eff - df + 0.5) / (df + 0.5))
        scores[postings] += idf

    nonzero = np.flatnonzero(scores)
    if nonzero.size == 0:
        return []
    order = nonzero[np.argsort(-scores[nonzero], kind="stable")][:top_k]
    return list(zip(idx.chunk_ids[order].tolist(), scores[order].tolist(), strict=True))
