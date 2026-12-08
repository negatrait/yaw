"""Multilingual unicode61 FTS5 lexical search, compound decompounding, and title matching."""

from __future__ import annotations

import math
import sqlite3
from bisect import bisect_left
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from yaw.core import YawRuntimeError, is_strict_int, require_strict_int
from yaw.retrieval.db import norm_entity_text, snapshot_tx
from yaw.retrieval.fts_query import (
    EMPTY_I32,
    eligible_mask,
    fetch_vocab_docs,
    fts_quote,
    lookup_u61_postings,
    lru_match_postings,
    u61_vocab_key,
    umlaut_primary_variants,
    umlaut_reverse_variant,
)
from yaw.retrieval.titles import match_title_keys
from yaw.retrieval.types import CACHE_LOCK, CJK_RUN_RE, WORD_TOK_RE, RetrievalIndex

_NEAR_WINDOW = 8
_NEAR_MAX_PAIRS = 6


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


def _add_anchor(ctx: _AnchorCtx, label: str, postings: NDArray[np.int32]) -> bool:
    if postings.size == 0:
        return False
    if ctx.max_df_filter is not None and int(postings.size) > ctx.max_df_filter:
        return False
    prev = ctx.anchors.get(label)
    ctx.anchors[label] = postings if prev is None else np.union1d(prev, postings)
    return True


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
        lru_cache=ctx.idx.anchor_postings_cache,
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


def _vocab_prefix_scan(idx: RetrievalIndex, prefix: str) -> list[tuple[str, int]]:
    terms = idx.vocab_terms
    docs = idx.vocab_docs
    i = bisect_left(terms, prefix)
    out: list[tuple[str, int]] = []
    while i < len(terms) and terms[i].startswith(prefix):
        out.append((terms[i], docs[i]))
        i += 1
    return out


def _vocab_prefix_sum(idx: RetrievalIndex, prefix: str) -> int:
    terms = idx.vocab_terms
    docs = idx.vocab_docs
    i = bisect_left(terms, prefix)
    total = 0
    while i < len(terms) and terms[i].startswith(prefix):
        total += docs[i]
        i += 1
    return total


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
        if ctx.idx.vocab_terms:
            r_cnt = _vocab_prefix_sum(ctx.idx, rk)
        else:
            r_cnt_row = ctx.conn.execute(
                "SELECT COALESCE(SUM(doc), 0) FROM main.chunk_vocab WHERE term >= ? AND term < ?",
                (rk, rk + "\U0010ffff"),
            ).fetchone()
            r_cnt = int(r_cnt_row[0]) if r_cnt_row is not None else 0
        if r_cnt < min_split_df:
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


def _decomp_word(ctx: _AnchorCtx, w: str, pts: NDArray[np.int32]) -> bool:
    if len(w) < 6 or int(pts.size) >= 2:
        return False
    full_df = int(pts.size)
    if (ctx.max_df_filter is not None and full_df > ctx.max_df_filter) or not w.isalnum():
        return False
    pref4 = u61_vocab_key(w[:4])
    if ctx.idx.vocab_terms:
        pref_terms = _vocab_prefix_scan(ctx.idx, pref4)
    else:
        pref_rows = ctx.conn.execute(
            "SELECT term, doc FROM main.chunk_vocab WHERE term >= ? AND term < ?",
            (pref4, pref4 + "\U0010ffff"),
        ).fetchall()
        pref_terms = [(str(r[0]), int(r[1])) for r in pref_rows]
    if not pref_terms:
        return False

    matched = False
    min_stem_df = 1 if full_df == 0 else max(2, 2 * full_df)
    if (best_stem := _find_best_stem_anchor(ctx, w, pref_terms, min_stem_df)) is not None:
        matched |= _add_anchor(ctx, best_stem[0], best_stem[1])

    if len(w) >= 8:
        min_split_df = max(full_df + 1, 1)
        if (best_split := _find_best_decomp_split(ctx, w, pref_terms, min_split_df)) is not None:
            matched |= _add_anchor(ctx, f"decomp:{best_split[1]}", best_split[2])
            matched |= _add_anchor(ctx, f"decomp:{best_split[3]}", best_split[4])
    return matched


def _match_word_variants(
    ctx: _AnchorCtx,
    raw_w: str,
    cands: list[str],
    n_prim: int,
    word_postings: dict[str, NDArray[np.int32]],
) -> list[tuple[str, NDArray[np.int32]]]:
    decomp_candidates: list[tuple[str, NDArray[np.int32]]] = []
    for idx_v, w in enumerate(cands):
        is_rev = idx_v >= n_prim
        if is_rev and (prev_wp := word_postings.get(raw_w)) is not None and prev_wp.size > 0:
            break
        pts = EMPTY_I32 if _vocab_prunes_variant(ctx, w) else _lookup_anchor_term(ctx, w, row_limit=ctx.word_row_limit)
        if pts.size > 0:
            prev_wp = word_postings.get(raw_w)
            word_postings[raw_w] = pts if prev_wp is None else np.union1d(prev_wp, pts)
            _add_anchor(ctx, raw_w, pts)
        if (w, False, False) not in ctx.oversized:
            if is_rev and pts.size > 0:
                decomp_candidates = [(w, pts)]
            elif pts.size > 0 or len(w) >= 6:
                decomp_candidates.append((w, pts))
    return decomp_candidates


def _process_one_word_anchors(ctx: _AnchorCtx, raw_w: str, word_postings: dict[str, NDArray[np.int32]]) -> bool:
    cands = umlaut_primary_variants(raw_w)
    n_prim = len(cands)
    if (rev := umlaut_reverse_variant(raw_w)) is not None:
        cands.append(rev)
    decomp_candidates = _match_word_variants(ctx, raw_w, cands, n_prim, word_postings)
    decomp_matched = False
    for w, pts in decomp_candidates:
        decomp_matched |= _decomp_word(ctx, w, pts)
    if len(raw_w) < 2 or not any(ch.isalnum() for ch in raw_w):
        return False
    wp = word_postings.get(raw_w)
    if (wp is not None and wp.size > 0) or decomp_matched:
        return False
    return not any((v, False, False) in ctx.oversized for v in cands)


def _append_ordered_absent_words(
    unique_words: list[str],
    absent_set: set[str],
    absent_out: list[str] | None,
) -> None:
    if absent_out is None or not absent_set:
        return
    seen_absent = set(absent_out)
    for raw_w in unique_words:
        if raw_w in absent_set and raw_w not in seen_absent:
            absent_out.append(raw_w)
            seen_absent.add(raw_w)


def _collect_word_anchors(
    ctx: _AnchorCtx, words: list[str], *, absent_out: list[str] | None = None
) -> dict[str, NDArray[np.int32]]:
    unique_words = list(dict.fromkeys(words))
    if ctx.vocab_doc_counts is not None and unique_words and not ctx.idx.vocab_terms:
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
    absent_set = {raw_w for raw_w in ordered_words if _process_one_word_anchors(ctx, raw_w, word_postings)}
    _append_ordered_absent_words(unique_words, absent_set, absent_out)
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
    absent_out: list[str] | None = None,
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
    word_postings = _collect_word_anchors(ctx, words, absent_out=absent_out)
    _collect_word_bigram_pmi_anchors(ctx, words, word_postings)
    for run in CJK_RUN_RE.findall(q_cf):
        _collect_cjk_run_anchors(ctx, run)
    return sorted(ctx.anchors.items(), key=lambda kv: (int(kv[1].size), kv[0]))


def _filter_matched_title_keys(
    matched_keys: list[tuple[str, ...]],
    title_tbl: dict[str, tuple[int, dict[tuple[str, ...], tuple[int, ...]]]],
    eligible: NDArray[np.bool_] | None,
    d_bridge: int,
    *,
    all_eligible: bool,
) -> tuple[list[tuple[tuple[str, ...], tuple[int, ...]]], list[str]]:
    """Filter matched title keys by eligibility and d_bridge, returning probe vocab keys."""
    filtered: list[tuple[tuple[str, ...], tuple[int, ...]]] = []
    probe_terms: list[str] = []
    for tk in matched_keys:
        pos_tup = title_tbl[tk[0]][1][tk]
        cand_pos = pos_tup if (all_eligible or eligible is None) else tuple(v for v in pos_tup if bool(eligible[v]))
        if not cand_pos or len(cand_pos) > d_bridge:
            continue
        filtered.append((tk, cand_pos))
        probe_terms.extend(u61_vocab_key(w) for w in tk if CJK_RUN_RE.fullmatch(w) is None)
    return filtered, probe_terms


def _match_and_filter_titles(
    text: str,
    idx: RetrievalIndex,
    eligible: NDArray[np.bool_] | None,
    n_eff: int,
    d_bridge: int,
    *,
    all_eligible: bool,
) -> tuple[list[tuple[tuple[str, ...], tuple[int, ...]]], list[str]]:
    title_tbl = idx.title_by_first_word
    if not title_tbl or n_eff <= 0 or not text.strip():
        return [], []
    matched_keys = match_title_keys(text.casefold(), title_tbl)
    if not matched_keys:
        return [], []
    return _filter_matched_title_keys(matched_keys, title_tbl, eligible, d_bridge, all_eligible=all_eligible)


def _score_title_candidates(
    filtered: list[tuple[tuple[str, ...], tuple[int, ...]]],
    vcache: dict[str, int],
    n_eff: int,
    d_query: int,
    d_bridge: int,
) -> list[tuple[str, tuple[int, ...], float, int]]:
    """Score filtered title candidates using cached body df upper bounds."""
    out: list[tuple[str, tuple[int, ...], float, int]] = []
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
    filtered, probe_terms = _match_and_filter_titles(text, idx, eligible, n_eff, d_bridge, all_eligible=all_eligible)
    if not filtered:
        return []
    if not idx.vocab_terms:
        fetch_vocab_docs(conn, probe_terms, idx.vocab_doc_cache)
    return _score_title_candidates(filtered, idx.vocab_doc_cache, n_eff, d_query, d_bridge)


def extract_verified_tref_titles(
    idx: RetrievalIndex,
    query_text: str,
    *,
    max_titles: int = 3,
) -> tuple[str, ...]:
    """Return deduplicated verified title-reference facets purely in RAM when `len(q_trefs) >= 2`."""
    max_t = require_strict_int(max_titles, "max_titles", min_value=1)
    n_eff = idx.size
    if n_eff <= 0 or not idx.title_by_first_word or not idx.vocab_terms or not query_text.strip():
        return ()
    d_b = max(4, math.ceil(math.sqrt(n_eff)))
    d_q = max(8, n_eff // 2)
    filtered, _ = _match_and_filter_titles(norm_entity_text(query_text), idx, None, n_eff, d_b, all_eligible=True)
    if not filtered:
        return ()
    q_trefs = _score_title_candidates(filtered, idx.vocab_doc_cache, n_eff, d_q, d_b)
    if len(q_trefs) < 2:
        return ()
    return tuple(dict.fromkeys(t[0] for t in q_trefs))[:max_t]


def extract_lexical_features(
    n_eff: int,
    q_anchors: Sequence[tuple[str, NDArray[np.int32]]],
    q_trefs: Sequence[tuple[str, tuple[int, ...], float, int]],
) -> tuple[tuple[NDArray[np.int32], float], ...]:
    """Convert FTS anchor and title-reference hits into `(sorted_positions, rsj_nats)` features."""
    num = float(n_eff) + 1.0
    features = [(pts, math.log(num / (float(pts.size) + 0.5))) for _, pts in q_anchors if pts.size > 0]
    features.extend(
        (np.unique(np.asarray(pt, dtype=np.int32)), math.log(num / (float(len(pt)) + 0.5)))
        for _, pt, _, _ in q_trefs
        if pt
    )
    return tuple(features)


def accumulate_lexical_nats(size: int, lex_features: Sequence[tuple[NDArray[np.int32], float]]) -> NDArray[np.float64]:
    """Sum per-feature RSJ nats into a dense vector of length `size`."""
    lex_n = np.zeros(size, dtype=np.float64)
    for pts, weight in lex_features:
        lex_n[pts] += weight
    return lex_n


def _shannon_idf(n_eff: int, df_val: int) -> float:
    if df_val <= 0:
        return 0.0
    return max(0.0, math.log((float(n_eff) + 1.0) / (float(df_val) + 0.5)))


def _extract_phrase_span_feats(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    elig: NDArray[np.bool_],
    all_elig: bool,
    n_eff: int,
    raw_toks: Sequence[str],
    df_map: dict[str, int],
    kept_post_sigs: set[tuple[int, bytes]],
) -> list[tuple[NDArray[np.int32], float]]:
    span_feats: list[tuple[NDArray[np.int32], float]] = []
    seen_phrases: set[tuple[str, str]] = set()
    for i in range(len(raw_toks) - 1):
        t1, t2 = raw_toks[i], raw_toks[i + 1]
        if (t1, t2) in seen_phrases:
            continue
        df1, df2 = df_map.get(t1, 0), df_map.get(t2, 0)
        if min(df1, df2) < 1:
            continue
        seen_phrases.add((t1, t2))
        pts, truncated = lru_match_postings(
            conn, idx, elig, fts_quote(f"{t1} {t2}"), idx.span_postings_cache, all_eligible=all_elig
        )
        if truncated or pts.size < 1:
            continue
        w_excess = max(
            0.0, _shannon_idf(n_eff, int(pts.size)) - max(_shannon_idf(n_eff, df1), _shannon_idf(n_eff, df2))
        )
        if w_excess > 0.0:
            kept_post_sigs.add((int(pts.size), pts.tobytes()))
            span_feats.append((pts, w_excess))
    return span_feats


def _extract_near_span_feats(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    elig: NDArray[np.bool_],
    all_elig: bool,
    n_eff: int,
    raw_toks: Sequence[str],
    df_map: dict[str, int],
    kept_post_sigs: set[tuple[int, bytes]],
) -> list[tuple[NDArray[np.int32], float]]:
    uniq_toks = [t for t in dict.fromkeys(raw_toks) if df_map.get(t, 0) >= 1]
    if len(uniq_toks) < 2:
        return []
    idfs = {t: _shannon_idf(n_eff, df_map[t]) for t in uniq_toks}
    pair_cands = [
        (idfs[uniq_toks[i]] + idfs[uniq_toks[j]], i, j, uniq_toks[i], uniq_toks[j])
        for i in range(len(uniq_toks))
        for j in range(i + 1, len(uniq_toks))
    ]
    pair_cands.sort(key=lambda item: (-item[0], item[1], item[2]))
    span_feats: list[tuple[NDArray[np.int32], float]] = []
    for _, _, _, t1, t2 in pair_cands[:_NEAR_MAX_PAIRS]:
        expr = f"NEAR({fts_quote(t1)} {fts_quote(t2)}, {_NEAR_WINDOW})"
        pts, truncated = lru_match_postings(conn, idx, elig, expr, idx.span_postings_cache, all_eligible=all_elig)
        if truncated or pts.size < 1:
            continue
        sig = (int(pts.size), pts.tobytes())
        if sig in kept_post_sigs:
            continue
        w_excess = max(
            0.0,
            _shannon_idf(n_eff, int(pts.size)) - max(_shannon_idf(n_eff, df_map[t1]), _shannon_idf(n_eff, df_map[t2])),
        )
        if w_excess > 0.0:
            kept_post_sigs.add(sig)
            span_feats.append((pts, w_excess))
    return span_feats


def _resolve_span_df_map(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    elig: NDArray[np.bool_],
    all_elig: bool,
    uniq_raw: Sequence[str],
) -> dict[str, int]:
    if not idx.vocab_terms:
        fetch_vocab_docs(conn, uniq_raw, idx.vocab_doc_cache)
    with CACHE_LOCK:
        df_map = {t: int(idx.vocab_doc_cache.get(t, 0)) for t in uniq_raw}
    if all_elig:
        return df_map
    return {
        t: (
            int(
                lru_match_postings(conn, idx, elig, fts_quote(t), idx.anchor_postings_cache, all_eligible=False)[0].size
            )
            if g_df >= 1
            else 0
        )
        for t, g_df in df_map.items()
    }


# Stage-I F1a conditional excess IDF weights multi-word proximity only by the information gain
# beyond the rarer constituent term (`max(0, idf(span) - max(idf(t1), idf(t2)))`). Span features
# feed Stage-I `lex_n` only and stay out of `D1` residual / `E1e` Boolean-lattice incidence so
# unigram/title coverage tracking is never double-counted by overlapping phrase/NEAR spans.
def extract_query_span_features(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    elig: NDArray[np.bool_],
    all_elig: bool,
    n_eff: int,
    q_eff: str,
    d_bridge: int,
) -> tuple[tuple[NDArray[np.int32], float], ...]:
    """Extract FTS5 adjacent 2-word phrase and `NEAR/8` span postings weighted by conditional excess IDF."""
    if n_eff <= 0 or not q_eff.strip():
        return ()
    raw_toks = [u61_vocab_key(tok.lower()) for tok in WORD_TOK_RE.findall(q_eff)]
    if len(raw_toks) < 2:
        return ()
    uniq_raw = list(dict.fromkeys(raw_toks))
    df_map = _resolve_span_df_map(conn, idx, elig, all_elig, uniq_raw)
    kept_post_sigs: set[tuple[int, bytes]] = set()
    span_feats = _extract_phrase_span_feats(conn, idx, elig, all_elig, n_eff, raw_toks, df_map, kept_post_sigs)
    span_feats.extend(_extract_near_span_feats(conn, idx, elig, all_elig, n_eff, raw_toks, df_map, kept_post_sigs))
    return tuple((pts, w_ex) for pts, w_ex in span_feats if 2 <= int(pts.size) <= d_bridge)


def collect_anchor_postings(
    q_anch: Sequence[tuple[str, NDArray[np.int32]]],
    q_trefs: Sequence[tuple[str, tuple[int, ...], float, int]],
) -> tuple[tuple[str, NDArray[np.int32]], ...]:
    """Combine FTS anchors and title-reference position arrays for candidate gap attribution."""
    out = [(lbl, pts) for lbl, pts in q_anch if pts.size > 0]
    for title_lbl, pt, _, _ in q_trefs:
        if pt:
            out.append((f"title:{title_lbl}", np.unique(np.asarray(pt, dtype=np.int32))))
    return tuple(out)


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
