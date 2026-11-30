"""Keff sentence splitting, hydration, Bonferroni MaxSim mass update, and candidate link extraction."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from yaw.core import format_doc_for_embedding

from .hydration import hydrate_passage
from .rabitq import normalize_embedding_batch, parametric_null_nats_vec, transform_vectors
from .slip import sanitize_slip_label
from .types import SENT_SPLIT_RE, CitationGraph, RetrievalIndex, SentenceRescorePlan


def _merge_short_sentences(pieces: Sequence[str]) -> list[str]:
    merged: list[str] = []
    carry = ""
    for piece in pieces:
        cur = f"{carry} {piece}".strip() if carry else piece
        if len(cur) < 20:
            if merged:
                merged[-1] = f"{merged[-1]} {cur}"
                carry = ""
            else:
                carry = cur
        else:
            merged.append(cur)
            carry = ""
    if carry:
        if merged:
            merged[-1] = f"{merged[-1]} {carry}"
        else:
            merged.append(carry)
    return merged


def split_chunk_sentences(raw_text: str) -> list[str]:
    """Split a chunk slice into title-trimmed sentences merged up to 32 segments."""
    txt = raw_text.strip()
    if not txt:
        return [" "]
    body = txt
    if "\n" in txt:
        head, rest = txt.split("\n", 1)
        if head.startswith("# ") and rest.strip():
            body = rest.strip()
    pieces = [s.strip() for s in SENT_SPLIT_RE.split(body) if s.strip()]
    merged = _merge_short_sentences(pieces)
    return [*merged[:31], " ".join(merged[31:])] if len(merged) > 32 else merged


def shannon_keff(post: NDArray[np.float32], cand: Sequence[int]) -> int:
    """Compute effective Shannon candidate pool size ceil(exp(H(p))) over `cand`."""
    if len(cand) <= 1:
        return len(cand)
    p_pool = post[list(cand)].astype(np.float64)
    s = float(p_pool.sum())
    if s <= 1e-12:
        return 1
    p_norm = p_pool / s
    h_p = -float(np.sum(np.where(p_norm > 1e-15, p_norm * np.log(np.maximum(p_norm, 1e-15)), 0.0)))
    return min(len(cand), max(1, int(math.ceil(math.exp(h_p)))))


def _resolve_opt_root(root: Path | str | None) -> Path | None:
    if root is None:
        return None
    return root if isinstance(root, Path) and root.is_absolute() else Path(root).resolve()


def resolve_roots(
    corpus_root: Path | str,
    wiki_root: Path | str | None,
    raw_root: Path | str | None = None,
) -> tuple[Path, Path | None, Path | None]:
    """Resolve `corpus_root` and optional `wiki_root`/`raw_root` to absolute `Path` instances."""
    c_root = corpus_root if isinstance(corpus_root, Path) and corpus_root.is_absolute() else Path(corpus_root).resolve()
    return c_root, _resolve_opt_root(wiki_root), _resolve_opt_root(raw_root)


def hydrate_keff_sentences(
    idx: RetrievalIndex,
    sub: Sequence[int],
    ptr_by_pos: dict[int, Any],
    corpus_root: Path | str,
    wiki_root: Path | str | None,
    embedding_task_mode: str,
    raw_root: Path | str | None = None,
) -> tuple[tuple[int, ...], tuple[str, ...]]:
    """Hydrate and format sentence slices for Keff candidates from disk."""
    c_root, w_root, r_root = resolve_roots(corpus_root, wiki_root, raw_root)
    file_cache: dict[str, tuple[Path, str, list[str]] | None] = {}
    formatted: list[str] = []
    offsets: list[int] = [0]
    for p in sub:
        ptr = ptr_by_pos[p]
        hp = hydrate_passage(
            ptr,
            c_root,
            score=1.0,
            prepend_title=False,
            file_cache=file_cache,
            path_cache=idx.resolved_path_cache,
            wiki_root=w_root,
            raw_root=r_root,
        )
        if not hp.stale_on_disk and hp.text.strip():
            doc_title = idx.doc_titles.get(ptr.rel_posix_path, ptr.title)
            sents = split_chunk_sentences(hp.text)
            formatted.extend(format_doc_for_embedding(s, title=doc_title, task_mode=embedding_task_mode) for s in sents)
        offsets.append(len(formatted))
    return tuple(offsets), tuple(formatted)


def validate_sentence_embeddings(
    raw_embeddings: NDArray[np.float32] | Sequence[Sequence[float]],
    expected_rows: int,
    dim: int,
    mean_vec: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Normalize and center sentence embeddings for Keff rescore evaluation."""
    raw_unit = normalize_embedding_batch(
        raw_embeddings,
        expected_rows=expected_rows,
        expected_dim=dim,
        label="Sentence embeddings",
    )
    return transform_vectors(raw_unit, mean_vec)


def apply_keff_rescore_mass(
    idx: RetrievalIndex,
    plan: SentenceRescorePlan,
    sentence_embeddings: NDArray[np.float32] | Sequence[Sequence[float]],
) -> NDArray[np.float32]:
    """Compute Bonferroni sentence MaxSim mass-conserving Hop-0 posterior vector over `plan`."""
    unit_sents = validate_sentence_embeddings(sentence_embeddings, len(plan.formatted_sentences), idx.dim, idx.mean_vec)
    n_sub = len(plan.sub)
    all_c = unit_sents @ plan.q_hat
    c_arr = np.zeros(n_sub, dtype=np.float64)
    log_lens = np.zeros(n_sub, dtype=np.float64)
    has_sent = np.zeros(n_sub, dtype=bool)
    for k in range(n_sub):
        s0, s1 = plan.sent_offsets[k], plan.sent_offsets[k + 1]
        if s1 > s0:
            has_sent[k] = True
            c_arr[k] = max(0.0, float(all_c[s0:s1].max()))
            log_lens[k] = math.log(float(s1 - s0))
    raw_n = parametric_null_nats_vec(c_arr, idx.d_eff)
    i_sent = np.maximum(0.0, raw_n - log_lens)
    delta_sent = np.where(has_sent, np.maximum(0.0, i_sent - plan.i_chunk), 0.0)

    sub_arr = np.asarray(plan.sub, dtype=np.intp)
    a0_sub = plan.a0[sub_arr].astype(np.float64)
    m_a0 = float(a0_sub.sum())
    if m_a0 > 1e-12:
        logits_s = np.log(np.maximum(a0_sub, 1e-30)) + delta_sent / plan.t_path
        ex_s = np.exp(logits_s - float(logits_s.max()))
        a0_sent = (ex_s / max(float(ex_s.sum()), 1e-12)) * m_a0
    else:
        a0_sent = a0_sub
    diff_part = np.maximum(0.0, plan.post[sub_arr].astype(np.float64) - 0.5 * a0_sub)
    post_s = plan.post.copy()
    post_s[sub_arr] = (diff_part + 0.5 * a0_sent).astype(np.float32)
    return post_s


def _collect_cite_links(
    cg: CitationGraph,
    cand_pos: Sequence[int],
    pos_to_cid: Mapping[int, int],
    pos_to_doc: Mapping[int, int],
) -> list[tuple[Literal["cite", "pmi"], int, int, str]]:
    doc_best_pos: dict[int, int] = {}
    for p in cand_pos:
        doc_best_pos.setdefault(pos_to_doc[p], p)
    seen_cites: set[tuple[int, int]] = set()
    cite_links: list[tuple[Literal["cite", "pmi"], int, int, str]] = []
    for u in cand_pos:
        src_doc = pos_to_doc[u]
        src_cid = pos_to_cid[u]
        for di in cg.fx[int(cg.fi[u]) : int(cg.fi[u + 1])].tolist():
            v = doc_best_pos.get(di)
            if di == src_doc or v is None or v == u:
                continue
            dst_cid = pos_to_cid[v]
            if (src_cid, dst_cid) not in seen_cites:
                seen_cites.add((src_cid, dst_cid))
                cite_links.append(("cite", src_cid, dst_cid, ""))
    return cite_links


def find_rarest_pmi_link(
    cg: CitationGraph,
    cand_pos: Sequence[int],
    pos_to_cid: Mapping[int, int],
    pos_to_doc: Mapping[int, int],
) -> tuple[Literal["cite", "pmi"], int, int, str] | None:
    """Find the globally rarest cross-document PMI link among `cand_pos`."""
    if not cg.pmi_terms or cg.cpmi_indices.size == 0:
        return None
    terms_by_rank = [
        set(cg.cpmi_indices[int(cg.cpmi_indptr[u]) : int(cg.cpmi_indptr[u + 1])].tolist()) for u in cand_pos
    ]
    best_key: tuple[int, str, int, int] | None = None
    best_link: tuple[Literal["cite", "pmi"], int, int, str] | None = None
    for rank_u, u in enumerate(cand_pos):
        terms_u = terms_by_rank[rank_u]
        if not terms_u:
            continue
        doc_u = pos_to_doc[u]
        for rank_v in range(rank_u + 1, len(cand_pos)):
            v = cand_pos[rank_v]
            if pos_to_doc[v] == doc_u:
                continue
            for eid in terms_u & terms_by_rank[rank_v]:
                clean_term = sanitize_slip_label(cg.pmi_terms[eid])
                if not clean_term:
                    continue
                cand_key = (int(cg.pmi_indptr[eid + 1] - cg.pmi_indptr[eid]), clean_term, rank_u, rank_v)
                if best_key is None or cand_key < best_key:
                    best_key = cand_key
                    best_link = ("pmi", pos_to_cid[u], pos_to_cid[v], clean_term)
    return best_link


def extract_candidate_links(
    idx: RetrievalIndex,
    top_k_pos: Sequence[int],
    next_pos: Sequence[int],
) -> tuple[tuple[Literal["cite", "pmi"], int, int, str], ...]:
    """Extract cross-document citation and rarest PMI links across top-k and next candidates."""
    cand_pos = [*top_k_pos, *next_pos]
    if len(cand_pos) < 2 or idx.citation_graph is None:
        return ()
    pos_to_cid = {p: int(idx.chunk_ids[p]) for p in cand_pos}
    pos_to_doc = {p: int(idx.path_idx[p]) for p in cand_pos}
    links = _collect_cite_links(idx.citation_graph, cand_pos, pos_to_cid, pos_to_doc)
    if (pmi_link := find_rarest_pmi_link(idx.citation_graph, cand_pos, pos_to_cid, pos_to_doc)) is not None:
        links.append(pmi_link)
    return tuple(links)
