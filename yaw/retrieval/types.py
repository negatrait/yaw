"""Frozen data contracts, regex constants, and index structures for read-only retrieval."""

from __future__ import annotations

import re
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from yaw.core import ChunkPointer

type CodeEdgeFn = Callable[
    [int, str, Sequence[str], Sequence[tuple[int, int, int]], Mapping[str, int]],
    Mapping[int, set[int]],
]

CACHE_LOCK = threading.Lock()
CACHE_MAX_ENTRIES = 4_096


def trim_fifo_cache(cache: dict[Any, Any], max_entries: int = CACHE_MAX_ENTRIES) -> None:
    """Evict oldest insertion-ordered keys from `cache` while size exceeds `max_entries`."""
    while len(cache) > max_entries:
        cache.pop(next(iter(cache)))


CJK_RANGE = r"\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff\uac00-\ud7af"
CJK_RUN_RE = re.compile(f"[{CJK_RANGE}]+")
WORD_TOK_RE = re.compile(rf"[^\W_{CJK_RANGE}]+(?:[+#._-][^\W_{CJK_RANGE}]+|[+]{{2}}|#)?")
WS_RUN_RE = re.compile(r"\s+")
POSS_RE = re.compile(r"(?<=[0-9a-zA-Z\u00c0-\u024f])['’]s\b")
SENT_SPLIT_RE = re.compile(r"(?:(?<=[.!?;:\n])\s+|(?<=[。！？；])\s*)")

TANGENT_COS_CLIP = 0.9999
TANGENT_RHO_CLIP = 0.999
RECALL_POOL_MIN = 50
IVF_MIN_CHUNKS = 4


def recall_pool_k(top_k: int | None = None) -> int:
    """Compute canonical MaxP/diffusion over-fetch pool size for `top_k` (`None` uses minimum floor)."""
    if top_k is None:
        return RECALL_POOL_MIN
    return max(int(top_k) * 4, RECALL_POOL_MIN)


@dataclass(frozen=True, slots=True)
class Rotator:
    """Lightweight deterministic orthogonal rotator for 1-bit SoA RaBitQ."""

    dim: int
    h64: NDArray[np.float32]
    signs: tuple[NDArray[np.float32], ...]
    perms: tuple[NDArray[np.intp], ...]
    tail_q: NDArray[np.float32] | None


@dataclass(frozen=True, slots=True)
class CitationGraph:
    """Compact int32 CSR title-reference and 1-bit PMI bipartite citation graph."""

    fi: NDArray[np.int32]
    fx: NDArray[np.int32]
    ri: NDArray[np.int32]
    rx: NDArray[np.int32]
    dc_indptr: NDArray[np.int32]
    dc_indices: NDArray[np.int32]
    pmi_indptr: NDArray[np.int32]
    pmi_indices: NDArray[np.int32]
    cpmi_indptr: NDArray[np.int32]
    cpmi_indices: NDArray[np.int32]
    pmi_terms: tuple[str, ...]
    prop_nouns: frozenset[str]
    doc_titles: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DiffusionOperators:
    """Static CSR citation/PMI diffusion operators and 16,384-bin Beta-tail LUT buffers."""

    d_own: sp.csr_array | None
    m_fwd_t: sp.csr_array | None
    r_rev: sp.csr_array | None
    d_id_t: sp.csr_array | None
    p2c: sp.csr_array | None
    c2p_t: sp.csr_array | None
    self_pmi: NDArray[np.float32] | None
    pmi_scale: NDArray[np.float32] | None
    inv_m: NDArray[np.float32]
    edge_f_rows: NDArray[np.int32] | None = None
    edge_f_cols: NDArray[np.int32] | None = None
    edge_c_ud: NDArray[np.float32] | None = None
    edge_inv_s_ud: NDArray[np.float32] | None = None
    edge_fwd_indptr: NDArray[np.int32] | None = None
    edge_t_order: NDArray[np.int32] | None = None
    edge_t_indptr: NDArray[np.int32] | None = None
    edge_t_indices: NDArray[np.int32] | None = None
    edge_beta_lut: NDArray[np.float64] | None = None
    edge_beta_lut_diff: NDArray[np.float64] | None = None
    edge_beta_scale: float = 0.0
    edge_beta_d_tan: float = 0.0
    edge_nd: int = 0


@dataclass(frozen=True, slots=True)
class ChunkColumns:
    """Compact columnar chunk metadata arrays retained without raw blobs or per-chunk strings."""

    chunk_ids: NDArray[np.int64]
    path_idx: NDArray[np.uint32]
    distinct_paths: tuple[str, ...]
    start_line: NDArray[np.int32]
    end_line: NDArray[np.int32]
    char_start: NDArray[np.int32]
    char_end: NDArray[np.int32]
    ast_island_start: NDArray[np.int32]
    ast_island_end: NDArray[np.int32]


@dataclass(frozen=True, slots=True)
class CoarseIvfIndex:
    """Coarse 4-bit IVF ANN index over centered-unit chunk embeddings."""

    index: Any
    n_chunks: int
    dim: int
    num_clusters: int
    default_nprobe: int
    default_k: int
    point_to_pos: NDArray[np.int32] | None = None


@dataclass(slots=True)
class RetrievalIndex:
    """Read-only M_EPIC4_KEFF retrieval index with columnar pointers, 1-bit SoA RaBitQ codes, and caches."""

    chunk_ids: NDArray[np.int64]
    path_idx: NDArray[np.uint32]
    distinct_paths: tuple[str, ...]
    start_line: NDArray[np.int32]
    end_line: NDArray[np.int32]
    char_start: NDArray[np.int32]
    char_end: NDArray[np.int32]
    ast_island_start: NDArray[np.int32]
    ast_island_end: NDArray[np.int32]
    dim: int
    mean_vec: NDArray[np.float32]
    d_eff: float
    codes: NDArray[np.uint8]
    ip_norm: NDArray[np.float32]
    rotator: Rotator | None
    doc_titles: dict[str, str]
    title_by_first_word: dict[str, tuple[int, dict[tuple[str, ...], tuple[int, ...]]]]
    citation_graph: CitationGraph | None
    diffusion_ops: DiffusionOperators | None
    sem_beta_lut: NDArray[np.float64] | None = None
    sem_beta_lut_diff: NDArray[np.float64] | None = None
    sem_beta_scale: float = 0.0
    ivf_index: CoarseIvfIndex | None = None
    vocab_doc_cache: dict[str, int] = field(default_factory=dict)
    resolved_path_cache: dict[tuple[Path, str], Path] = field(default_factory=dict)
    sent_vec_cache: dict[tuple[int, str], NDArray[np.float16]] = field(default_factory=dict)

    @property
    def size(self) -> int:
        return int(self.chunk_ids.size)

    def pos_of(self, chunk_id: int) -> int | None:
        """Return the sorted array position for `chunk_id` via O(log N) binary search, or None."""
        cids = self.chunk_ids
        if cids.size == 0:
            return None
        cid = int(chunk_id)
        pos = int(cids.searchsorted(cid))
        if pos < cids.size and int(cids[pos]) == cid:
            return pos
        return None

    def rel_path_at(self, pos: int) -> str:
        """Return the canonical POSIX relative path for chunk position `pos`."""
        return self.distinct_paths[int(self.path_idx[pos])]

    @property
    def num_pmi_terms(self) -> int:
        return len(self.citation_graph.pmi_terms) if self.citation_graph is not None else 0

    @property
    def num_citation_edges(self) -> int:
        return int(self.citation_graph.fx.size) if self.citation_graph is not None else 0


@dataclass(frozen=True, slots=True)
class SearchResult:
    """Ranked chunk hits, certainty metrics, next candidates, evidence links, and query lexical gaps."""

    ranked: tuple[tuple[int, float], ...]
    log_bf: float
    max_chunk_score: float
    top1_cosine: float
    d_eff: float
    n_candidates: int
    coverage: float = 0.0
    next_candidates: tuple[tuple[int, float], ...] = ()
    links: tuple[tuple[Literal["cite", "pmi"], int, int, str], ...] = ()
    uncovered_terms: tuple[str, ...] = ()
    absent_terms: tuple[str, ...] = ()
    explanatory_k: int = 0


@dataclass(frozen=True, slots=True)
class SentenceRescorePlan:
    """Prepared post-diffusion state and title-propagated sentences for Keff MaxSim rescoring."""

    q_hat: NDArray[np.float32]
    a0: NDArray[np.float32]
    post: NDArray[np.float32]
    all_q_cos: NDArray[np.float32]
    eligible: NDArray[np.bool_]
    order: tuple[int, ...]
    cand: tuple[int, ...]
    sub: tuple[int, ...]
    i_chunk: NDArray[np.float64]
    sent_offsets: tuple[int, ...]
    formatted_sentences: tuple[str, ...]
    m_pool: int
    top_k: int | None
    rerank_k: int
    n_eff: int
    t_path: float
    log_bf: float
    ptr_by_pos: Mapping[int, ChunkPointer] = field(default_factory=dict)
    hydrated_files: dict[str, tuple[Path, str, list[str]] | None] = field(default_factory=dict)
    cached_sent_vecs: Mapping[int, NDArray[np.float16]] = field(default_factory=dict)
    lex_features: tuple[tuple[NDArray[np.int32], float], ...] = ()
    top1_cosine: float | None = None
    include_wiki: bool = True
    d1_injected: tuple[int, ...] = ()
    anchor_postings: tuple[tuple[str, NDArray[np.int32]], ...] = ()
    absent_terms: tuple[str, ...] = ()
    steered_ops: DiffusionOperators | None = None
    vec_cache: Mapping[int, NDArray[np.float32]] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class IndexArtifacts:
    """Materialized 1-bit SoA RaBitQ and compressed CitationGraph blobs for SQLite persistence."""

    n_chunks: int
    dim: int
    vec_sha256: str
    source_sha256: str
    n_words: int
    codes_blob: bytes
    ip_norm_blob: bytes
    mean_blob: bytes
    d_eff_shannon: float
    doc_titles_blob: bytes
    graph_blob: bytes


def empty_chunk_columns() -> ChunkColumns:
    """Return empty zero-row ChunkColumns."""
    empty_i32 = np.zeros(0, dtype=np.int32)
    return ChunkColumns(
        chunk_ids=np.zeros(0, dtype=np.int64),
        path_idx=np.zeros(0, dtype=np.uint32),
        distinct_paths=(),
        start_line=empty_i32,
        end_line=empty_i32,
        char_start=empty_i32,
        char_end=empty_i32,
        ast_island_start=empty_i32,
        ast_island_end=empty_i32,
    )


def empty_retrieval_index() -> RetrievalIndex:
    """Return an empty zero-chunk RetrievalIndex."""
    cols = empty_chunk_columns()
    return RetrievalIndex(
        chunk_ids=cols.chunk_ids,
        path_idx=cols.path_idx,
        distinct_paths=cols.distinct_paths,
        start_line=cols.start_line,
        end_line=cols.end_line,
        char_start=cols.char_start,
        char_end=cols.char_end,
        ast_island_start=cols.ast_island_start,
        ast_island_end=cols.ast_island_end,
        dim=0,
        mean_vec=np.zeros(0, dtype=np.float32),
        d_eff=0.0,
        codes=np.zeros((0, 0), dtype=np.uint8),
        ip_norm=np.zeros(0, dtype=np.float32),
        rotator=None,
        doc_titles={},
        title_by_first_word={},
        citation_graph=None,
        diffusion_ops=None,
    )
