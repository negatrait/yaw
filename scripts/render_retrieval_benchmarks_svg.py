"""Render the retrieval benchmark summary SVG directly from benchmark report.json artifacts."""

from __future__ import annotations

import argparse
import contextlib
import json
import sqlite3
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

_RECALL_KS: tuple[int, ...] = (1, 2, 5, 10, 20)
_MAIN_BAR_KS: tuple[int, ...] = (2, 5, 20)
_DISPLAY_NAMES: dict[str, str] = {
    "2wikimultihopqa": "2Wiki",
    "hotpotqa": "HotpotQA",
    "musique": "MuSiQue",
    "nq": "NQ",
    "popqa": "PopQA",
}

_SVG_WIDTH = 1140
_SVG_HEIGHT = 580
_CHART_X0 = 76.0
_CHART_X1 = 688.0
_CHART_Y_TOP = 170.0
_CHART_Y_BOT = 512.0
_CHART_H = _CHART_Y_BOT - _CHART_Y_TOP


@dataclass(frozen=True, slots=True)
class DatasetSummary:
    """Per-dataset retrieval, latency, and storage metrics derived from one report.json."""

    dataset_id: str
    label: str
    num_queries: int
    chunks: int
    yaw_recall: dict[int, float]
    rrf_recall: dict[int, float]
    k_mean: float
    all_gold: float
    e2e_p50_ms: float
    e2e_p95_ms: float
    sqlite_bytes: int
    ivf_bytes: int
    embedding_model: str
    embedding_dim: int | None
    hipporag2_r5: float | None


@dataclass(frozen=True, slots=True)
class BenchmarkSvgSummary:
    """Aggregated multi-dataset metrics rendered into the retrieval benchmark SVG."""

    datasets: tuple[DatasetSummary, ...]
    total_queries: int
    total_chunks: int
    macro_yaw: dict[int, float]
    macro_rrf: dict[int, float]
    macro_all_gold: float
    mean_k_mean: float
    sqlite_b_per_chunk: float
    ivf_b_per_chunk: float
    total_b_per_chunk: float
    embedding_model: str
    embedding_dim: int | None
    hipporag2_macro_r5: float | None


def _percentile_sorted(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(q * len(ordered)))
    return float(ordered[idx])


def _read_sqlite_embedding_meta(
    conn: sqlite3.Connection, fallback_dim: int | None, fallback_model: str
) -> tuple[int | None, str]:
    with contextlib.suppress(sqlite3.OperationalError):
        row = conn.execute("SELECT dim, embedding_model FROM embedding_meta LIMIT 1").fetchone()
        if row is not None:
            emb_dim = int(row[0]) if row[0] is not None else fallback_dim
            emb_model = str(row[1] or fallback_model)
            return emb_dim, emb_model
    return fallback_dim, fallback_model


def _read_sqlite_chunk_count(conn: sqlite3.Connection, fallback_chunks: int) -> int:
    if fallback_chunks > 0:
        return fallback_chunks
    with contextlib.suppress(sqlite3.OperationalError):
        cnt_row = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
        if cnt_row is not None:
            return int(cnt_row[0])
    return fallback_chunks


def _read_sqlite_storage_and_meta(
    db_path: Path,
    fallback_chunks: int,
    fallback_dim: int | None,
    fallback_model: str,
) -> tuple[int, int, int | None, str]:
    if not db_path.is_file():
        return fallback_chunks, 0, fallback_dim, fallback_model
    sqlite_bytes = db_path.stat().st_size
    with contextlib.closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as conn:
        emb_dim, emb_model = _read_sqlite_embedding_meta(conn, fallback_dim, fallback_model)
        chunks = _read_sqlite_chunk_count(conn, fallback_chunks)
    return chunks, sqlite_bytes, emb_dim, emb_model


def _read_ivf_bytes(index_dir: Path) -> int:
    ptr_path = index_dir / "yaw.ivf.current"
    if not ptr_path.is_file():
        return 0
    gen_id = ptr_path.read_text(encoding="utf-8").strip()
    if not gen_id or any(bad in gen_id for bad in ("/", "\\", "..")):
        return 0
    meta_path = index_dir / f"yaw.ivf.{gen_id}.meta"
    rabitq_path = index_dir / f"yaw.ivf.{gen_id}.rabitq"
    if not meta_path.is_file() or not rabitq_path.is_file():
        return 0
    return ptr_path.stat().st_size + meta_path.stat().st_size + rabitq_path.stat().st_size


def _read_index_storage_and_meta(
    index_dir_raw: Any,
    fallback_chunks: int,
    fallback_dim: int | None,
    fallback_model: str,
) -> tuple[int, int, int, int | None, str]:
    if not index_dir_raw:
        return fallback_chunks, 0, 0, fallback_dim, fallback_model
    index_dir = Path(str(index_dir_raw))
    if not index_dir.is_dir():
        return fallback_chunks, 0, 0, fallback_dim, fallback_model
    chunks, sqlite_bytes, emb_dim, emb_model = _read_sqlite_storage_and_meta(
        index_dir / "yaw.db", fallback_chunks, fallback_dim, fallback_model
    )
    ivf_bytes = _read_ivf_bytes(index_dir)
    return chunks, sqlite_bytes, ivf_bytes, emb_dim, emb_model


def _compute_recall_maps(
    rep: dict[str, Any], records: Sequence[dict[str, Any]]
) -> tuple[dict[int, float], dict[int, float]]:
    if records and all(isinstance(r.get("recall"), dict) and isinstance(r.get("rrf_recall"), dict) for r in records):
        n = len(records)
        yaw_map = {k: sum(float(r["recall"][f"@{k}"]) for r in records) / n for k in _RECALL_KS}
        rrf_map = {k: sum(float(r["rrf_recall"][f"@{k}"]) for r in records) / n for k in _RECALL_KS}
        return yaw_map, rrf_map

    eval_m = rep.get("evaluation_metrics", {})
    yaw_ret = eval_m.get("hipporag", {}).get("retrieval", {})
    rrf_ret = eval_m.get("hybrid_rrf", {}).get("retrieval", {})
    yaw_map = {k: float(yaw_ret.get(f"Recall@{k}", 0.0)) for k in _RECALL_KS}
    rrf_map = {k: float(rrf_ret.get(f"Recall@{k}", 0.0)) for k in _RECALL_KS}
    return yaw_map, rrf_map


def _compute_all_gold(rep: dict[str, Any], records: Sequence[dict[str, Any]]) -> float:
    if records and all(isinstance(r.get("recall"), dict) and "@20" in r["recall"] for r in records):
        return sum(1 for r in records if float(r["recall"]["@20"]) >= 1.0 - 1e-12) / len(records)
    return float(rep.get("all_gold", 0.0) or 0.0)


def _compute_latency_stats(rep: dict[str, Any], records: Sequence[dict[str, Any]]) -> tuple[float, float]:
    lats_ms = [float(r["retrieval_seconds"]) * 1000.0 for r in records if r.get("retrieval_seconds") is not None]
    if not lats_ms:
        return float(rep.get("e2e_p50_ms", 0.0) or 0.0), float(rep.get("e2e_p95_ms", 0.0) or 0.0)
    return _percentile_sorted(lats_ms, 0.50), _percentile_sorted(lats_ms, 0.95)


def _extract_storage_fallbacks(rep: dict[str, Any]) -> tuple[int, int | None, str]:
    graph = rep.get("graph", {})
    fallback_chunks = int(graph.get("num_passage_nodes", 0) or 0) if isinstance(graph, dict) else 0
    raw_dim = rep.get("embedding_dim")
    fallback_dim = int(raw_dim) if isinstance(raw_dim, int) and not isinstance(raw_dim, bool) else None
    fallback_model = str(rep.get("embedding_model", "") or "")
    return fallback_chunks, fallback_dim, fallback_model


def _resolve_storage_bytes(rep: dict[str, Any], sqlite_bytes: int, ivf_bytes: int) -> tuple[int, int]:
    resolved_sqlite = (
        int(rep["sqlite_bytes"]) if sqlite_bytes == 0 and isinstance(rep.get("sqlite_bytes"), int) else sqlite_bytes
    )
    resolved_ivf = int(rep["ivf_bytes"]) if ivf_bytes == 0 and isinstance(rep.get("ivf_bytes"), int) else ivf_bytes
    return resolved_sqlite, resolved_ivf


def _extract_hipporag2_r5(rep: dict[str, Any]) -> float | None:
    paper_r5_raw = (
        rep.get("evaluation_metrics", {})
        .get("paper_baselines", {})
        .get("hipporag2_llama3.3_70b_nvembed_v2", {})
        .get("Recall@5")
    )
    return float(paper_r5_raw) if isinstance(paper_r5_raw, (int, float)) else None


def load_dataset_summary(report_path: Path) -> DatasetSummary:
    """Load and compute per-dataset benchmark statistics from a report.json path."""
    rep: dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8"))
    dataset_id = str(rep.get("dataset", report_path.parent.name))
    label = _DISPLAY_NAMES.get(dataset_id.lower(), dataset_id)
    raw_records = rep.get("records")
    records: list[dict[str, Any]] = list(raw_records) if isinstance(raw_records, list) else []
    num_queries = len(records) if records else int(rep.get("num_queries", 0) or 0)
    yaw_recall, rrf_recall = _compute_recall_maps(rep, records)

    ks = [len(r["retrieved_chunk_ids"]) for r in records if isinstance(r.get("retrieved_chunk_ids"), list)]
    k_mean = statistics.mean(ks) if ks else float(rep.get("k_mean", 0.0) or 0.0)
    all_gold = _compute_all_gold(rep, records)
    e2e_p50_ms, e2e_p95_ms = _compute_latency_stats(rep, records)

    fallback_chunks, fallback_dim, fallback_model = _extract_storage_fallbacks(rep)
    chunks, sqlite_bytes, ivf_bytes, emb_dim, emb_model = _read_index_storage_and_meta(
        rep.get("index_dir"), fallback_chunks, fallback_dim, fallback_model
    )
    sqlite_bytes, ivf_bytes = _resolve_storage_bytes(rep, sqlite_bytes, ivf_bytes)

    return DatasetSummary(
        dataset_id=dataset_id,
        label=label,
        num_queries=num_queries,
        chunks=chunks,
        yaw_recall=yaw_recall,
        rrf_recall=rrf_recall,
        k_mean=k_mean,
        all_gold=all_gold,
        e2e_p50_ms=e2e_p50_ms,
        e2e_p95_ms=e2e_p95_ms,
        sqlite_bytes=sqlite_bytes,
        ivf_bytes=ivf_bytes,
        embedding_model=emb_model,
        embedding_dim=emb_dim,
        hipporag2_r5=_extract_hipporag2_r5(rep),
    )


def build_benchmark_svg_summary(report_paths: Sequence[Path]) -> BenchmarkSvgSummary:
    """Aggregate per-dataset summaries across all supplied benchmark report.json files."""
    if not report_paths:
        raise ValueError("At least one report.json path is required.")
    ds_list = tuple(load_dataset_summary(p) for p in report_paths)
    n_ds = len(ds_list)
    total_queries = sum(d.num_queries for d in ds_list)
    total_chunks = sum(d.chunks for d in ds_list)
    macro_yaw = {k: sum(d.yaw_recall[k] for d in ds_list) / n_ds for k in _RECALL_KS}
    macro_rrf = {k: sum(d.rrf_recall[k] for d in ds_list) / n_ds for k in _RECALL_KS}
    macro_all_gold = sum(d.all_gold for d in ds_list) / n_ds
    mean_k_mean = (
        sum(d.k_mean * max(1, d.num_queries) for d in ds_list) / total_queries
        if total_queries > 0
        else sum(d.k_mean for d in ds_list) / n_ds
    )

    denom_chunks = max(1, total_chunks)
    total_sqlite = sum(d.sqlite_bytes for d in ds_list)
    total_ivf = sum(d.ivf_bytes for d in ds_list)
    sqlite_b = total_sqlite / denom_chunks
    ivf_b = total_ivf / denom_chunks
    total_b = (total_sqlite + total_ivf) / denom_chunks

    emb_model = next((d.embedding_model for d in ds_list if d.embedding_model), "unknown")
    emb_dim = next((d.embedding_dim for d in ds_list if d.embedding_dim is not None), None)
    paper_vals = [d.hipporag2_r5 for d in ds_list if d.hipporag2_r5 is not None]
    hipporag2_macro_r5 = (sum(paper_vals) / len(paper_vals)) if len(paper_vals) == n_ds else None

    return BenchmarkSvgSummary(
        datasets=ds_list,
        total_queries=total_queries,
        total_chunks=total_chunks,
        macro_yaw=macro_yaw,
        macro_rrf=macro_rrf,
        macro_all_gold=macro_all_gold,
        mean_k_mean=mean_k_mean,
        sqlite_b_per_chunk=sqlite_b,
        ivf_b_per_chunk=ivf_b,
        total_b_per_chunk=total_b,
        embedding_model=emb_model,
        embedding_dim=emb_dim,
        hipporag2_macro_r5=hipporag2_macro_r5,
    )


def _render_header(summary: BenchmarkSvgSummary) -> list[str]:
    dim_part = f" {summary.embedding_dim}-dim" if summary.embedding_dim is not None else ""
    ivf_part = f"4-Bit .ivf ({summary.ivf_b_per_chunk:.1f} B/chunk)" if summary.ivf_b_per_chunk > 0 else "4-Bit .ivf"
    title = f"YAW Adaptive Graph Retrieval: {summary.total_queries:,}-Query Disjoint Held-Out Benchmark"
    subtitle = (
        f"{len(summary.datasets)}-Dataset Full-Corpus (--disjoint, "
        f"{summary.embedding_model}{dim_part}, k_mean={summary.mean_k_mean:.2f}) | "
        f"1-HTTP Query Embed | {ivf_part}"
    )
    return [
        f'<text x="28" y="34" class="t-title">{escape(title)}</text>',
        f'<text x="28" y="54" class="t-sub">{escape(subtitle)}</text>',
    ]


def _render_main_chart_grid_and_legend(summary: BenchmarkSvgSummary) -> list[str]:
    lines: list[str] = [
        '<rect x="28" y="76" width="680" height="476" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>',
        (
            '<text x="44" y="100" class="t-h2">Paired DPR+BM25 RRF (k=60) vs. YAW Recall '
            f"({summary.total_queries:,} Qs, k_mean = {summary.mean_k_mean:.2f})</text>"
        ),
    ]
    legend_rows = (
        ((44, "#94a3b8", "RRF R@2"), (250, "#64748b", "RRF R@5"), (456, "#475569", "RRF R@20")),
        ((44, "#38bdf8", "YAW R@2"), (250, "#0ea5e9", "YAW R@5"), (456, "#059669", "YAW R@20")),
    )
    for row_idx, row in enumerate(legend_rows):
        ry = 111 + row_idx * 18
        for lx, color, text_lbl in row:
            lines.append(f'<rect x="{lx}" y="{ry}" width="11" height="11" rx="2" fill="{color}"/>')
            lines.append(f'<text x="{lx + 16}" y="{ry + 9}" class="t-sm">{escape(text_lbl)}</text>')

    for tick_idx in range(6):
        val = tick_idx * 0.2
        gy = _CHART_Y_BOT - val * _CHART_H
        lines.append(
            f'<line x1="{_CHART_X0}" y1="{gy:.1f}" x2="{_CHART_X1}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(f'<text x="68" y="{gy + 4.0:.1f}" text-anchor="end" class="t-num-sm">{val:.1f}</text>')
    lines.append(
        f'<line x1="{_CHART_X0}" y1="{_CHART_Y_BOT:.0f}" x2="{_CHART_X1}" y2="{_CHART_Y_BOT:.0f}" '
        'stroke="#94a3b8" stroke-width="1"/>'
    )
    return lines


_BAR_W = 11.5
_INNER_GAP = 2.0
_PAIR_GAP = 6.0
_GROUP_W = 6 * _BAR_W + 3 * _INNER_GAP + 2 * _PAIR_GAP
_PAIR_COLORS: tuple[tuple[str, str], ...] = (("#94a3b8", "#38bdf8"), ("#64748b", "#0ea5e9"), ("#475569", "#059669"))


def _render_bar_rect(x: float, val: float, fill_c: str) -> str:
    clamped = min(1.0, max(0.0, val))
    bh = clamped * _CHART_H
    by = _CHART_Y_BOT - bh
    return f'<rect x="{x:.1f}" y="{by:.1f}" width="{_BAR_W:.1f}" height="{bh:.1f}" rx="2" fill="{fill_c}"/>'


def _render_group_bars(
    g_idx: int,
    slot_w: float,
    label: str,
    rrf_map: dict[int, float],
    yaw_map: dict[int, float],
    is_macro: bool,
) -> list[str]:
    center = _CHART_X0 + (g_idx + 0.5) * slot_w
    x0 = center - _GROUP_W / 2.0
    lines: list[str] = []
    for p_idx, k in enumerate(_MAIN_BAR_KS):
        pair_x = x0 + p_idx * (2 * _BAR_W + _INNER_GAP + _PAIR_GAP)
        rrf_c, yaw_c = _PAIR_COLORS[p_idx]
        lines.append(_render_bar_rect(pair_x, rrf_map[k], rrf_c))
        lines.append(_render_bar_rect(pair_x + _BAR_W + _INNER_GAP, yaw_map[k], yaw_c))
    yaw20_val = min(1.0, max(0.0, yaw_map[20]))
    yaw20_y = _CHART_Y_BOT - yaw20_val * _CHART_H
    yaw20_cx = x0 + 2 * (2 * _BAR_W + _INNER_GAP + _PAIR_GAP) + _BAR_W + _INNER_GAP + _BAR_W / 2.0
    lines.append(
        f'<text x="{yaw20_cx:.1f}" y="{yaw20_y - 5.0:.1f}" text-anchor="middle" '
        f'class="t-num-sm" style="fill:#047857;font-weight:700">{yaw20_val:.3f}</text>'
    )
    lbl_style = ' style="font-weight:700;fill:#0f172a"' if is_macro else ""
    lines.append(f'<text x="{center:.1f}" y="530" text-anchor="middle" class="t-lbl"{lbl_style}>{escape(label)}</text>')
    return lines


def _render_hipporag2_refline(ref_val: float | None) -> list[str]:
    if ref_val is None:
        return []
    y_ref = _CHART_Y_BOT - min(1.0, max(0.0, ref_val)) * _CHART_H
    return [
        (
            f'<line x1="{_CHART_X0}" y1="{y_ref:.1f}" x2="{_CHART_X1}" y2="{y_ref:.1f}" '
            'stroke="#dc2626" stroke-width="1.5" stroke-dasharray="5,4"/>'
        ),
        f'<rect x="80" y="{y_ref - 16.0:.1f}" width="242" height="14" rx="3" fill="#fef2f2" stroke="#fecaca"/>',
        (
            f'<text x="85" y="{y_ref - 5.5:.1f}" class="t-num-sm" style="fill:#b91c1c">'
            f"HippoRAG 2 (70B+NV-Embed) Macro R@5 = {ref_val:.4f}</text>"
        ),
    ]


def _render_main_chart_bars(summary: BenchmarkSvgSummary) -> list[str]:
    groups: list[tuple[str, dict[int, float], dict[int, float], bool]] = [
        (d.label, d.rrf_recall, d.yaw_recall, False) for d in summary.datasets
    ]
    groups.append(("Macro", summary.macro_rrf, summary.macro_yaw, True))
    slot_w = (_CHART_X1 - _CHART_X0) / len(groups)
    lines: list[str] = []
    for g_idx, (label, rrf_map, yaw_map, is_macro) in enumerate(groups):
        lines.extend(_render_group_bars(g_idx, slot_w, label, rrf_map, yaw_map, is_macro))
    lines.extend(_render_hipporag2_refline(summary.hipporag2_macro_r5))
    return lines


def _render_macro_vs_rrf_panel(summary: BenchmarkSvgSummary) -> list[str]:
    bar_max_w = 160.0
    lines: list[str] = [
        '<rect x="726" y="76" width="386" height="224" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>',
        '<text x="742" y="100" class="t-h2">Macro Recall vs DPR + BM25 RRF (k=60)</text>',
        (
            '<text x="742" y="118" class="t-sm">'
            f"{summary.total_queries:,} Qs | RRF k=20 vs YAW k_mean={summary.mean_k_mean:.2f}</text>"
        ),
    ]
    for row_idx, k in enumerate(_RECALL_KS):
        ry = 147 + row_idx * 30
        rrf_v = min(1.0, max(0.0, summary.macro_rrf[k]))
        yaw_v = min(1.0, max(0.0, summary.macro_yaw[k]))
        delta = yaw_v - rrf_v
        rrf_w = rrf_v * bar_max_w
        yaw_w = yaw_v * bar_max_w
        text_x = 788.0 + max(rrf_w, yaw_w) + 6.0
        delta_color = "#047857" if delta >= 0.0 else "#b91c1c"
        lines.extend(
            [
                f'<text x="780" y="{ry}" text-anchor="end" class="t-lbl">R@{k}</text>',
                f'<rect x="788" y="{ry - 13}" width="{rrf_w:.1f}" height="8" rx="2" fill="#94a3b8"/>',
                f'<rect x="788" y="{ry - 4}" width="{yaw_w:.1f}" height="8" rx="2" fill="#059669"/>',
                (
                    f'<text x="{text_x:.1f}" y="{ry - 1}" class="t-num-sm">{rrf_v:.3f} -&gt; {yaw_v:.3f} '
                    f'<tspan style="fill:{delta_color};font-weight:700">({delta:+.4f})</tspan></text>'
                ),
            ]
        )
    return lines


def _render_latency_storage_panel(summary: BenchmarkSvgSummary) -> list[str]:
    lines: list[str] = [
        '<rect x="726" y="314" width="386" height="238" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>',
        '<text x="742" y="338" class="t-h2">E2E Eval Latency (p50 ms) &amp; Storage</text>',
    ]
    max_p50 = max((d.e2e_p50_ms for d in summary.datasets), default=0.0)
    scale = 165.0 / max(max_p50, 1e-6)
    max_rows = 5
    for row_idx, ds in enumerate(summary.datasets[:max_rows]):
        ry = 371 + row_idx * 26
        bw = max(2.0, ds.e2e_p50_ms * scale) if ds.e2e_p50_ms > 0.0 else 0.0
        lines.extend(
            [
                f'<text x="800" y="{ry}" text-anchor="end" class="t-lbl">{escape(ds.label)}</text>',
                f'<rect x="808" y="{ry - 13}" width="{bw:.1f}" height="15" rx="3" fill="#0ea5e9"/>',
                (
                    f'<text x="{808.0 + bw + 6.0:.1f}" y="{ry - 1}" class="t-num-sm">'
                    f"{ds.e2e_p50_ms:.1f} ms (p95 {ds.e2e_p95_ms:.1f})</text>"
                ),
            ]
        )
    lines.append(
        f'<text x="742" y="508" class="t-sm">Macro R@20 = {summary.macro_yaw[20]:.4f} | '
        f"AllGold = {summary.macro_all_gold:.4f} | k_mean = {summary.mean_k_mean:.1f}</text>"
    )
    lines.append(
        '<text x="742" y="528" class="t-num-sm">'
        f"{summary.total_chunks:,} chunks: {summary.sqlite_b_per_chunk:.1f} B SQLite + "
        f"{summary.ivf_b_per_chunk:.1f} B .ivf = {summary.total_b_per_chunk:.1f} B/chk</text>"
    )
    return lines


_FONT_SANS = "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
_FONT_MONO = "'SFMono-Regular', Consolas, 'Liberation Mono', Menlo, monospace"


def render_retrieval_benchmarks_svg(summary: BenchmarkSvgSummary) -> str:
    """Render a self-contained SVG chart summarizing multi-dataset retrieval benchmarks."""
    aria = f"YAW {summary.total_queries:,}-query disjoint retrieval benchmark"
    parts = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {_SVG_WIDTH} {_SVG_HEIGHT}" '
            f'width="{_SVG_WIDTH}" height="{_SVG_HEIGHT}" role="img" aria-label="{escape(aria)}">'
        ),
        "<style>",
        f"  .t-title {{ font: 700 20px {_FONT_SANS}; fill: #0f172a; }}",
        f"  .t-sub {{ font: 400 12.5px {_FONT_SANS}; fill: #475569; }}",
        f"  .t-h2 {{ font: 700 13.5px {_FONT_SANS}; fill: #0f172a; }}",
        f"  .t-lbl {{ font: 600 11px {_FONT_SANS}; fill: #334155; }}",
        f"  .t-sm {{ font: 400 10.5px {_FONT_SANS}; fill: #475569; }}",
        f"  .t-num {{ font: 600 10.5px {_FONT_MONO}; fill: #0f172a; }}",
        f"  .t-num-sm {{ font: 500 9.5px {_FONT_MONO}; fill: #334155; }}",
        "</style>",
        '<rect x="0.5" y="0.5" width="1139" height="579" rx="12" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>',
        *_render_header(summary),
        *_render_main_chart_grid_and_legend(summary),
        *_render_main_chart_bars(summary),
        *_render_macro_vs_rrf_panel(summary),
        *_render_latency_storage_panel(summary),
        "</svg>",
    ]
    return "\n".join(parts) + "\n"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render docs/assets/retrieval_benchmarks.svg from benchmark report.json files."
    )
    parser.add_argument("--reports", nargs="+", type=Path, required=True, help="Input report.json paths.")
    parser.add_argument("--output", type=Path, required=True, help="Output SVG file path.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint to render the retrieval benchmark SVG from report.json inputs."""
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    summary = build_benchmark_svg_summary(args.reports)
    svg_text = render_retrieval_benchmarks_svg(summary)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(svg_text, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
