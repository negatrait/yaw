"""Unmocked tests for native CocoIndex AST code citation graph and Markdown link resolution."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from tests.pipeline.pipeline_helpers import _hash_embed, _make_cfg, _open_ro
from tests.wire_replay import make_test_config
from yaw.core import DEFAULT_INCLUDED_PATTERNS
from yaw.pipeline import close_pipeline, start_pipeline, update_pipeline_once
from yaw.pipeline.code_graph import build_code_edge_extractor
from yaw.retrieval import build_retrieval_index, expand_citation_neighbors


def _chunk_targets(idx, src_rel: str) -> set[str]:
    cg = idx.citation_graph
    assert cg is not None
    out: set[str] = set()
    for pos in range(idx.size):
        if idx.rel_path_at(pos) != src_rel:
            continue
        s, e = int(cg.fi[pos]), int(cg.fi[pos + 1])
        for d in cg.fx[s:e].tolist():
            out.add(idx.distinct_paths[int(d)])
    return out


def _assert_graph_invariants(idx) -> None:
    cg = idx.citation_graph
    assert cg is not None
    nd = len(idx.distinct_paths)
    for u in range(idx.size):
        src_d = int(idx.path_idx[u])
        row = cg.fx[int(cg.fi[u]) : int(cg.fi[u + 1])].tolist()
        assert len(row) == len(set(row)), f"Duplicate edges on chunk u={u}: {row}"
        assert src_d not in row, f"Self-loop on chunk u={u} doc={idx.distinct_paths[src_d]}"
        for d in row:
            assert 0 <= d < nd
            assert not idx.distinct_paths[d].startswith("wiki:")


def test_python_imports_selective_symbols_and_wiki_raw_exclusion(tmp_path: Path) -> None:
    cfg = make_test_config(
        tmp_path,
        wiki_root=tmp_path / "wiki",
        raw_root=tmp_path / "raw",
        chunk_size=320,
        chunk_overlap=30,
        min_chunk_size=15,
    )
    assert cfg.corpus_root is not None and cfg.wiki_root is not None
    assert cfg.raw_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    cfg.wiki_root.mkdir(parents=True)
    cfg.raw_root.mkdir(parents=True)

    (cfg.corpus_root / "pkg").mkdir()
    (cfg.corpus_root / "pkg" / "__init__.py").write_text(
        '"""Package entry."""\ndef package_bootstrap() -> int:\n    return 1\n',
        encoding="utf-8",
    )
    (cfg.corpus_root / "pkg" / "graph.py").write_text(
        "def build_hyperbolic_lattice(order: int) -> list[int]:\n"
        "    return [order * 2]\n\n"
        "def _private_helper() -> int:\n"
        "    return 0\n\n"
        "def foo() -> int:\n"
        "    return 1\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "pkg" / "blob.py").write_text(
        "from pkg.graph import build_hyperbolic_lattice\n\n"
        "def serialize_lattice_blob(order: int) -> bytes:\n"
        "    vals = build_hyperbolic_lattice(order)\n"
        "    return bytes(vals)\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "pkg" / "caller.py").write_text(
        "from . import package_bootstrap\n\n"
        "def invoke_selective() -> bytes:\n"
        "    _ = package_bootstrap()\n"
        "    # Mention _private_helper and foo (short <4) only\n"
        "    return serialize_lattice_blob(3)\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "pkg" / "comment_only.py").write_text(
        "# build_hyperbolic_lattice and serialize_lattice_blob in comment only\n"
        "def idle_worker() -> int:\n"
        "    return 42\n",
        encoding="utf-8",
    )
    (cfg.wiki_root / "lattice.md").write_text(
        "---\ntitle: Lattice Card\nsources:\n  - rel_path: pkg/graph.py\n    start_line: 1\n    end_line: 2\n"
        "    source_hash: deadbeef\n---\n# Lattice Card\nMentions `pkg/blob.py` and `build_hyperbolic_lattice`.\n",
        encoding="utf-8",
    )
    (cfg.raw_root / "note.md").write_text(
        "# Raw Note\nMentions `pkg/blob.py` and `serialize_lattice_blob`.\n",
        encoding="utf-8",
    )

    session = start_pipeline(cfg, embed_fn=lambda ts: _hash_embed(ts, dim=16), live=False)
    try:
        update_pipeline_once(session)
    finally:
        close_pipeline(session)

    with _open_ro(cfg.db_path) as conn:
        idx = build_retrieval_index(conn)
        _assert_graph_invariants(idx)
        assert "pkg/graph.py" in _chunk_targets(idx, "pkg/blob.py")
        assert "pkg/__init__.py" in _chunk_targets(idx, "pkg/caller.py")
        assert "pkg/blob.py" in _chunk_targets(idx, "pkg/caller.py")
        # Comments alone must not trigger index_terms edges
        assert _chunk_targets(idx, "pkg/comment_only.py") == set()
        # wiki: and raw: files must emit zero code-graph edges and never be targets
        extractor = build_code_edge_extractor(conn)
        path_to_doc = {dp: i for i, dp in enumerate(idx.distinct_paths)}
        wiki_pos = path_to_doc["wiki:lattice.md"]
        raw_pos = path_to_doc["raw:note.md"]
        assert extractor(wiki_pos, "wiki:lattice.md", ["# Lattice Card"], [(0, 1, 1)], path_to_doc) == {}
        assert extractor(raw_pos, "raw:note.md", ["# Raw Note"], [(1, 1, 1)], path_to_doc) == {}


def test_ts_rust_go_imports_via_codesource_and_codepattern(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, chunk_size=400, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)

    # TypeScript / JS (including ".." -> root index.ts)
    (cfg.corpus_root / "index.ts").write_text(
        "export function rootEntry(): number {\n  return 1;\n}\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "web").mkdir()
    (cfg.corpus_root / "web" / "types.ts").write_text(
        "export interface VectorEnvelope {\n  dim: number;\n}\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "web" / "legacy.js").write_text(
        "function computeLegacyChecksum(buf) {\n  return buf.length;\n}\nmodule.exports = { computeLegacyChecksum };\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "web" / "app.ts").write_text(
        'import type { VectorEnvelope } from "./types";\n'
        'import { rootEntry } from "..";\n'
        'const legacy = require("./legacy");\n'
        "export function runClient(env: VectorEnvelope): number {\n"
        "  return env.dim + rootEntry() + legacy.computeLegacyChecksum([]);\n"
        "}\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "web" / "reexport.ts").write_text(
        'export type { VectorEnvelope } from "./types";\n',
        encoding="utf-8",
    )
    (cfg.corpus_root / "web" / "dynamic.js").write_text(
        "function loadDynamic(index) {\n  return require(index);\n}\n",
        encoding="utf-8",
    )

    # Rust
    (cfg.corpus_root / "src").mkdir()
    (cfg.corpus_root / "src" / "lattice.rs").write_text(
        "pub struct LatticeNode {\n    pub id: u32,\n}\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "src" / "main.rs").write_text(
        "use crate::lattice::LatticeNode;\n\nfn main() {\n    let _n = LatticeNode { id: 1 };\n}\n",
        encoding="utf-8",
    )

    # Go
    (cfg.corpus_root / "go_pkg").mkdir()
    (cfg.corpus_root / "go_pkg" / "engine").mkdir()
    (cfg.corpus_root / "go_pkg" / "engine" / "solver.go").write_text(
        "package engine\n\nfunc SolveSparseSystem(n int) int {\n\treturn n + 1\n}\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "go_pkg" / "cmd.go").write_text(
        'package main\n\nimport (\n\t"example.com/repo/go_pkg/engine"\n)\n\n'
        "func RunSolver() int {\n\treturn engine.SolveSparseSystem(4)\n}\n",
        encoding="utf-8",
    )

    session = start_pipeline(cfg, embed_fn=lambda ts: _hash_embed(ts, dim=16), live=False)
    try:
        update_pipeline_once(session)
    finally:
        close_pipeline(session)

    with _open_ro(cfg.db_path) as conn:
        idx = build_retrieval_index(conn)
        _assert_graph_invariants(idx)
        app_targets = _chunk_targets(idx, "web/app.ts")
        assert "index.ts" in app_targets
        assert "web/types.ts" in app_targets
        assert "web/legacy.js" in app_targets
        assert "web/types.ts" in _chunk_targets(idx, "web/reexport.ts")
        assert _chunk_targets(idx, "web/dynamic.js") == set()
        assert "src/lattice.rs" in _chunk_targets(idx, "src/main.rs")
        assert "go_pkg/engine/solver.go" in _chunk_targets(idx, "go_pkg/cmd.go")


def test_markdown_relative_links_backticks_and_data_file_exclusion(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, chunk_size=260, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "yaw").mkdir()
    (cfg.corpus_root / "docs").mkdir()

    (cfg.corpus_root / "yaw" / "kernel.py").write_text(
        "def compute_orthant_projection(val: int) -> int:\n    return val + 7\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "docs" / "math.md").write_text(
        "# Mathematical Spec\n\nOrthant projection proofs live here.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "docs" / "arch.md").write_text(
        "# Architecture\n\n"
        "See [Math Spec](math.md#mathematical-spec) and [Kernel](../yaw/kernel.py#L1-L2).\n\n"
        "Also calls `compute_orthant_projection` from `yaw/kernel.py` and reads `settings.json`.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "settings.json").write_text(
        json.dumps({"def fake_json_decl": True, "compute_orthant_projection": "ignored"}),
        encoding="utf-8",
    )
    (cfg.corpus_root / "config.toml").write_text(
        'title = "compute_orthant_projection"\n[section]\nref = "yaw/kernel.py"\n',
        encoding="utf-8",
    )
    (cfg.corpus_root / "manifest.yaml").write_text(
        "entry: compute_orthant_projection\npath: yaw/kernel.py\n",
        encoding="utf-8",
    )

    session = start_pipeline(cfg, embed_fn=lambda ts: _hash_embed(ts, dim=16), live=False)
    try:
        update_pipeline_once(session)
    finally:
        close_pipeline(session)

    with _open_ro(cfg.db_path) as conn:
        idx = build_retrieval_index(conn)
        _assert_graph_invariants(idx)
        arch_targets = _chunk_targets(idx, "docs/arch.md")
        assert "docs/math.md" in arch_targets
        assert "yaw/kernel.py" in arch_targets
        # Data files must emit zero outgoing code/path edges
        for data_rel in ("settings.json", "config.toml", "manifest.yaml"):
            assert _chunk_targets(idx, data_rel) == set()


def test_hub_degree_cap_and_non_selective_symbol_filtering(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, chunk_size=300, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)

    # 10 total docs => db = max(4, ceil(sqrt(10))) = 4.
    # 6 docs cite hub_mod.py (> 4 => dropped by hub cap), 2 cite leaf_mod.py (<= 4 => kept).
    # Also define `common_helper` in 3 files (> 2 => dropped as non-selective symbol).
    (cfg.corpus_root / "hub_mod.py").write_text(
        "def hub_entry_point() -> int:\n    return 1\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "leaf_mod.py").write_text(
        "def leaf_entry_point() -> int:\n    return 2\n",
        encoding="utf-8",
    )
    for i in range(6):
        extra = "from leaf_mod import leaf_entry_point\n" if i < 2 else ""
        (cfg.corpus_root / f"citer_{i}.py").write_text(
            f"from hub_mod import hub_entry_point\n{extra}def caller_{i}() -> int:\n    return hub_entry_point()\n",
            encoding="utf-8",
        )
    # 3 files defining `common_helper` (> 2 distinct files => non-selective), plus 1 consumer
    for j in range(3):
        (cfg.corpus_root / f"dup_{j}.py").write_text(
            f"def common_helper() -> int:\n    return {j}\n",
            encoding="utf-8",
        )
    # Use 2nd consumer file without importing dup_* so only common_helper could match
    (cfg.corpus_root / "consumer.py").write_text(
        "def consume_common() -> int:\n    return common_helper()\n",
        encoding="utf-8",
    )

    session = start_pipeline(cfg, embed_fn=lambda ts: _hash_embed(ts, dim=16), live=False)
    try:
        update_pipeline_once(session)
    finally:
        close_pipeline(session)

    with _open_ro(cfg.db_path) as conn:
        idx = build_retrieval_index(conn)
        _assert_graph_invariants(idx)
        nd = len(idx.distinct_paths)
        db = max(4, math.ceil(math.sqrt(max(1, nd))))
        assert db == 4
        # Hub target dropped for all 6 citers
        for i in range(6):
            targets = _chunk_targets(idx, f"citer_{i}.py")
            assert "hub_mod.py" not in targets
            if i < 2:
                assert "leaf_mod.py" in targets
        # Non-selective symbol `common_helper` defined in 3 files creates zero edges
        assert _chunk_targets(idx, "consumer.py") == set()


def test_multihop_expand_citation_neighbors_over_indexed_code(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path, chunk_size=300, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)

    (cfg.corpus_root / "stage_three.py").write_text(
        "def compute_terminal_eigenvalue(val: int) -> int:\n    return val * 11\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "stage_two.py").write_text(
        "from stage_three import compute_terminal_eigenvalue\n\n"
        "def propagate_stage_two(val: int) -> int:\n"
        "    return compute_terminal_eigenvalue(val)\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "stage_one.py").write_text(
        "from stage_two import propagate_stage_two\n\n"
        "def launch_stage_one() -> int:\n"
        "    return propagate_stage_two(5)\n",
        encoding="utf-8",
    )
    # Distractor files to satisfy index sizing cleanly
    for k in range(4):
        (cfg.corpus_root / f"noise_{k}.py").write_text(
            f"def unrelated_routine_{k}(x: int) -> int:\n    return x + {k}\n",
            encoding="utf-8",
        )

    def _orthogonal_embed(texts: list[str]) -> NDArray[np.float32]:
        vecs = np.zeros((len(texts), 16), dtype=np.float32)
        for i, t in enumerate(texts):
            if "launch_stage_one" in t:
                vecs[i, 0] = 1.0
            elif "propagate_stage_two" in t:
                vecs[i, 1] = 1.0
            elif "compute_terminal_eigenvalue" in t:
                vecs[i, 2] = 1.0
            else:
                vecs[i, 3 + (i % 12)] = 1.0
        return vecs

    session = start_pipeline(cfg, embed_fn=_orthogonal_embed, live=False)
    try:
        update_pipeline_once(session)
    finally:
        close_pipeline(session)

    with _open_ro(cfg.db_path) as conn:
        idx = build_retrieval_index(conn)
        _assert_graph_invariants(idx)
        assert "stage_two.py" in _chunk_targets(idx, "stage_one.py")
        assert "stage_three.py" in _chunk_targets(idx, "stage_two.py")

        stage1_cid = next(int(idx.chunk_ids[p]) for p in range(idx.size) if idx.rel_path_at(p) == "stage_one.py")
        neighbors = expand_citation_neighbors(idx, stage1_cid, corpus_root=cfg.corpus_root, conn=conn, top_k=6)
        neighbor_paths: set[str] = set()
        for cid, _ in neighbors:
            pos = idx.pos_of(cid)
            assert pos is not None
            neighbor_paths.add(idx.rel_path_at(pos))
        assert "stage_two.py" in neighbor_paths


def test_code_and_title_edge_dedup_and_invalid_span_filtering(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, chunk_size=300, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)

    (cfg.corpus_root / "alpha_target.md").write_text(
        "# Alpha Manifold\n\nAlpha Manifold specification document.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "guide.md").write_text(
        "# User Guide\n\nAlpha Manifold links directly to "
        "[Alpha](alpha_target.md#alpha-manifold) and `alpha_target.md`.\n",
        encoding="utf-8",
    )

    session = start_pipeline(cfg, embed_fn=lambda ts: _hash_embed(ts, dim=16), live=False)
    try:
        update_pipeline_once(session)
    finally:
        close_pipeline(session)

    with _open_ro(cfg.db_path) as conn:
        idx = build_retrieval_index(conn)
        _assert_graph_invariants(idx)
        assert "alpha_target.md" in _chunk_targets(idx, "guide.md")

        extractor = build_code_edge_extractor(conn)
        path_to_doc = {dp: i for i, dp in enumerate(idx.distinct_paths)}
        guide_pos = path_to_doc["guide.md"]
        assert extractor(-1, "guide.md", ["[Alpha](alpha_target.md)"], [(0, 1, 1)], path_to_doc) == {}
        assert (
            extractor(guide_pos, "guide.md", ["[Alpha](alpha_target.md)"], [(-1, 1, 1), (0, 3, 2)], path_to_doc) == {}
        )
        assert extractor(guide_pos, "guide.md", ["[Guide](guide.md)"], [(0, 1, 1)], path_to_doc) == {}


def test_markdown_fences_and_non_treesitter_extensions(tmp_path: Path) -> None:
    cfg = make_test_config(
        tmp_path,
        included_patterns=(*DEFAULT_INCLUDED_PATTERNS, "*.ini"),
        chunk_size=300,
        chunk_overlap=0,
        min_chunk_size=10,
    )
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)

    (cfg.corpus_root / "real.md").write_text(
        "# Real Target\n\nTarget specification note.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "mod.py").write_text(
        "def compute_unique_orbit(val: int) -> int:\n    return val + 1\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "fenced_links.md").write_text(
        "# Examples\n\n"
        "Example: `[Fake](real.md)`\n\n"
        "```markdown\n"
        "See [Fake](real.md) and `real.md` plus `compute_unique_orbit`.\n"
        "```\n\n"
        "~~~markdown\n"
        "Also [FakeTilde](real.md) and `mod.py`.\n"
        "~~~\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "config.ini").write_text(
        "[section]\nhandler = compute_unique_orbit\ndoc = real.md\n",
        encoding="utf-8",
    )

    session = start_pipeline(cfg, embed_fn=lambda ts: _hash_embed(ts, dim=16), live=False)
    try:
        update_pipeline_once(session)
    finally:
        close_pipeline(session)

    with _open_ro(cfg.db_path) as conn:
        idx = build_retrieval_index(conn)
        _assert_graph_invariants(idx)
        assert _chunk_targets(idx, "fenced_links.md") == set()
        assert _chunk_targets(idx, "config.ini") == set()
