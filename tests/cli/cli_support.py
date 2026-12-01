"""Shared local helpers for split CLI integration tests."""

from __future__ import annotations

import http.client
import json
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from tests.wire_replay import free_port, start_wire_replay_server
from yaw.core import YawConfig, load_config
from yaw.datasets import prepare_dataset_bundle
from yaw.pipeline import OpenAIBatchEmbedder, close_pipeline, start_pipeline, update_pipeline_once


def _http_post_stop(port: int, token: str) -> int:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
    try:
        conn.request("POST", "/_internal/stop", headers={"Host": f"127.0.0.1:{port}", "X-Yaw-Control-Token": token})
        return int(conn.getresponse().status)
    finally:
        conn.close()


def _write_toml(
    root: Path,
    *,
    port: int,
    http_port: int | None = None,
    api_key: str = "super-secret-cli-key-999",
    chunk_size: int = 160,
    chunk_overlap: int = 20,
    min_chunk_size: int = 20,
    wiki_root: str | None = None,
) -> Path:
    toml_path = root / "yaw.toml"
    toml_path.parent.mkdir(parents=True, exist_ok=True)
    mcp_port = http_port if http_port is not None else free_port()
    toml_path.write_text(
        "\n".join(
            [
                "[paths]",
                'corpus_root = "corpus"',
                *([f'wiki_root = "{wiki_root}"'] if wiki_root is not None else []),
                'db_path = ".yaw/yaw.db"',
                'lock_path = ".yaw/yaw.db.lock"',
                'state_dir = ".yaw/coco_lmdb"',
                'log_path = ".yaw/yaw.log"',
                'status_path = ".yaw/status.json"',
                'compiled_program_path = ".yaw/compiled_program.json"',
                "",
                "[ingestion]",
                f"chunk_size = {chunk_size}",
                f"chunk_overlap = {chunk_overlap}",
                f"min_chunk_size = {min_chunk_size}",
                "",
                "[inference]",
                f'base_url = "http://127.0.0.1:{port}/v1"',
                f'api_key = "{api_key}"',
                'provider = "openai"',
                'embedding_model = "embeddinggemma-2"',
                'qa_model = "gemma-4-e4b"',
                "react_max_iters = 4",
                "",
                "[runtime]",
                'http_host = "127.0.0.1"',
                f"http_port = {mcp_port}",
                'http_path = "/mcp"',
                "",
            ]
        ),
        encoding="utf-8",
    )
    return toml_path


def _index_corpus(cfg: YawConfig) -> None:
    session = start_pipeline(cfg, live=False, embed_fn=OpenAIBatchEmbedder(cfg))
    try:
        update_pipeline_once(session)
    finally:
        close_pipeline(session)


def _readyz_get(port: int) -> int:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"http://127.0.0.1:{port}/readyz", timeout=2.0) as resp:
            return int(resp.status)
    except urllib.error.HTTPError as exc:
        code = int(exc.code)
        exc.close()
        return code


def _wait_cli_daemon_ready(port: int) -> None:
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        try:
            if _readyz_get(port) == 200:
                return
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(0.05)
    pytest.fail(f"Daemon on port {port} did not become ready")


def _build_cli_alpha_snapshot(root: Path) -> Path:
    srv, _ = start_wire_replay_server()
    try:
        toml_path = _write_toml(root, port=srv.server_port, chunk_size=400, chunk_overlap=0, min_chunk_size=10)
        cfg = load_config(toml_path)
        assert cfg.corpus_root is not None
        cfg.corpus_root.mkdir(parents=True, exist_ok=True)
        (cfg.corpus_root / "alpha.md").write_text(
            "# Apollo 11\nNeil Armstrong served as commander of Apollo 11 on the lunar surface. "
            "Orbital booster calibration note alpha_01.\n",
            encoding="utf-8",
        )
        (cfg.corpus_root / "backup.md").write_text(
            "# Booster Backup\nOrbital booster backup valve specification for emergency shutoff.\n",
            encoding="utf-8",
        )
        _index_corpus(cfg)
        return root
    finally:
        srv.shutdown()
        srv.server_close()


def _clone_cli_alpha_snapshot(
    snapshot: Path,
    dest: Path,
    *,
    port: int,
    http_port: int | None = None,
    api_key: str = "super-secret-cli-key-999",
    wiki_root: str | None = None,
) -> Path:
    shutil.copytree(snapshot, dest, dirs_exist_ok=True)
    return _write_toml(
        dest,
        port=port,
        http_port=http_port,
        api_key=api_key,
        wiki_root=wiki_root,
        chunk_size=400,
        chunk_overlap=0,
        min_chunk_size=10,
    )


def _prepare_sample_bundle(root: Path, *, dataset_name: str = "sample", total_questions: int = 6) -> Path:
    corpus_rows = [
        {
            "idx": "doc_apollo",
            "title": "Apollo Mission",
            "text": "Neil Armstrong served as commander of Apollo 11 on the lunar surface.",
        },
        {
            "idx": "doc_instrument",
            "title": "Wapakoneta Music",
            "text": "Neil Armstrong played the XylophoneZither instrument during childhood in Ohio.",
        },
        {
            "idx": "doc_booster",
            "title": "Booster Spec",
            "text": "Orbital booster stage separation relies on the cryo valve specification.",
        },
        {
            "idx": "doc_fjord",
            "title": "Bergen Harbor",
            "text": "Nordic glacier water feeds the deep Bergen fjord harbor year round.",
        },
        {
            "idx": "doc_optics",
            "title": "Prism Optics",
            "text": "The observatory telescope mirror aligns with a fused silica prism lens.",
        },
        {
            "idx": "doc_foundry",
            "title": "Copper Alloy",
            "text": "Copper smelter furnace temperatures control bronze alloy density in the foundry.",
        },
    ]
    question_rows = [
        {
            "question": "Who commanded Apollo 11 on the lunar surface?",
            "answer": "Neil Armstrong",
            "gold_docs": ["Apollo Mission\nNeil Armstrong served as commander of Apollo 11 on the lunar surface."],
        },
        {
            "question": "What childhood instrument did Neil Armstrong play in Ohio?",
            "answer": "XylophoneZither",
            "gold_docs": [
                "Wapakoneta Music\nNeil Armstrong played the XylophoneZither instrument during childhood in Ohio."
            ],
        },
        {
            "question": "Which valve governs orbital booster stage separation?",
            "answer": "cryo valve",
            "gold_docs": ["Booster Spec\nOrbital booster stage separation relies on the cryo valve specification."],
        },
        {
            "question": "What feeds the deep Bergen fjord harbor?",
            "answer": "Nordic glacier water",
            "gold_docs": ["Bergen Harbor\nNordic glacier water feeds the deep Bergen fjord harbor year round."],
        },
        {
            "question": "What aligns with the observatory telescope mirror?",
            "answer": "fused silica prism lens",
            "gold_docs": ["Prism Optics\nThe observatory telescope mirror aligns with a fused silica prism lens."],
        },
        {
            "question": "What controls bronze alloy density in the foundry?",
            "answer": "Copper smelter furnace temperatures",
            "gold_docs": [
                "Copper Alloy\nCopper smelter furnace temperatures control bronze alloy density in the foundry."
            ],
        },
    ]
    question_rows.extend(
        {
            "question": f"OffsetCheck question {idx}: who commanded Apollo 11?",
            "answer": "Neil Armstrong",
            "gold_docs": ["Apollo Mission\nNeil Armstrong served as commander of Apollo 11 on the lunar surface."],
        }
        for idx in range(len(question_rows), total_questions)
    )
    src_dir = root / f"_raw_src_{dataset_name}"
    src_dir.mkdir(parents=True, exist_ok=True)
    c_path = src_dir / "corpus.json"
    q_path = src_dir / "questions.json"
    c_path.write_text(json.dumps(corpus_rows), encoding="utf-8")
    q_path.write_text(json.dumps(question_rows), encoding="utf-8")
    return prepare_dataset_bundle(dataset_name, c_path, q_path, root / "outputs" / "datasets").root
