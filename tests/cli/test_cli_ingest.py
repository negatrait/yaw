"""Unmocked integration tests for yaw CLI recall, lint/heal, and ingest."""

from __future__ import annotations

import contextlib
import json
import re
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, override

import pytest

from tests.cli.cli_support import _clone_cli_alpha_snapshot, _index_corpus, _wait_cli_daemon_ready, _write_toml
from tests.wire_replay import free_port, start_wire_replay_server, tool_reply
from yaw.core import load_config
from yaw.mcp_server import create_mcp_app
from yaw.pipeline import OpenAIBatchEmbedder
from yaw.retrieval import build_retrieval_index, fetch_chunk_pointers, open_readonly_db
from yaw.runtime import acquire_daemon_control, runtime_lifespan
from yaw.wiki import WikiCardSource, write_wiki_card

_CID_IN_TEXT_RE = re.compile(r"\[chunk_id=(\d+)\]")


def test_cli_recall_sparse_next_links_and_stale_drift(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import asyncio

    import uvicorn

    from yaw.cli import main

    srv, _ = start_wire_replay_server()
    try:
        toml_path = _write_toml(tmp_path, port=srv.server_port, chunk_size=400, chunk_overlap=0, min_chunk_size=10)
        cfg = load_config(toml_path)
        assert cfg.corpus_root is not None
        cfg.corpus_root.mkdir(parents=True, exist_ok=True)
        src_file = cfg.corpus_root / "source.md"
        src_file.write_text(
            "# Source Hub\nSource Hub cites Target Node using quantumflux alpha orbital booster.\n",
            encoding="utf-8",
        )
        (cfg.corpus_root / "target.md").write_text(
            "# Target Node\nTarget Node tests quantumflux alpha orbital booster specification.\n",
            encoding="utf-8",
        )
        for k in range(4):
            (cfg.corpus_root / f"extra_{k}.md").write_text(
                f"# Extra {k}\nExtra {k} orbital booster calibration stage {k}.\n",
                encoding="utf-8",
            )

        with acquire_daemon_control(cfg) as (file_lock, token):
            loop_ready = threading.Event()
            stop_box: dict[str, Any] = {}

            def _serve_static_http() -> None:
                async def _run() -> None:
                    async with runtime_lifespan(
                        cfg,
                        live=False,
                        wait_for_ready=True,
                        embed_fn=OpenAIBatchEmbedder(cfg),
                        lm=None,
                        file_lock=file_lock,
                    ) as rt:
                        _, app = create_mcp_app(rt=rt, control_token=token)
                        uv_srv = uvicorn.Server(
                            uvicorn.Config(app, host="127.0.0.1", port=cfg.http_port, log_level="error", lifespan="on")
                        )
                        stop_box["srv"] = uv_srv
                        loop_ready.set()
                        await uv_srv.serve()

                asyncio.run(_run())

            t_http = threading.Thread(target=_serve_static_http, daemon=True)
            t_http.start()
            try:
                assert loop_ready.wait(timeout=10.0)
                _wait_cli_daemon_ready(cfg.http_port)

                q = "orbital booster quantumflux alpha"
                assert main(["recall", q, "--top-k", "2", "--config", str(toml_path), "--json"]) == 0
                rec_json = json.loads(capsys.readouterr().out)
                assert len(rec_json["next"]) == 3
                assert {"cite", "pmi"} <= {lnk["kind"] for lnk in rec_json["links"]}
                for item in rec_json["results"]:
                    assert "stale" not in item and "stale_on_disk" not in item
                    assert item["source"]["title"] in {"Source Hub", "Target Node", *(f"Extra {k}" for k in range(4))}

                assert main(["recall", q, "--top-k", "2", "--config", str(toml_path)]) == 0
                rec_txt = capsys.readouterr().out
                assert "certainty: log_bf=" in rec_txt and "\nnext: " in rec_txt and "\nlinks: " in rec_txt
                assert "->" in rec_txt and '~pmi("' in rec_txt

                src_file.write_text("# Source Hub\nChanged on disk without reindexing.\n", encoding="utf-8")
                assert main(["recall", q, "--top-k", "2", "--config", str(toml_path), "--json"]) == 0
                stale_json = json.loads(capsys.readouterr().out)
                src_hits = [r for r in stale_json["results"] if r["source"]["rel_posix_path"] == "source.md"]
                assert src_hits and src_hits[0].get("stale") is True and src_hits[0]["text"] == ""
                assert "stale_on_disk" not in src_hits[0]

                assert main(["recall", q, "--top-k", "2", "--config", str(toml_path)]) == 0
                assert "[STALE ON DISK] source.md" in capsys.readouterr().out
            finally:
                if "srv" in stop_box:
                    stop_box["srv"].should_exit = True
                t_http.join(timeout=10.0)
    finally:
        srv.shutdown()
        srv.server_close()


def test_cli_lint_empty_clean_and_stale_drift(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], cli_alpha_snapshot: Path
) -> None:
    from yaw.cli import main

    srv, _ = start_wire_replay_server()
    try:
        unconfigured = tmp_path / "unconfigured"
        unconfigured.mkdir()
        toml_none = _write_toml(unconfigured, port=srv.server_port)
        assert main(["lint", "--config", str(toml_none), "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["ok"] is True

        ws = tmp_path / "wiki_ws"
        toml_wiki = _clone_cli_alpha_snapshot(cli_alpha_snapshot, ws, port=srv.server_port, wiki_root="wiki")
        cfg = load_config(toml_wiki)
        assert cfg.corpus_root is not None and cfg.wiki_root is not None and cfg.db_path is not None
        cfg.wiki_root.mkdir(parents=True, exist_ok=True)
        alpha_path = cfg.corpus_root / "alpha.md"

        with contextlib.closing(open_readonly_db(cfg.db_path)) as conn:
            idx = build_retrieval_index(conn, expected_embedding_model=cfg.embedding_model)
            alpha_pos = next(p for p in range(idx.size) if idx.rel_path_at(p) == "alpha.md")
            ptr = fetch_chunk_pointers(conn, idx, [alpha_pos])[alpha_pos]
        write_wiki_card(
            cfg.wiki_root,
            slug="alpha-note",
            title="Alpha Note",
            body="Summary citing alpha.md.",
            sources=(
                WikiCardSource(
                    rel_path=ptr.rel_path, start_line=ptr.start_line, end_line=ptr.end_line, source_hash=ptr.source_hash
                ),
            ),
        )
        assert main(["lint", "--config", str(toml_wiki), "--json"]) == 0
        clean_rep = json.loads(capsys.readouterr().out)
        assert clean_rep["ok"] is True and clean_rep["cards_checked"] == 1 and clean_rep["stale_cards"] == []

        alpha_path.write_text("# Alpha Spec\nEdited on disk.\n", encoding="utf-8")
        assert main(["lint", "--config", str(toml_wiki), "--json"]) == 1
        stale_rep = json.loads(capsys.readouterr().out)
        assert stale_rep["ok"] is False and stale_rep["stale_cards"] == ["alpha-note.md"]
        assert any(issue["code"] == "STALE_SOURCE" for issue in stale_rep["issues"])
        assert main(["lint", "--config", str(toml_wiki)]) == 1
        assert "stale" in capsys.readouterr().out
    finally:
        srv.shutdown()
        srv.server_close()


def test_cli_lint_heal_and_ingest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import asyncio
    import importlib.util

    import uvicorn

    from yaw.cli import main
    from yaw.wiki import create_lm

    def _chat_resp(_turn: int, _payload: dict[str, Any]) -> tuple[int, str | dict[str, Any]]:
        return 200, tool_reply(
            "Abstain",
            [
                {
                    "name": "submit",
                    "args": {
                        "slug": "abstain",
                        "pref_label": "Abstain",
                        "scope": "none",
                        "alt_labels": "none",
                        "kind": "concept",
                        "body": "ABSTAIN",
                    },
                }
            ],
        )

    srv, _ = start_wire_replay_server(chat_responder=_chat_resp)
    try:
        ws = tmp_path / "ws"
        ws.mkdir()
        toml_path = _write_toml(
            ws, port=srv.server_port, wiki_root=".yaw/wiki", chunk_size=400, chunk_overlap=0, min_chunk_size=10
        )
        set_res = main(["config", "set", "paths.raw_root", ".yaw/raw", "--config", str(toml_path)])
        assert set_res == 0
        _ = capsys.readouterr()
        cfg = load_config(toml_path)
        assert (
            cfg.corpus_root is not None
            and cfg.wiki_root is not None
            and cfg.raw_root is not None
            and cfg.db_path is not None
        )
        cfg.corpus_root.mkdir(parents=True)
        cfg.wiki_root.mkdir(parents=True)
        cfg.raw_root.mkdir(parents=True)

        # 1. yaw ingest: Markdown, HTML, HTTP URL, and PDF guard
        src_md = tmp_path / "article.md"
        src_md.write_text("# Orbital Notes\nCryo valve pressure stays nominal.\n", encoding="utf-8")
        assert main(["ingest", str(src_md), "--config", str(toml_path), "--json"]) == 0
        md_res = json.loads(capsys.readouterr().out)
        assert md_res["watched"] is True
        md_target = Path(md_res["path"])
        assert md_target.parent == cfg.raw_root and md_target.name == "article.md"
        md_text = md_target.read_text(encoding="utf-8")
        assert "> Source:" in md_text and "> SHA-256:" in md_text and "Cryo valve pressure" in md_text

        src_html = tmp_path / "spec.html"
        src_html.write_text(
            "<html><head><title>Valve &amp; Spec</title><style>body{color:red}</style></head>"
            "<body><h1>Heading One</h1><p>First &amp; second paragraph.</p>"
            "<script>alert('ignore')</script><ul><li>Item A</li></ul></body></html>",
            encoding="utf-8",
        )
        assert main(["ingest", str(src_html), "--slug", "custom-spec", "--config", str(toml_path), "--json"]) == 0
        html_res = json.loads(capsys.readouterr().out)
        html_text = Path(html_res["path"]).read_text(encoding="utf-8")
        assert html_res["title"] == "Valve & Spec"
        assert "First & second paragraph." in html_text
        assert "alert('ignore')" not in html_text and "color:red" not in html_text

        class _DocHandler(BaseHTTPRequestHandler):
            @override
            def log_message(self, format: str, *args: Any) -> None:
                _ = (format, args)

            def do_GET(self) -> None:
                raw = b"<html><title>Remote Doc</title><body><p>Remote booster telemetry.</p></body></html>"
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        doc_srv = ThreadingHTTPServer(("127.0.0.1", 0), _DocHandler)
        threading.Thread(target=doc_srv.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{doc_srv.server_port}/notes/booster.html"
            assert main(["ingest", url, "--config", str(toml_path), "--json"]) == 0
            url_res = json.loads(capsys.readouterr().out)
            url_text = Path(url_res["path"]).read_text(encoding="utf-8")
            assert f"> Source: {url}" in url_text and "Remote booster telemetry." in url_text
        finally:
            doc_srv.shutdown()
            doc_srv.server_close()

        src_pdf = tmp_path / "manual.pdf"
        src_pdf.write_bytes(b"%PDF-1.4\n")
        orig_find_spec = importlib.util.find_spec

        def _no_pypdf(name: str, package: str | None = None) -> Any:
            if name == "pypdf":
                return None
            return orig_find_spec(name, package)

        monkeypatch.setattr(importlib.util, "find_spec", _no_pypdf)
        assert main(["ingest", str(src_pdf), "--config", str(toml_path), "--json"]) == 1
        assert "[INVALID_INPUT]" in json.loads(capsys.readouterr().err)["error"]
        monkeypatch.undo()

        # 2. yaw lint --fix requires daemon when stopped and delegates to /_internal/heal when running;
        # deprecated --heal flag must be rejected atomically with exit code 2
        alpha = cfg.corpus_root / "alpha.md"
        alpha.write_text("# Alpha Spec\nOrbital booster calibration note.\n", encoding="utf-8")
        _index_corpus(cfg)
        with contextlib.closing(open_readonly_db(cfg.db_path)) as conn:
            idx = build_retrieval_index(conn, expected_embedding_model=cfg.embedding_model)
            alpha_pos = next(p for p in range(idx.size) if idx.rel_path_at(p) == "alpha.md")
            ptr = fetch_chunk_pointers(conn, idx, [alpha_pos])[alpha_pos]
        write_wiki_card(
            cfg.wiki_root,
            slug="alpha-note",
            title="Alpha Note",
            body="Summary citing alpha.md.",
            sources=(
                WikiCardSource(
                    rel_path=ptr.rel_path, start_line=ptr.start_line, end_line=ptr.end_line, source_hash=ptr.source_hash
                ),
            ),
        )
        alpha.write_text("# Alpha Spec\nDrifted on disk.\n", encoding="utf-8")

        assert main(["lint", "--heal", "--config", str(toml_path)]) == 2
        _ = capsys.readouterr()
        assert main(["lint", "--fix", "--config", str(toml_path), "--json"]) == 1
        assert "[NOT_READY]" in json.loads(capsys.readouterr().err)["error"]

        with acquire_daemon_control(cfg) as (file_lock, token):
            loop_ready = threading.Event()
            stop_box: dict[str, Any] = {}

            def _serve() -> None:
                async def _run() -> None:
                    async with runtime_lifespan(
                        cfg,
                        live=True,
                        wait_for_ready=True,
                        embed_fn=OpenAIBatchEmbedder(cfg),
                        lm=create_lm(cfg),
                        file_lock=file_lock,
                    ) as rt:
                        _, app = create_mcp_app(rt=rt, control_token=token)
                        uv_srv = uvicorn.Server(
                            uvicorn.Config(app, host="127.0.0.1", port=cfg.http_port, log_level="error", lifespan="on")
                        )
                        stop_box["srv"] = uv_srv
                        loop_ready.set()
                        await uv_srv.serve()

                asyncio.run(_run())

            t_http = threading.Thread(target=_serve, daemon=True)
            t_http.start()
            try:
                assert loop_ready.wait(timeout=10.0)
                _wait_cli_daemon_ready(cfg.http_port)
                assert main(["lint", "--fix", "--max-cards", "2", "--config", str(toml_path), "--json"]) == 0
                heal_out = json.loads(capsys.readouterr().out)
                assert "alpha-note.md" in heal_out["stale_cards"]
                assert "alpha-note.md" in heal_out["queued"]
            finally:
                if "srv" in stop_box:
                    stop_box["srv"].should_exit = True
                t_http.join(timeout=10.0)
    finally:
        srv.shutdown()
        srv.server_close()


def test_cli_ingest_warns_when_raw_root_unset(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from yaw.cli import main

    ws = tmp_path / "ws_no_raw"
    ws.mkdir()
    toml_path = _write_toml(ws, port=19999)
    src = tmp_path / "note.md"
    src.write_text("# Unwatched Note\nPlain text.\n", encoding="utf-8")
    assert main(["ingest", str(src), "--config", str(toml_path)]) == 0
    out_txt = capsys.readouterr().out
    assert "Warning: paths.raw_root is not configured" in out_txt
    assert main(["ingest", str(src), "--config", str(toml_path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["watched"] is False


def test_cli_ingest_html_tables_size_cap_and_pdf_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import importlib.util

    import yaw.cli.ingest as cli_ingest
    from yaw.cli import main
    from yaw.cli.ingest import convert_ingest_bytes
    from yaw.core import YawRuntimeError

    ws = tmp_path / "ingest_ws"
    ws.mkdir()
    toml_path = _write_toml(ws, port=free_port())
    main(["config", "set", "paths.raw_root", ".yaw/raw", "--config", str(toml_path)])
    _ = capsys.readouterr()

    table_html = tmp_path / "table.html"
    table_html.write_text(
        "<html><title>Matrix</title><body><table>"
        "<tr><th>Name</th><th>Role</th></tr>"
        "<tr><td>Alice</td><td>Admin</td></tr>"
        "</table></body></html>",
        encoding="utf-8",
    )
    assert main(["ingest", str(table_html), "--config", str(toml_path), "--json"]) == 0
    table_res = json.loads(capsys.readouterr().out)
    table_md = Path(table_res["path"]).read_text(encoding="utf-8")
    assert "Name | Role" in table_md
    assert "Alice | Admin" in table_md
    assert "NameRole" not in table_md and "AliceAdmin" not in table_md

    # Size cap for both local file and HTTP URL
    monkeypatch.setattr(cli_ingest, "MAX_INGEST_BYTES", 64)
    big_file = tmp_path / "big.txt"
    big_file.write_text("a" * 65, encoding="utf-8")
    assert main(["ingest", str(big_file), "--config", str(toml_path), "--json"]) == 1
    assert "[INVALID_INPUT]" in json.loads(capsys.readouterr().err)["error"]

    class _BigHandler(BaseHTTPRequestHandler):
        @override
        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

        def do_GET(self) -> None:
            raw = b"b" * 128
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    big_srv = ThreadingHTTPServer(("127.0.0.1", 0), _BigHandler)
    threading.Thread(target=big_srv.serve_forever, daemon=True).start()
    try:
        assert (
            main(["ingest", f"http://127.0.0.1:{big_srv.server_port}/big.txt", "--config", str(toml_path), "--json"])
            == 1
        )
        assert "[INVALID_INPUT]" in json.loads(capsys.readouterr().err)["error"]
    finally:
        big_srv.shutdown()
        big_srv.server_close()

    # PDF subprocess TimeoutExpired wraps into INVALID_INPUT
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, _pkg=None: object() if name == "pypdf" else None)

    def _timeout_run(*_args: Any, **_kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd="pypdf", timeout=30)

    monkeypatch.setattr(subprocess, "run", _timeout_run)
    with pytest.raises(YawRuntimeError, match="Timed out extracting PDF text") as exc_pdf:
        convert_ingest_bytes(b"%PDF-1.4\n", ".pdf", "application/pdf")
    assert exc_pdf.value.code == "INVALID_INPUT"
