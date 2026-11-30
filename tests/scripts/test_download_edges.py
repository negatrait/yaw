"""Downloader network fallback and CLI contracts over loopback and real files."""

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TypedDict, override

import pytest

import scripts.download_datasets as download_datasets
from yaw.datasets import (
    DATASET_REGISTRY,
    document_shard_path,
    load_dataset_bundle,
    prepare_dataset_bundle,
    prepare_sharded_dataset_bundle,
)


class DownloadState(TypedDict):
    requests: list[str]
    fail_all: bool
    payload: bytes


@pytest.fixture
def downloader():
    return download_datasets


@pytest.fixture
def download_server():
    state: DownloadState = {"requests": [], "fail_all": False, "payload": b"x" * (1024 * 1024 + 123)}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            state["requests"].append(self.path)
            if state["fail_all"] or self.path.startswith("/primary"):
                self.send_error(503)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(state["payload"])))
            self.end_headers()
            self.wfile.write(state["payload"])

        @override
        def log_message(self, format: str, *args: object) -> None:
            _ = format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield state, f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_download_fallback_streams_complete_bytes_and_force_replaces_atomically(tmp_path, downloader, download_server):
    state, url = download_server
    target = downloader.download_dataset_file(
        "sample.json", tmp_path, hf_base_url=url + "/primary", upstream_base_url=url + "/fallback"
    )
    assert target.read_bytes() == state["payload"]
    assert state["requests"] == ["/primary/sample.json", "/fallback/sample.json"]
    assert not target.with_suffix(".json.tmp").exists()
    downloader.download_dataset_file(
        "sample.json", tmp_path, hf_base_url=url + "/primary", upstream_base_url=url + "/fallback"
    )
    assert len(state["requests"]) == 2
    state["payload"] = b"replacement"
    downloader.download_dataset_file(
        "sample.json", tmp_path, force=True, hf_base_url=url + "/primary", upstream_base_url=url + "/fallback"
    )
    assert target.read_bytes() == b"replacement"


def test_failed_download_preserves_previous_target_and_removes_temporary_file(tmp_path, downloader, download_server):
    state, url = download_server
    state["fail_all"] = True
    target = tmp_path / "sample.json"
    target.write_bytes(b"original")
    temporary = tmp_path / "sample.json.tmp"
    temporary.write_bytes(b"incomplete")
    with pytest.raises(RuntimeError, match="Could not download.*any source"):
        downloader.download_dataset_file(
            "sample.json", tmp_path, force=True, hf_base_url=url + "/primary", upstream_base_url=url + "/fallback"
        )
    assert target.read_bytes() == b"original"
    assert not temporary.exists()
    assert len(state["requests"]) == 2


def test_download_rejects_path_traversal_and_honors_disabled_github_fallback(tmp_path, downloader, download_server):
    state, url = download_server
    for bad_name in ("", ".", "..", "../secret.json", "sub/file.json", "sub\\file.json"):
        with pytest.raises(ValueError, match="single file name"):
            downloader.download_dataset_file(bad_name, tmp_path)

    # nq_rear.json sets allow_upstream_github_fallback = false in baselines.json
    with pytest.raises(RuntimeError, match="Could not download.*any source"):
        downloader.download_dataset_file(
            "nq_rear.json", tmp_path, hf_base_url=url + "/primary", upstream_base_url=url + "/fallback"
        )
    assert state["requests"] == ["/primary/nq_rear.json"]


@pytest.mark.parametrize(
    "mode",
    ["check-valid", "check-invalid", "single-local", "erb-local", "alias-rejected", "source-dir-retired"],
)
def test_downloader_cli_reports_real_bundle_integrity_and_retires_source_dir(tmp_path, downloader, mode):
    inputs, prepared = tmp_path / "inputs", tmp_path / "prepared"
    inputs.mkdir()
    qp, cp = inputs / "q.json", inputs / "c.json"
    qp.write_text('[{"question":"Source","answer":"Original"}]', encoding="utf-8")
    cp.write_text('[{"idx":"d1","title":"Original","text":"Content"}]', encoding="utf-8")
    if mode.startswith("check"):
        for dataset in DATASET_REGISTRY:
            prepare_dataset_bundle(dataset, cp, qp, prepared)
    if mode == "check-invalid":
        (prepared / "sample/evaluation/questions.json").write_text("invalid", encoding="utf-8")

    arguments = ["--dest", str(prepared)]
    if mode.startswith("check"):
        arguments += ["--dataset", "all", "--check"]
    elif mode == "single-local":
        arguments += ["--dataset", "nq", "--corpus", str(cp), "--questions", str(qp)]
    elif mode == "erb-local":
        arguments += ["--dataset", "enterprise_rag_bench_dev", "--corpus", str(cp), "--questions", str(qp)]
    elif mode == "alias-rejected":
        arguments += ["--dataset", "naturalquestions"]
    else:
        arguments += ["--dataset", "nq", "--source-dir", str(inputs)]

    result = subprocess.run(
        [sys.executable, downloader.__file__, *arguments],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        timeout=60,
    )
    expect_fail = mode in ("check-invalid", "alias-rejected", "source-dir-retired")
    assert (result.returncode != 0) == expect_fail, result.stdout + result.stderr
    if mode == "check-invalid":
        assert "[FAIL] sample" in result.stdout
    elif not expect_fail:
        assert "[OK]" in result.stdout
    if mode == "single-local":
        manifest = json.loads((prepared / "nq" / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["version"] == 2
        doc_rel = manifest["documents"][0]["path"]
        assert doc_rel == "documents/d1.md"
        assert (prepared / "nq" / doc_rel).read_text(encoding="utf-8") == "# Original\n\nContent\n"
    elif mode == "erb-local":
        manifest = json.loads((prepared / "enterprise_rag_bench_dev" / "manifest.json").read_text(encoding="utf-8"))
        doc_rel = manifest["documents"][0]["path"]
        assert doc_rel == document_shard_path("d1", sharded=True)
        assert (prepared / "enterprise_rag_bench_dev" / doc_rel).is_file()


def test_standard_download_uses_tempdir_with_zero_persisted_json_sources(tmp_path, downloader, monkeypatch):
    state: dict[str, bytes] = {
        "sample.json": b'[{"question": "Q?", "answer": "A"}]',
        "sample_corpus.json": b'[{"idx": "s1", "title": "T", "text": "Body"}]',
    }

    class JsonHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            name = self.path.rsplit("/", 1)[-1]
            if name not in state:
                self.send_error(404)
                return
            payload = state[name]
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        @override
        def log_message(self, format: str, *args: object) -> None:
            _ = format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), JsonHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}"
        monkeypatch.setattr(downloader, "HF_BASE_URL", url)
        monkeypatch.setattr(downloader, "UPSTREAM_DATASET_BASE_URL", url)
        dest = tmp_path / "dest"
        downloader.main(["--dataset", "sample", "--dest", str(dest)])
        bundle = load_dataset_bundle(dest / "sample")
        assert len(bundle.documents) == 1
        assert not (dest / "sources").exists()
        assert list(dest.glob("*.json")) == []
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_erb_streaming_partition_max_distractors_and_prune(tmp_path, downloader, monkeypatch):
    dest = tmp_path / "dest"
    # Pre-create sibling bench bundle so --prune behavior is verified
    prepare_sharded_dataset_bundle(
        "enterprise_rag_bench_bench",
        [{"idx": "old_b", "title": "Old", "text": "Old body"}],
        [{"id": "oq", "question": "Q?", "answer": "A"}],
        dest,
    )
    assert (dest / "enterprise_rag_bench_bench").is_dir()

    from yaw.datasets import dataset_spec

    quotas = dataset_spec("enterprise_rag_bench_dev")["category_quotas"]
    questions = []
    docs = []
    qid = 0
    for cat, (tr, va) in quotas.items():
        for _ in range(tr + va + 1):
            did = f"gold_{qid}"
            docs.append({"doc_id": did, "title": f"T{qid}", "content": f"Body {qid}", "source_type": "wiki"})
            questions.append(
                {
                    "question_id": f"q_{qid}",
                    "question": f"Question {qid}?",
                    "gold_answer": f"Ans {qid}",
                    "question_type": cat.lower().replace(" ", "_").replace("-", "_"),
                    "expected_doc_ids": [did],
                    "answer_facts": [f"fact_{qid}"],
                    "source_types": ["wiki"],
                }
            )
            qid += 1
    docs.extend(
        {"doc_id": f"dist_{i}", "title": f"D{i}", "content": f"Dist {i}", "source_type": "pdf"} for i in range(6)
    )

    class DummyProc:
        def __init__(self) -> None:
            self.stdout = None
            self.stderr = None

        def wait(self) -> int:
            return 0

    def fake_stream(_repo: str, _tmp: Path, *, hf_dataset_base_url: str | None = None):
        _ = hf_dataset_base_url
        return questions, iter(docs), DummyProc()

    monkeypatch.setattr(downloader, "_stream_erb_parquet", fake_stream)
    downloader.main(["--dataset", "enterprise_rag_bench_dev", "--dest", str(dest), "--max-distractors", "2", "--prune"])

    dev_bundle = load_dataset_bundle(dest / "enterprise_rag_bench_dev")
    # 162 dev questions (162 gold docs) + at most 2 distractors across dev+bench
    assert 162 <= len(dev_bundle.documents) <= 164
    assert not (dest / "enterprise_rag_bench_bench").exists()
    assert list(dest.rglob("*.parquet")) == []

    # Invalid flag combinations fail fast
    with pytest.raises(SystemExit):
        downloader.main(["--dataset", "nq", "--prune"])
    with pytest.raises(SystemExit):
        downloader.main(["--dataset", "enterprise_rag_bench_dev", "--max-distractors", "-1"])


def test_erb_parquet_helper_failure_raises_runtime_error_with_stderr(tmp_path, downloader, monkeypatch):
    class ParquetHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            payload = b"not-a-valid-parquet-payload"
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        @override
        def log_message(self, format: str, *args: object) -> None:
            _ = format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), ParquetHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}"
        dest = tmp_path / "dest"

        # 1. Real subprocess failure (invalid parquet bytes or offline uv) must raise RuntimeError,
        #    never ValueError("questions must not be empty").
        with pytest.raises(RuntimeError, match=r"Parquet streaming helper failed \(\d+\):"):
            downloader._prepare_erb_splits(["enterprise_rag_bench_dev"], dest, hf_dataset_base_url=url)

        # 2. Deterministic subprocess crash before emitting questions and mid-document-stream.
        real_popen = subprocess.Popen
        seen_cmds: list[list[str]] = []

        def popen_with_script(script_code: str):
            def _wrapped(cmd, *args, **kwargs):
                seen_cmds.append(list(cmd))
                return real_popen([sys.executable, "-c", script_code], *args, **kwargs)

            return _wrapped

        monkeypatch.setattr(
            downloader.subprocess,
            "Popen",
            popen_with_script("import sys; sys.stderr.write('early boom\\n'); sys.exit(5)"),
        )
        with pytest.raises(RuntimeError, match=r"Parquet streaming helper failed \(5\): .*early boom"):
            downloader._prepare_erb_splits(["enterprise_rag_bench_dev"], dest, hf_dataset_base_url=url)
        assert seen_cmds
        assert "fsspec" not in seen_cmds[0]
        assert "aiohttp" not in seen_cmds[0]

        mid_stream_script = (
            "import json, sys; "
            'sys.stdout.write(json.dumps({"t": "q", "r": {"question_id": "q1", "question": "Q?", '
            '"gold_answer": "A", "question_type": "basic", "expected_doc_ids": ["d1"], '
            '"answer_facts": ["f"], "source_types": ["wiki"]}}) + "\\n"); '
            'sys.stdout.write(json.dumps({"t": "d", "r": {"doc_id": "d1", "title": "T", '
            '"content": "Body", "source_type": "wiki"}}) + "\\n"); '
            "sys.stdout.flush(); "
            "sys.stderr.write('mid-doc boom\\n'); "
            "sys.exit(9)"
        )
        monkeypatch.setattr(downloader.subprocess, "Popen", popen_with_script(mid_stream_script))
        with pytest.raises(RuntimeError, match=r"Parquet streaming helper failed \(9\): .*mid-doc boom"):
            downloader._prepare_erb_splits(["enterprise_rag_bench_dev"], dest, hf_dataset_base_url=url)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
