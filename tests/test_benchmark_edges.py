"""Benchmark input, fingerprinting, embedding stability, and loopback integration tests."""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import dspy
import numpy as np
import pytest
from openai import AuthenticationError

import scripts.benchmark as benchmark
from tests.wire_replay import load_wire_template, start_wire_replay_server, tool_reply
from yaw.core import YawConfig, YawRuntimeError
from yaw.datasets import prepare_dataset_bundle, select_disjoint_dev_indices
from yaw.pipeline import list_user_tables
from yaw.retrieval import open_readonly_db
from yaw.wiki import create_lm

_CHUNK_ID_RE = re.compile(r"\[chunk_id=(\d+)\]")


def _wire_turn_usage() -> tuple[int, int, int]:
    usage = load_wire_template("chat_tool_call.json")["usage"]
    return int(usage["prompt_tokens"]), int(usage["completion_tokens"]), int(usage["total_tokens"])


@pytest.fixture(scope="module")
def _benchmark_wire_server():
    def _chat_responder(_turn_idx: int, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        assert body["model"] == "gemma-4-e4b"
        messages = body.get("messages", [])
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        user_text = " ".join(str(m.get("content", "")) for m in messages if m.get("role") == "user")
        if not tool_msgs:
            q_match = re.search(r"\[\[ ## question ## \]\]\s*(.+?)(?:\n\[\[|\Z)", user_text, re.DOTALL)
            query_str = q_match.group(1).strip() if q_match else user_text.strip()
            return 200, tool_reply(
                "Search corpus passages.",
                [{"name": "search_passages", "args": {"query": query_str, "top_k": 5}}],
            )
        tool_blob = "\n".join(str(m.get("content", "")) for m in tool_msgs)
        cids = _CHUNK_ID_RE.findall(tool_blob)
        cite_suffix = f" [chunk_id={cids[0]}]" if cids else ""
        low_blob = tool_blob.lower()
        if "cambridge" in low_blob and "turing" in low_blob:
            ans = "Cambridge"
        elif "ada wrote notes" in low_blob or "ada" in low_blob:
            ans = "Ada"
        else:
            ans = "Insufficient references in corpus"
        return 200, tool_reply(
            "Submit grounded answer.", [{"name": "submit", "args": {"answer": f"{ans}{cite_suffix}"}}]
        )

    server, state = start_wire_replay_server(
        chat_responder=_chat_responder,
        embed_dim=64,
        expected_auth="benchmark-key",
    )
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def benchmark_inference_server(_benchmark_wire_server: dict[str, Any]):
    _benchmark_wire_server["requests"].clear()
    yield str(_benchmark_wire_server["base_url"]), _benchmark_wire_server["requests"]


@pytest.fixture(scope="module")
def _notes_bundle_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("notes_bundle")
    doc_row = {"idx": "notes", "title": "Notes", "text": "Ada wrote Notes."}
    cp, qp = root / "corpus.json", root / "qa.json"
    cp.write_text(json.dumps([doc_row]), encoding="utf-8")
    qp.write_text(
        json.dumps(
            [{"question": "Who wrote Notes?", "answer": "Ada", "paragraphs": [{**doc_row, "is_supporting": True}]}]
        ),
        encoding="utf-8",
    )
    ds_root = root / "datasets"
    prepare_dataset_bundle("sample", cp, qp, ds_root)
    return ds_root


def _seed_notes_ws(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    base_url: str,
    bundle_dir: Path,
    *,
    toml_prefix: str = "",
) -> None:
    monkeypatch.setattr(benchmark, "PROJECT_ROOT", root)
    monkeypatch.setenv("YAW_API_KEY", "benchmark-key")
    shutil.copytree(bundle_dir, root / "outputs" / "datasets")
    (root / "yaw.toml").write_text(
        f'{toml_prefix}[inference]\nbase_url = "{base_url}"\nembedding_model = "embeddinggemma-2"\n'
        'qa_model = "gemma-4-e4b"\n[ingestion]\nmin_chunk_size = 10\n',
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("  Ada ", "Ada"), ('Answer: "Ada"', "Ada"), ("Answer: distractor Answer: 'Ada'", "Ada"), ("", "")],
)
def test_qa_answer_cleanup_preserves_only_the_final_answer(raw: str, expected: str) -> None:
    assert benchmark.clean_qa_answer(raw) == expected


@pytest.mark.parametrize(
    ("sample", "expected"),
    [
        ({"reference": "Ada"}, ["Ada"]),
        ({"gold_ans": "Ada", "answer_aliases": ["Lovelace", "Ada"]}, ["Ada", "Lovelace"]),
        ({"obj": "Ada", "possible_answers": '["Lovelace"]', "o_aliases": "not JSON"}, ["Ada", "Lovelace", "not JSON"]),
        ({"obj": "Ada", "possible_answers": ["Lovelace"], "o_aliases": 3}, ["Ada", "Lovelace", "3"]),
        ({"answer": [3, "3"], "answer_aliases": [3]}, ["3"]),
    ],
)
def test_answer_variants_keep_aliases_ordered_and_deduplicated(sample: dict[str, Any], expected: list[str]) -> None:
    assert benchmark.get_gold_answers([sample]) == [expected]


@pytest.mark.parametrize("sample", [{}, {"answer": None}])
def test_absent_or_null_answers_are_rejected(sample: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="answer|Answer"):
        benchmark.get_gold_answers([sample])


def test_benchmark_config_fingerprint_is_deterministic_and_tracks_live_fields(tmp_path: Path) -> None:
    base = YawConfig(workspace_root=tmp_path)
    fp_base = benchmark.benchmark_config_fingerprint(base)
    assert len(fp_base) == 64
    assert fp_base == benchmark.benchmark_config_fingerprint(YawConfig(workspace_root=tmp_path))

    mutations = [
        replace(base, corpus_root=tmp_path / "other_corpus"),
        replace(base, wiki_root=tmp_path / "wiki"),
        replace(base, included_patterns=("*.md",)),
        replace(base, excluded_patterns=(".git/*",)),
        replace(base, chunk_size=500),
        replace(base, chunk_overlap=50),
        replace(base, min_chunk_size=25),
        replace(base, embedding_model="other-embed"),
        replace(base, embedding_task_mode="search"),
        replace(base, qa_model="other-qa"),
        replace(base, max_output_tokens=2048),
        replace(base, react_max_iters=4),
    ]
    for mutated in mutations:
        assert benchmark.benchmark_config_fingerprint(mutated) != fp_base


def test_integrity_gate_preserves_provider_errors_and_respects_retrieval_only_mode() -> None:
    records = [
        {"answer": "Ada", "retrieved_chunk_ids": []},
        {"answer": "", "retrieved_chunk_ids": []},
    ]

    def evaluate(include_qa: bool) -> list[str]:
        return benchmark.check_benchmark_integrity(
            records,
            extraction_errors=["source failed"],
            qa_errors=["reader failed"],
            graph_info={"num_passage_nodes": 0},
            expected_doc_count=1,
            include_qa=include_qa,
        )

    errors = evaluate(True)
    assert len(errors) == 6
    assert "extraction_llm: source failed" in errors
    assert "qa_llm: reader failed" in errors
    assert "Question 2: empty QA answer" in errors
    assert any("No chunks indexed" in error for error in errors)
    assert any("empty retrieval results" in error for error in errors)

    retrieval_only = evaluate(False)
    assert len(retrieval_only) == 4
    assert not any("qa_llm" in error or "empty QA answer" in error for error in retrieval_only)


def test_qa_only_datasets_return_none_for_gold_docs() -> None:
    sample = {"question": "Who?", "answer": "absent", "document": {"id": "doc"}}
    corpus = [
        {"idx": "other_1", "title": "Other", "text": "Not part of this document"},
        {"idx": "doc_1", "title": "First", "text": "Original context"},
    ]
    assert benchmark.get_gold_docs([sample], "lveval") is None
    assert benchmark.get_gold_docs([sample], "narrativeqa", corpus) is None


def test_dataset_loading_requires_prepared_bundle_and_preserves_source_files(tmp_path: Path) -> None:
    corpus, qa = tmp_path / "corpus.json", tmp_path / "questions.json"
    corpus.write_text(json.dumps([{"title": "Title", "text": "Body"}]), encoding="utf-8")
    qa.write_text(json.dumps([{"question": "Who?", "answer": "Ada"}]), encoding="utf-8")
    original = corpus.read_bytes(), qa.read_bytes()
    with pytest.raises(FileNotFoundError):
        benchmark.load_dataset_files("sample", tmp_path)
    prepare_dataset_bundle("sample", corpus, qa, tmp_path)
    samples, rows = benchmark.load_dataset_files("sample", tmp_path)
    assert samples == json.loads(qa.read_text(encoding="utf-8"))
    assert rows[0]["title"] == "Title" and rows[0]["text"] == "Body"
    assert (corpus.read_bytes(), qa.read_bytes()) == original
    with pytest.raises(ValueError):
        benchmark.load_dataset_files("sample", tmp_path, max_queries=0)


@pytest.mark.parametrize("mode", ["search", "distinct-titled"])
def test_embedding_verification_compares_all_active_roles_under_reordering(mode: str) -> None:
    def embed(texts: list[str]) -> np.ndarray:
        return np.array(
            [[byte + 1 for byte in hashlib.sha256(text.encode()).digest()[:8]] for text in texts],
            dtype=np.float32,
        )

    probes = benchmark.verify_embeddings(
        embed,
        ["Who wrote Notes?", "Who was Ada?"],
        ["Notes\nAda wrote Notes."],
        task_mode=mode,
    )
    expected = ["query", "document"] if mode == "search" else ["query", "fact_query", "document", "titled_document"]
    assert [probe["role"] for probe in probes] == expected
    assert all(probe["repeats"] == 5 and probe["dimensions"] == 8 for probe in probes)
    assert all(probe["min_pairwise_cosine"] == pytest.approx(1.0) for probe in probes)


def test_embedding_verification_rejects_changed_vectors_for_identical_inputs() -> None:
    calls = 0

    def changing_embed(texts: list[str]) -> np.ndarray:
        nonlocal calls
        calls += 1
        return np.tile(np.array([1.0 if calls % 2 else -1.0, 0.0], dtype=np.float32), (len(texts), 1))

    with pytest.raises(RuntimeError, match="embeddings are unstable"):
        benchmark.verify_embeddings(changing_embed, ["question"], ["document"])


@pytest.mark.parametrize("include_qa", [False, True])
def test_full_native_benchmark_reports_real_ingestion_retrieval_and_restart_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, benchmark_inference_server, include_qa: bool
) -> None:
    base_url, requests = benchmark_inference_server
    monkeypatch.setattr(benchmark, "PROJECT_ROOT", tmp_path)
    corpus, qa = tmp_path / "corpus.json", tmp_path / "qa.json"
    corpus.write_text(json.dumps([{"idx": "notes", "title": "Notes", "text": "Ada wrote Notes."}]), encoding="utf-8")
    qa.write_text("[]", encoding="utf-8")
    prepare_dataset_bundle("musique", corpus, qa, tmp_path / "outputs/datasets")
    config = YawConfig(
        workspace_root=tmp_path,
        base_url=base_url,
        api_key="benchmark-key",
        embedding_model="embeddinggemma-2",
        qa_model="gemma-4-e4b",
        min_chunk_size=10,
    )

    def run(report: dict[str, Any]) -> None:
        benchmark.run_yaw_benchmark(
            dataset="musique",
            document_ids=["notes"],
            queries=["Who wrote Notes?"],
            gold_docs=[["Notes\nAda wrote Notes."]],
            gold_answers=[["Ada"]],
            config=config,
            include_qa=include_qa,
            compiled_program=None,
            index_dir=tmp_path / "index",
            report=report,
        )

    report: dict[str, Any] = {}
    run(report)
    assert not (tmp_path / "index" / "corpus").exists()
    assert report["graph"]["num_passage_nodes"] == 1
    assert report["graph"]["num_indexed_docs"] == 1
    assert report["graph"]["num_wiki_docs"] == 0
    assert report["integrity"]["passed"] is True
    metrics = report["evaluation_metrics"]
    assert metrics["hipporag"]["retrieval"]["Recall@1"] == 1.0
    assert metrics["standard_dpr"]["retrieval"]["Recall@1"] == 1.0
    if include_qa:
        p_turn, c_turn, t_turn = _wire_turn_usage()
        qa_block = metrics["hipporag"]["qa"]
        assert set(qa_block) == {
            "ExactMatch",
            "F1",
            "total_episode_tokens",
            "total_prompt_tokens",
            "total_completion_tokens",
            "mean_turns",
        }
        assert qa_block["ExactMatch"] == 1.0
        assert qa_block["F1"] == 1.0
        assert qa_block["total_prompt_tokens"] == 2 * p_turn
        assert qa_block["total_completion_tokens"] == 2 * c_turn
        assert qa_block["total_episode_tokens"] == 2 * t_turn
        assert qa_block["mean_turns"] > 0
        assert report["records"][0]["prompt_tokens"] == 2 * p_turn
        assert report["records"][0]["completion_tokens"] == 2 * c_turn
        assert report["records"][0]["total_tokens"] == 2 * t_turn
        assert report["records"][0]["turns"] > 0
    else:
        assert metrics["hipporag"]["qa"] is None
    assert len(report["records"]) == 1
    assert report["records"][0]["retrieved_chunk_ids"]
    assert report["records"][0]["qa_evidence"] == ["# Notes\n\nAda wrote Notes."]
    db_file = tmp_path / "index" / "yaw.db"
    assert db_file.is_file()
    with contextlib.closing(open_readonly_db(db_file)) as conn:
        assert list_user_tables(conn) == ("chunk_fts", "chunk_vocab", "chunks", "citation_graph", "embedding_meta")

    req_idx_before = len(requests)
    resumed: dict[str, Any] = {}
    run(resumed)
    new_embed_inputs = [
        inp
        for route, _, body in requests[req_idx_before:]
        if route == "/v1/embeddings" and body is not None
        for inp in ([body["input"]] if isinstance(body["input"], str) else body["input"])
    ]
    assert not any(s.startswith("title: ") for s in new_embed_inputs)
    assert resumed["evaluation_metrics"] == metrics


@pytest.mark.parametrize(
    ("mode", "authorized"),
    [("embeddings", True), ("embeddings", False), ("retrieval", True), ("all", True)],
)
def test_benchmark_main_persists_success_or_failure_with_disjoint_probe_queries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, benchmark_inference_server, mode: str, authorized: bool
) -> None:
    base_url, requests = benchmark_inference_server
    monkeypatch.setattr(benchmark, "PROJECT_ROOT", tmp_path)
    secret = "benchmark-key" if authorized else "wrong-key"
    monkeypatch.setenv("YAW_API_KEY", secret)
    (tmp_path / "yaw.toml").write_text(
        f'[inference]\nbase_url = "{base_url}"\nembedding_model = "embeddinggemma-2"\nqa_model = "gemma-4-e4b"\n'
        "[ingestion]\nchunk_size = 96\nchunk_overlap = 16\nmin_chunk_size = 30\n",
        encoding="utf-8",
    )
    data = tmp_path / "outputs" / "datasets"
    data.mkdir(parents=True)
    text = "Alan Turing worked in Cambridge. " * 7
    paragraph = {"title": "Alan Turing", "text": text, "is_supporting": True}
    (data / "sample.json").write_text(
        json.dumps(
            [
                {"question": "First question?", "answer": "Cambridge", "paragraphs": [paragraph]},
                {"question": "Where did Alan Turing work?", "answer": "Cambridge", "paragraphs": [paragraph]},
            ]
        ),
        encoding="utf-8",
    )
    (data / "sample_corpus.json").write_text(json.dumps([paragraph]), encoding="utf-8")
    prepare_dataset_bundle("sample", data / "sample_corpus.json", data / "sample.json", data)

    def run() -> dict[str, Any]:
        return benchmark.main(
            dataset="sample",
            mode=mode,
            max_queries=1,
            index_queries=1,
            query_offset=1,
            fresh_index=True,
        )

    if authorized:
        result = run()
        assert result["status"] == "passed"
        assert result["query_offset"] == 1
        assert result["num_queries"] == 1
        report_path = next((tmp_path / "outputs" / "benchmarks").glob("run-sample-*/report.json"))
        serialized = report_path.read_text(encoding="utf-8")
        assert secret not in serialized
        assert json.loads(serialized) == result
        assert requests and all(auth == "Bearer benchmark-key" for _, auth, _ in requests)
        if mode == "embeddings":
            assert len(result["embedding_probes"]) == 4
            assert result["embedding_probes"][0]["inputs"][0].endswith("Where did Alan Turing work?")
            assert {route for route, _, _ in requests} == {"/v1/embeddings"}
        elif mode == "retrieval":
            assert not (Path(result["index_dir"]) / "corpus").exists()
            assert result["graph"]["num_indexed_docs"] == 1
            assert result["integrity"]["passed"] is True
            assert result["evaluation_metrics"]["hipporag"]["retrieval"]["Recall@1"] == 1.0
            assert result["evaluation_metrics"]["hipporag"]["qa"] is None
            assert {route for route, _, _ in requests} == {"/v1/embeddings"}
        else:
            _, _, t_turn = _wire_turn_usage()
            assert not (Path(result["index_dir"]) / "corpus").exists()
            assert len(result["embedding_probes"]) == 4
            assert result["graph"]["num_indexed_docs"] == 1
            assert result["graph"]["num_wiki_docs"] == 0
            assert result["integrity"]["passed"] is True
            assert result["evaluation_metrics"]["hipporag"]["retrieval"]["Recall@1"] == 1.0
            assert result["evaluation_metrics"]["hipporag"]["qa"]["ExactMatch"] == 1.0
            assert result["evaluation_metrics"]["hipporag"]["qa"]["F1"] == 1.0
            assert result["evaluation_metrics"]["hipporag"]["qa"]["total_episode_tokens"] == 2 * t_turn
            assert result["records"][0]["answer"] == "Cambridge"
            assert {route for route, _, _ in requests} == {"/v1/embeddings", "/v1/chat/completions"}
            with contextlib.closing(open_readonly_db(Path(result["index_dir"]) / "yaw.db")) as conn:
                assert list_user_tables(conn) == (
                    "chunk_fts",
                    "chunk_vocab",
                    "chunks",
                    "citation_graph",
                    "embedding_meta",
                )
                assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] > 1
    else:
        with pytest.raises(AuthenticationError):
            run()
        report_path = next((tmp_path / "outputs" / "benchmarks").glob("run-sample-*/report.json"))
        serialized = report_path.read_text(encoding="utf-8")
        assert secret not in serialized
        result = json.loads(serialized)
        assert result["status"] == "failed"
        assert "AuthenticationError" in result["error"]
        assert result["elapsed_seconds"] >= 0


def test_run_yaw_benchmark_and_main_fail_fast_on_qa_runtime_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _notes_bundle_dir: Path
) -> None:
    server, state = start_wire_replay_server(
        embed_dim=4,
        embed_vec_fn=lambda _t: [1.0, 0.0, 0.0, 0.0],
        chat_responder=lambda _i, _p: (
            200,
            tool_reply("Submit ungrounded id.", [{"name": "submit", "args": {"answer": "Ada [chunk_id=999999]"}}]),
        ),
    )
    try:
        base_url = str(state["base_url"])
        _seed_notes_ws(tmp_path, monkeypatch, base_url, _notes_bundle_dir)
        config = YawConfig(
            workspace_root=tmp_path,
            base_url=base_url,
            api_key="benchmark-key",
            embedding_model="embeddinggemma-2",
            qa_model="gemma-4-e4b",
            min_chunk_size=10,
        )
        with pytest.raises(YawRuntimeError, match="ungrounded chunk_id=999999"):
            benchmark.run_yaw_benchmark(
                dataset="sample",
                document_ids=["notes"],
                queries=["Who wrote Notes?"],
                gold_docs=[["Notes\nAda wrote Notes."]],
                gold_answers=[["Ada"]],
                config=config,
                include_qa=True,
                index_dir=tmp_path / "index",
                report={},
            )

        with pytest.raises(YawRuntimeError, match="ungrounded chunk_id=999999"):
            benchmark.main(dataset="sample", mode="eval", max_queries=1, fresh_index=True)
        report_path = next((tmp_path / "outputs" / "benchmarks").glob("run-sample-*/report.json"))
        saved = json.loads(report_path.read_text(encoding="utf-8"))
        assert saved["status"] == "failed"
        assert "YawRuntimeError" in saved["error"]
    finally:
        server.shutdown()
        server.server_close()


def test_benchmark_main_fails_fast_when_integrity_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, benchmark_inference_server
) -> None:
    base_url, _ = benchmark_inference_server
    monkeypatch.setattr(benchmark, "PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("YAW_API_KEY", "benchmark-key")
    (tmp_path / "yaw.toml").write_text(
        f'[inference]\nbase_url = "{base_url}"\nembedding_model = "embeddinggemma-2"\nqa_model = "gemma-4-e4b"\n'
        "[ingestion]\nmin_chunk_size = 10\n",
        encoding="utf-8",
    )
    corpus, qa = tmp_path / "corpus.json", tmp_path / "qa.json"
    blank_doc = {"idx": "blank", "title": "", "text": "   "}
    corpus.write_text(json.dumps([blank_doc]), encoding="utf-8")
    qa.write_text(
        json.dumps([{"question": "Who?", "answer": "Ada", "paragraphs": [{**blank_doc, "is_supporting": True}]}]),
        encoding="utf-8",
    )
    prepare_dataset_bundle("sample", corpus, qa, tmp_path / "outputs/datasets")

    with pytest.raises(RuntimeError, match="Benchmark integrity failed"):
        benchmark.main(dataset="sample", mode="retrieval", max_queries=1, fresh_index=True)
    report_path = next((tmp_path / "outputs" / "benchmarks").glob("run-sample-*/report.json"))
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved["status"] == "failed"
    assert saved["integrity"]["passed"] is False
    assert "Benchmark integrity failed" in saved["error"]


def test_benchmark_main_shares_index_across_react_iters_and_ignores_toml_wiki_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, benchmark_inference_server, _notes_bundle_dir: Path
) -> None:
    base_url, requests = benchmark_inference_server
    toml_wiki = tmp_path / "toml_wiki"
    toml_wiki.mkdir()
    (toml_wiki / "toml_card.md").write_text("# TOML Card\n\nIgnored unless --wiki-root.\n", encoding="utf-8")
    explicit_wiki = tmp_path / "explicit_wiki"
    explicit_wiki.mkdir()
    (explicit_wiki / "ada_card.md").write_text("# Ada Card\n\nAda wrote Notes.\n", encoding="utf-8")
    _seed_notes_ws(tmp_path, monkeypatch, base_url, _notes_bundle_dir, toml_prefix='[paths]\nwiki_root = "toml_wiki"\n')

    res_6 = benchmark.main(dataset="sample", mode="eval", max_queries=1, react_max_iters=6)
    assert res_6["wiki_root"] is None
    assert res_6["react_max_iters"] == 6
    assert res_6["graph"]["num_indexed_docs"] == 1
    assert res_6["graph"]["num_wiki_docs"] == 0

    req_before_20 = len(requests)
    res_20 = benchmark.main(dataset="sample", mode="eval", max_queries=1, react_max_iters=20)
    assert res_20["wiki_root"] is None
    assert res_20["react_max_iters"] == 20
    assert res_20["index_dir"] == res_6["index_dir"]
    new_embed_inputs = [
        inp
        for route, _, body in requests[req_before_20:]
        if route == "/v1/embeddings" and body is not None
        for inp in ([body["input"]] if isinstance(body["input"], str) else body["input"])
    ]
    assert not any(s.startswith("title: ") for s in new_embed_inputs)

    res_wiki = benchmark.main(dataset="sample", mode="eval", max_queries=1, wiki_root=explicit_wiki, react_max_iters=6)
    assert res_wiki["wiki_root"] == str(explicit_wiki.resolve())
    assert res_wiki["index_dir"] != res_6["index_dir"]
    assert res_wiki["graph"]["num_indexed_docs"] == 1
    assert res_wiki["graph"]["num_wiki_docs"] == 1
    assert res_wiki["integrity"]["passed"] is True


def test_benchmark_resume_dir_recovers_after_crash_without_repeating_completed_queries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fail_second = True
    chat_questions: list[str] = []

    def _resume_chat(_turn_idx: int, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        messages = body.get("messages", [])
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        user_text = " ".join(str(m.get("content", "")) for m in messages if m.get("role") == "user")
        if not tool_msgs:
            q_match = re.search(r"<question>\s*(.+?)\s*</question>", user_text, re.DOTALL) or re.search(
                r"\[\[ ## question ## \]\]\s*(.+?)(?:\n\[\[|\Z)", user_text, re.DOTALL
            )
            q_str = q_match.group(1).strip() if q_match else user_text.strip()
            chat_questions.append(q_str)
            return 200, tool_reply(
                "Search corpus.", [{"name": "search_passages", "args": {"query": q_str, "top_k": 5}}]
            )
        tool_blob = "\n".join(str(m.get("content", "")) for m in tool_msgs)
        cids = _CHUNK_ID_RE.findall(tool_blob)
        if fail_second and ("cambridge" in user_text.lower() or "turing" in user_text.lower()):
            ans = "Cambridge [chunk_id=999999]"
        elif "turing" in user_text.lower():
            ans = f"Cambridge [chunk_id={cids[0]}]" if cids else "Cambridge"
        else:
            ans = f"Ada [chunk_id={cids[0]}]" if cids else "Ada"
        return 200, tool_reply("Submit answer.", [{"name": "submit", "args": {"answer": ans}}])

    server, state = start_wire_replay_server(embed_dim=64, chat_responder=_resume_chat)
    try:
        base_url = str(state["base_url"])
        monkeypatch.setattr(benchmark, "PROJECT_ROOT", tmp_path)
        monkeypatch.setenv("YAW_API_KEY", "benchmark-key")
        (tmp_path / "yaw.toml").write_text(
            f'[inference]\nbase_url = "{base_url}"\nembedding_model = "embeddinggemma-2"\n'
            'qa_model = "gemma-4-e4b"\n[ingestion]\nmin_chunk_size = 10\n',
            encoding="utf-8",
        )
        d1 = {"idx": "notes", "title": "Notes", "text": "Ada wrote Notes."}
        d2 = {"idx": "turing", "title": "Alan Turing", "text": "Alan Turing worked in Cambridge."}
        corpus, qa = tmp_path / "corpus.json", tmp_path / "qa.json"
        corpus.write_text(json.dumps([d1, d2]), encoding="utf-8")
        qa.write_text(
            json.dumps(
                [
                    {"question": "Who wrote Notes?", "answer": "Ada", "paragraphs": [{**d1, "is_supporting": True}]},
                    {
                        "question": "Where did Alan Turing work?",
                        "answer": "Cambridge",
                        "paragraphs": [{**d2, "is_supporting": True}],
                    },
                ]
            ),
            encoding="utf-8",
        )
        prepare_dataset_bundle("sample", corpus, qa, tmp_path / "outputs" / "datasets")
        resume_dir = tmp_path / "resume_ckpt"

        with pytest.raises(YawRuntimeError, match="ungrounded chunk_id=999999"):
            benchmark.main(dataset="sample", mode="eval", resume_dir=resume_dir)
        jsonl_path = resume_dir / "sample_records.jsonl"
        assert jsonl_path.is_file()
        lines = [ln for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 1
        assert json.loads(lines[0])["query_index"] == 0

        fail_second = False
        chat_questions.clear()
        _, _, t_turn = _wire_turn_usage()
        resumed = benchmark.main(dataset="sample", mode="eval", resume_dir=resume_dir)
        assert chat_questions == ["Where did Alan Turing work?"]
        assert len(resumed["records"]) == 2
        assert resumed["evaluation_metrics"]["hipporag"]["qa"]["ExactMatch"] == 1.0
        assert resumed["evaluation_metrics"]["hipporag"]["qa"]["total_episode_tokens"] == 4 * t_turn
        lines_after = [ln for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines_after) == 2

        chat_questions.clear()
        cached = benchmark.main(dataset="sample", mode="eval", resume_dir=resume_dir)
        assert chat_questions == []
        assert cached["evaluation_metrics"] == resumed["evaluation_metrics"]
    finally:
        server.shutdown()
        server.server_close()


def test_benchmark_main_uses_bundle_stratification_without_pretruncation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, benchmark_inference_server
) -> None:
    base_url, _ = benchmark_inference_server
    monkeypatch.setattr(benchmark, "PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("YAW_API_KEY", "benchmark-key")
    (tmp_path / "yaw.toml").write_text(
        f'[inference]\nbase_url = "{base_url}"\nembedding_model = "embeddinggemma-2"\n'
        'qa_model = "gemma-4-e4b"\n[ingestion]\nmin_chunk_size = 10\n',
        encoding="utf-8",
    )
    docs = [
        {"idx": "d_basic", "title": "Basic Doc", "text": "Ada wrote Notes."},
        {"idx": "d_sem", "title": "Semantic Doc", "text": "Alan Turing worked in Cambridge."},
    ]
    questions = [
        *[
            {
                "question": f"Basic Q{i}?",
                "answer": "Ada",
                "question_type": "Basic",
                "expected_doc_ids": ["d_basic"],
            }
            for i in range(6)
        ],
        *[
            {
                "question": f"Semantic Q{i}?",
                "answer": "Cambridge",
                "question_type": "Semantic",
                "expected_doc_ids": ["d_sem"],
            }
            for i in range(6)
        ],
    ]
    cp, qp = tmp_path / "corpus.json", tmp_path / "questions.json"
    cp.write_text(json.dumps(docs), encoding="utf-8")
    qp.write_text(json.dumps(questions), encoding="utf-8")
    prepare_dataset_bundle("enterprise_rag_bench_dev", cp, qp, tmp_path / "outputs" / "datasets")

    res = benchmark.main(dataset="enterprise_rag_bench_dev", mode="retrieval", max_queries=4, fresh_index=True)
    assert res["status"] == "passed"
    selected_qs = [r["question"] for r in res["records"]]
    assert any(q.startswith("Basic Q") for q in selected_qs)
    assert any(q.startswith("Semantic Q") for q in selected_qs)


def test_qa_usage_tracking_survives_full_lm_history_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, benchmark_inference_server
) -> None:
    base_url, _ = benchmark_inference_server
    monkeypatch.setattr(benchmark, "PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("YAW_API_KEY", "benchmark-key")

    d1 = {"idx": "notes", "title": "Notes", "text": "Ada wrote Notes."}
    d2 = {"idx": "turing", "title": "Alan Turing", "text": "Alan Turing worked in Cambridge."}
    corpus, qa = tmp_path / "corpus.json", tmp_path / "qa.json"
    corpus.write_text(json.dumps([d1, d2]), encoding="utf-8")
    qa.write_text(
        json.dumps(
            [
                {"question": "Who wrote Notes?", "answer": "Ada", "paragraphs": [{**d1, "is_supporting": True}]},
                {
                    "question": "Where did Alan Turing work?",
                    "answer": "Cambridge",
                    "paragraphs": [{**d2, "is_supporting": True}],
                },
            ]
        ),
        encoding="utf-8",
    )
    bundle = prepare_dataset_bundle("sample", corpus, qa, tmp_path / "outputs" / "datasets")

    cfg = YawConfig(
        workspace_root=tmp_path,
        base_url=base_url,
        embedding_model="embeddinggemma-2",
        qa_model="gemma-4-e4b",
        min_chunk_size=10,
    )
    qa_lm = create_lm(cfg)
    # Pre-fill history to the max_history_size cap so len(qa_lm.history) never grows across calls.
    qa_lm.history.append({"prefilled": True})
    report: dict[str, Any] = {"dataset": "sample", "mode": "eval"}

    with dspy.context(max_history_size=1):
        res = benchmark.run_yaw_benchmark(
            dataset="sample",
            document_ids=["notes", "turing"],
            queries=["Who wrote Notes?", "Where did Alan Turing work?"],
            gold_docs=[["Notes\nAda wrote Notes."], ["Alan Turing\nAlan Turing worked in Cambridge."]],
            gold_answers=[["Ada"], ["Cambridge"]],
            config=cfg,
            include_qa=True,
            index_dir=tmp_path / "idx",
            report=report,
            lm=qa_lm,
            bundle=bundle,
        )

    p_turn, c_turn, t_turn = _wire_turn_usage()
    assert len(qa_lm.history) == 1
    assert len(res["records"]) == 2
    for rec in res["records"]:
        assert rec["prompt_tokens"] == 2 * p_turn
        assert rec["completion_tokens"] == 2 * c_turn
        assert rec["total_tokens"] == 2 * t_turn
    qa_metrics = res["evaluation_metrics"]["hipporag"]["qa"]
    assert qa_metrics["total_prompt_tokens"] == 4 * p_turn
    assert qa_metrics["total_completion_tokens"] == 4 * c_turn
    assert qa_metrics["total_episode_tokens"] == 4 * t_turn


def test_benchmark_main_resolves_relative_wiki_root_against_config_workspace_across_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, benchmark_inference_server, _notes_bundle_dir: Path
) -> None:
    base_url, _ = benchmark_inference_server
    proj_root = tmp_path / "proj"
    other_ws = tmp_path / "other_ws"
    unrelated_cwd = tmp_path / "unrelated_cwd"
    other_ws.mkdir()
    unrelated_cwd.mkdir()

    ws_wiki = other_ws / "wiki"
    ws_wiki.mkdir()
    (ws_wiki / "ada_card.md").write_text("# Ada Card\n\nAda wrote Notes.\n", encoding="utf-8")

    cfg_path = other_ws / "yaw.toml"
    cfg_path.write_text(
        f'[inference]\nbase_url = "{base_url}"\n'
        'embedding_model = "embeddinggemma-2"\nqa_model = "gemma-4-e4b"\n[ingestion]\nmin_chunk_size = 10\n',
        encoding="utf-8",
    )

    proj_root.mkdir()
    shutil.copytree(_notes_bundle_dir, proj_root / "outputs" / "datasets")

    monkeypatch.setattr(benchmark, "PROJECT_ROOT", proj_root)
    monkeypatch.setenv("YAW_API_KEY", "benchmark-key")
    monkeypatch.chdir(unrelated_cwd)

    res = benchmark.main(
        dataset="sample",
        mode="eval",
        max_queries=1,
        config_path=cfg_path,
        wiki_root="wiki",
        fresh_index=True,
    )
    assert res["wiki_root"] == str(ws_wiki.resolve())
    assert not (unrelated_cwd / "wiki").exists()
    assert res["graph"]["num_wiki_docs"] == 1
    assert res["integrity"]["passed"] is True


_PASS2_TOPICS: tuple[tuple[str, ...], ...] = (
    ("prompt", "lengths", "variable"),
    ("continuous", "batching", "iteration", "scheduling"),
    ("unrelated", "archive", "telemetry", "mineral"),
    ("static", "padding", "uneven", "buffer"),
    ("alpha",),
    ("beta",),
    ("gamma",),
    ("delta",),
    ("epsilon",),
    ("zeta",),
    ("eta",),
    ("theta",),
    ("iota",),
)


def _pass2_chat_responder(_turn_idx: int, req: dict[str, Any]) -> tuple[int, str | dict[str, Any]]:
    msgs = req.get("messages", [])
    tool_msgs = [m for m in msgs if m.get("role") == "tool"]
    sys_only = "\n".join(str(m.get("content", "")) for m in msgs if m.get("role") == "system")
    sys_user = "\n".join(str(m.get("content", "")) for m in msgs if m.get("role") in ("system", "user"))
    if not tool_msgs and "existing_slugs" in sys_only:
        m = re.search(r"\[chunk_id=(\d+)\]\s+\([^)]*continuous_batching\.md:", sys_user)
        assert m is not None, f"Expected continuous_batching.md chunk_id in scout prompt: {sys_user}"
        cb_cid = int(m.group(1))
        return 200, tool_reply(
            "Submit grounded SKOS bridge card.",
            [
                {
                    "name": "submit",
                    "args": {
                        "slug": "continuous-batching-uneven-prompts",
                        "pref_label": "Continuous Batching for Uneven Prompt Lengths",
                        "scope": "Iteration scheduling bridge for uneven prompts.",
                        "alt_labels": "variable prompt length batching",
                        "kind": "concept",
                        "body": (
                            "Continuous batching handles uneven prompt lengths via "
                            f"iteration scheduling [chunk_id={cb_cid}]."
                        ),
                    },
                }
            ],
        )
    if not tool_msgs:
        return 200, tool_reply(
            "Search corpus passages.",
            [{"name": "search_passages", "args": {"query": "uneven prompt lengths", "top_k": 1}}],
        )
    tool_blob = "\n".join(str(m.get("content", "")) for m in tool_msgs)
    cids = _CHUNK_ID_RE.findall(tool_blob)
    cite_suffix = f" [chunk_id={cids[0]}]" if cids else ""
    has_sched = "iteration-level scheduling" in tool_blob.lower() or "iteration scheduling" in tool_blob.lower()
    ans = f"iteration-level scheduling{cite_suffix}" if has_sched else f"Insufficient references in corpus{cite_suffix}"
    return 200, tool_reply("Submit grounded answer.", [{"name": "submit", "args": {"answer": ans}}])


@pytest.fixture(scope="module")
def _pass2_wire_server():
    from tests.wire_replay import topic_embed

    srv, state = start_wire_replay_server(
        chat_responder=_pass2_chat_responder,
        embed_dim=64,
        embed_vec_fn=lambda text: topic_embed([text], dim=64, topics=_PASS2_TOPICS, weight=3.0, noise_scale=0.0002)[0],
        expected_auth="benchmark-key",
    )
    try:
        yield state
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.fixture(scope="module")
def _pass2_bundle_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("pass2_bundle")
    extra_topics = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota")
    corpus_rows = [
        {
            "idx": "continuous_batching",
            "title": "Continuous Batching",
            "text": "Iteration-level scheduling packs incoming decoder requests into active slots.",
        },
        *[
            {
                "idx": f"distractor_{i}",
                "title": f"Static Padding Notes {i}",
                "text": f"Uneven {extra_topics[i]} buffer padding wastes static slot capacity {i}.",
            }
            for i in range(5)
        ],
        *[
            {
                "idx": f"distractor_{i}",
                "title": f"Archive Record {i}",
                "text": f"Unrelated {extra_topics[i]} archive log {i}.",
            }
            for i in range(5, 9)
        ],
        {
            "idx": "distractor_9",
            "title": "Archive Record 9",
            "text": "Unrelated archive telemetry mineral log 9.",
        },
    ]
    qa_rows = [
        {
            "question": "uneven prompt lengths",
            "answer": "iteration-level scheduling",
            "paragraphs": [{**corpus_rows[0], "is_supporting": True}],
        }
    ]
    cp, qp = root / "corpus.json", root / "qa.json"
    cp.write_text(json.dumps(corpus_rows), encoding="utf-8")
    qp.write_text(json.dumps(qa_rows), encoding="utf-8")
    ds_root = root / "datasets"
    prepare_dataset_bundle("sample", cp, qp, ds_root)
    return ds_root


def _setup_pass2_wire_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pass2_state: dict[str, Any], pass2_bundle_dir: Path
) -> list[Any]:
    pass2_state["requests"].clear()
    _seed_notes_ws(tmp_path, monkeypatch, str(pass2_state["base_url"]), pass2_bundle_dir)
    return pass2_state["requests"]


def test_benchmark_passes2_wire_replay_skos_lift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _pass2_wire_server: dict[str, Any], _pass2_bundle_dir: Path
) -> None:
    _setup_pass2_wire_env(tmp_path, monkeypatch, _pass2_wire_server, _pass2_bundle_dir)
    res_p2 = benchmark.main(dataset="sample", mode="eval", max_queries=1, full_corpus=True, passes=2)
    assert res_p2["status"] == "passed"
    assert res_p2["passes"] == 2
    assert res_p2["integrity"]["passed"] is True
    assert res_p2["graph"]["num_indexed_docs"] == 11
    assert res_p2["graph"]["num_wiki_docs"] == 1
    assert len(res_p2["pass_history"]) == 2
    p1, p2 = res_p2["pass_history"]
    assert p1["graph"]["num_wiki_docs"] == 0
    assert p1["retrieval"]["Recall@1"] == 0.0
    assert p1["qa"]["ExactMatch"] == 0.0
    assert p2["graph"]["num_wiki_docs"] == 1
    assert p2["retrieval"]["Recall@1"] == 1.0
    assert p2["qa"]["ExactMatch"] == 1.0
    assert res_p2["evaluation_metrics"]["hipporag"]["retrieval"] == p2["retrieval"]
    assert res_p2["evaluation_metrics"]["hipporag"]["qa"] == p2["qa"]
    assert res_p2["pass_delta"]["Recall@1"] == 1.0
    assert res_p2["pass_delta"]["ExactMatch"] == 1.0
    assert res_p2["pass_delta"]["F1"] == 1.0
    assert res_p2["pass_delta"]["num_wiki_docs"] == 1


def test_benchmark_sequential_teardown_reuses_index_without_reembedding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _pass2_wire_server: dict[str, Any], _pass2_bundle_dir: Path
) -> None:
    requests = _setup_pass2_wire_env(tmp_path, monkeypatch, _pass2_wire_server, _pass2_bundle_dir)
    res_p2 = benchmark.main(dataset="sample", mode="eval", max_queries=1, full_corpus=True, passes=2)
    req_before_reuse = len(requests)
    res_reuse = benchmark.main(
        dataset="sample",
        mode="retrieval",
        max_queries=1,
        full_corpus=True,
        passes=2,
    )
    assert res_reuse["status"] == "passed"
    assert res_reuse["index_dir"] == res_p2["index_dir"]
    assert res_reuse["wiki_root"] == res_p2["wiki_root"]
    assert res_reuse["graph"]["num_wiki_docs"] == 1
    assert res_reuse["pass_history"][0]["graph"]["num_wiki_docs"] == 1
    assert res_reuse["pass_history"][0]["retrieval"]["Recall@1"] == 1.0
    assert res_reuse["evaluation_metrics"]["hipporag"]["retrieval"]["Recall@1"] == 1.0
    new_embed_inputs = [
        inp
        for route, _, body in requests[req_before_reuse:]
        if route == "/v1/embeddings" and body is not None
        for inp in ([body["input"]] if isinstance(body["input"], str) else body["input"])
    ]
    first_query_idx = next((i for i, s in enumerate(new_embed_inputs) if s.startswith("task: ")), -1)
    assert first_query_idx == 0, f"Expected zero startup doc re-embeddings, got: {new_embed_inputs[:first_query_idx]}"


def test_benchmark_mode_retrieval_disables_scout_by_default_and_disjoint_excludes_dev(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, benchmark_inference_server
) -> None:
    base_url, requests = benchmark_inference_server
    monkeypatch.setattr(benchmark, "PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("YAW_API_KEY", "benchmark-key")
    (tmp_path / "yaw.toml").write_text(
        f'[inference]\nbase_url = "{base_url}"\nembedding_model = "embeddinggemma-2"\n'
        'qa_model = "gemma-4-e4b"\n[ingestion]\nmin_chunk_size = 10\n',
        encoding="utf-8",
    )
    wiki_dir = tmp_path / "wiki_dir"
    wiki_dir.mkdir()
    (wiki_dir / "existing.md").write_text("# Existing Card\n\nExisting note.\n", encoding="utf-8")

    # Shared doc on q0 so singleton selection skips q0 and picks q1..q6 as the 5+1 dev indices
    corpus_rows = [{"idx": f"doc_{i}", "title": f"Doc {i}", "text": f"Ada fact {i}."} for i in range(9)]
    questions: list[dict[str, Any]] = [
        {
            "id": "q0",
            "question": "Shared Q0?",
            "answer": "Ada",
            "paragraphs": [
                {"title": "Doc 0", "paragraph_text": "Ada fact 0.", "is_supporting": True},
            ],
        },
        *[
            {
                "id": f"q{i}",
                "question": f"Singleton Q{i}?",
                "answer": "Ada",
                "paragraphs": [
                    {"title": f"Doc {i}", "paragraph_text": f"Ada fact {i}.", "is_supporting": True},
                ],
            }
            for i in range(1, 8)
        ],
    ]
    # Make q7 share Doc 0 with q0 so both q0 and q7 are non-singletons (leaving q1..q6 as the 6 singletons)
    questions[7]["paragraphs"] = [
        *questions[7]["paragraphs"],
        {"title": "Doc 0", "paragraph_text": "Ada fact 0.", "is_supporting": True},
    ]
    cp, qp = tmp_path / "corpus.json", tmp_path / "qa.json"
    cp.write_text(json.dumps(corpus_rows), encoding="utf-8")
    qp.write_text(json.dumps(questions), encoding="utf-8")
    bundle = prepare_dataset_bundle("musique", cp, qp, tmp_path / "outputs" / "datasets")

    tr_idx, val_idx = select_disjoint_dev_indices(bundle, 5, 1)
    assert tr_idx == [1, 2, 3, 4, 5]
    assert val_idx == [6]
    dev_questions = {questions[i]["question"] for i in (*tr_idx, *val_idx)}

    req_before = len(requests)
    res = benchmark.main(
        dataset="musique",
        mode="retrieval",
        wiki_root=wiki_dir,
        full_corpus=True,
        disjoint=True,
        fresh_index=True,
    )
    assert res["status"] == "passed"
    assert res["disjoint"] is True
    assert res["num_queries"] == 2
    evaluated_qs = {r["question"] for r in res["records"]}
    assert evaluated_qs == {"Shared Q0?", "Singleton Q7?"}
    assert evaluated_qs.isdisjoint(dev_questions)
    assert {route for route, _, _ in requests[req_before:]} == {"/v1/embeddings"}

    with pytest.raises(ValueError, match="passes must be an integer >= 1"):
        benchmark.main(dataset="musique", mode="retrieval", passes=0, fresh_index=True)


def test_benchmark_main_mode_all_closes_embedder_when_verify_embeddings_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, benchmark_inference_server, _notes_bundle_dir: Path
) -> None:
    from yaw.pipeline import OpenAIBatchEmbedder

    base_url, _ = benchmark_inference_server
    _seed_notes_ws(tmp_path, monkeypatch, base_url, _notes_bundle_dir)

    aclose_calls = 0
    orig_aclose = OpenAIBatchEmbedder.aclose

    async def _counting_aclose(self: OpenAIBatchEmbedder) -> None:
        nonlocal aclose_calls
        aclose_calls += 1
        await orig_aclose(self)

    def _boom_verify(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        raise RuntimeError("query embeddings are unstable: min cosine 0.100000 < 0.999")

    monkeypatch.setattr(OpenAIBatchEmbedder, "aclose", _counting_aclose)
    monkeypatch.setattr(benchmark, "verify_embeddings", _boom_verify)

    with pytest.raises(RuntimeError, match="embeddings are unstable"):
        benchmark.main(dataset="sample", mode="all", max_queries=1, fresh_index=True)
    assert aclose_calls == 1


def test_benchmark_main_isolates_toml_wiki_raw_roots_and_disables_scout_on_final_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _notes_bundle_dir: Path
) -> None:
    import yaw.qa as yqa
    import yaw.runtime as yrt

    scout_calls: list[str] = []

    def _chat(_turn_idx: int, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        msgs = req.get("messages", [])
        tool_msgs = [m for m in msgs if m.get("role") == "tool"]
        sys_only = "\n".join(str(m.get("content", "")) for m in msgs if m.get("role") == "system")
        if not tool_msgs and "existing_slugs" in sys_only:
            scout_calls.append("scout")
            return 200, tool_reply(
                "Abstain",
                [
                    {
                        "name": "submit",
                        "args": {
                            "slug": "s",
                            "pref_label": "S",
                            "scope": "none",
                            "alt_labels": "none",
                            "kind": "concept",
                            "body": "ABSTAIN",
                        },
                    }
                ],
            )
        if not tool_msgs:
            return 200, tool_reply(
                "Search", [{"name": "search_passages", "args": {"query": "Who wrote Notes?", "top_k": 1}}]
            )
        cids = _CHUNK_ID_RE.findall("\n".join(str(m.get("content", "")) for m in tool_msgs))
        cite = f" [chunk_id={cids[0]}]" if cids else ""
        return 200, tool_reply("Submit", [{"name": "submit", "args": {"answer": f"Ada{cite}"}}])

    srv, state = start_wire_replay_server(chat_responder=_chat, embed_dim=64, expected_auth="benchmark-key")
    try:
        base_url = str(state["base_url"])
        ws_wiki = tmp_path / ".yaw" / "wiki"
        ws_raw = tmp_path / ".yaw" / "raw"
        ws_wiki.mkdir(parents=True)
        ws_raw.mkdir(parents=True)
        (ws_wiki / "leak.md").write_text("# Leak Wiki\nWorkspace wiki must not leak.\n", encoding="utf-8")
        (ws_raw / "leak_raw.md").write_text("# Leak Raw\nWorkspace raw must not leak.\n", encoding="utf-8")
        _seed_notes_ws(
            tmp_path,
            monkeypatch,
            base_url,
            _notes_bundle_dir,
            toml_prefix='[paths]\nwiki_root = ".yaw/wiki"\nraw_root = ".yaw/raw"\n',
        )

        seen_recall_scout: list[bool] = []
        seen_qa_scout: list[bool] = []
        seen_wait_timeouts: list[float | None] = []
        orig_recall = yrt.arecall_payload
        orig_qa = yqa.aask_runtime
        orig_wait = yrt.wait_for_scout_idle

        async def _spy_recall(rt: Any, query: str, **kw: Any) -> dict[str, Any]:
            seen_recall_scout.append(bool(kw.get("allow_scout")))
            return await orig_recall(rt, query, **kw)

        async def _spy_qa(rt: Any, question: str, **kw: Any) -> Any:
            seen_qa_scout.append(bool(kw.get("allow_scout")))
            return await orig_qa(rt, question, **kw)

        async def _spy_wait(rt: Any, timeout: float | None = 60.0) -> bool:
            seen_wait_timeouts.append(timeout)
            return await orig_wait(rt, timeout=timeout)

        monkeypatch.setattr(yrt, "arecall_payload", _spy_recall)
        monkeypatch.setattr(yqa, "aask_runtime", _spy_qa)
        monkeypatch.setattr(yrt, "wait_for_scout_idle", _spy_wait)

        res = benchmark.main(dataset="sample", mode="eval", max_queries=1, full_corpus=True, passes=2, fresh_index=True)
        assert res["status"] == "passed"
        assert res["wiki_root"] == str((Path(res["index_dir"]) / "wiki").resolve())
        assert res["wiki_root"] != str(ws_wiki.resolve())
        assert res["graph"]["num_wiki_docs"] == 0
        assert res["graph"]["num_indexed_docs"] == 1
        assert seen_recall_scout == [True, False]
        assert seen_qa_scout == [True, False]
        assert seen_wait_timeouts == [None]
    finally:
        srv.shutdown()
        srv.server_close()


def test_recall_include_wiki_false_pulls_primary_top_k_after_wiki_diffusion(tmp_path: Path) -> None:
    import asyncio
    import functools
    from typing import cast

    from cocoindex.connectorkits.fingerprint import fingerprint_str

    import yaw.runtime as yrt
    from tests.wire_replay import make_test_config, topic_embed

    topics = (("alpha", "beta"), ("gamma", "delta"), *[(f"bg{k}",) for k in range(12)])
    cfg = make_test_config(
        tmp_path,
        wiki_root=tmp_path / "wiki",
        raw_root=tmp_path / "raw",
        chunk_size=300,
        chunk_overlap=0,
        min_chunk_size=10,
    )
    assert cfg.corpus_root is not None and cfg.wiki_root is not None
    cfg.corpus_root.mkdir(parents=True)
    cfg.wiki_root.mkdir(parents=True)

    for i in range(2):
        (cfg.corpus_root / f"d_{i}.md").write_text(f"# Doc {i}\nAlpha beta note {i}.\n", encoding="utf-8")
    for k in range(12):
        (cfg.corpus_root / f"bg_{k}.md").write_text(f"# Bg {k}\nbg{k} background topic {k}.\n", encoding="utf-8")
    target_txt = "# Bridge Target\nGamma delta resolution fact.\n"
    (cfg.corpus_root / "target.md").write_text(target_txt, encoding="utf-8")
    target_hash = fingerprint_str(target_txt.rstrip("\n")).hex()
    (cfg.wiki_root / "bridge-card.md").write_text(
        "---\n"
        "kind: concept\n"
        "stale: false\n"
        "updated_at: '2026-12-01T20:00:00Z'\n"
        "sources:\n"
        "- rel_path: target.md\n"
        "  start_line: 1\n"
        "  end_line: 2\n"
        f"  source_hash: {target_hash}\n"
        "---\n\n"
        "# Alpha Beta Bridge\n\n"
        "Alpha beta summary linking Bridge Target.\n",
        encoding="utf-8",
    )
    emb = functools.partial(topic_embed, dim=32, topics=topics, weight=3.0, noise_scale=0.002)

    async def _run() -> None:
        async with yrt.runtime_lifespan(cfg, live=True, wait_for_ready=True, embed_fn=emb, enable_scout=False) as rt:
            idx = yrt.get_retrieval_index(rt)
            with_wiki = await yrt.arecall_payload(rt, "alpha beta", top_k=5, allow_scout=False, include_wiki=True)
            with_paths = [r["source"]["rel_posix_path"] for r in with_wiki["results"]]
            assert "wiki:bridge-card.md" in with_paths
            assert "target.md" in with_paths
            assert 1 <= len(with_paths) <= 5

            no_wiki = await yrt.arecall_payload(rt, "alpha beta", top_k=5, allow_scout=False, include_wiki=False)
            no_paths = [r["source"]["rel_posix_path"] for r in no_wiki["results"]]
            no_next_paths = [
                idx.rel_path_at(pos)
                for n in no_wiki.get("next", ())
                if (pos := idx.pos_of(int(n["chunk_id"]))) is not None
            ]
            assert 1 <= len(no_paths) <= 5
            assert all(not p.startswith("wiki:") for p in no_paths)
            assert "target.md" in no_next_paths
            res_ids = {int(r["chunk_id"]) for r in no_wiki["results"]}
            next_ids = {int(n["chunk_id"]) for n in no_wiki.get("next", ())}
            assert res_ids.isdisjoint(next_ids)
            assert all(
                (pos := idx.pos_of(cid)) is not None and not idx.rel_path_at(pos).startswith("wiki:")
                for cid in next_ids
            )
            wiki_cids = {int(idx.chunk_ids[i]) for i in range(idx.size) if idx.rel_path_at(i).startswith("wiki:")}
            assert wiki_cids
            assert all(
                int(lk["src"]) not in wiki_cids and int(lk["dst"]) not in wiki_cids for lk in no_wiki.get("links", ())
            )
            assert float(no_wiki.get("coverage", 0.0)) <= float(with_wiki.get("coverage", 0.0))

            import contextlib

            import yaw.retrieval as yr

            assert cfg.db_path is not None
            with contextlib.closing(yr.open_readonly_db(cfg.db_path)) as ro_conn:
                q_vec = emb(["alpha beta"])[0]
                sr = yr.search_index(
                    idx, q_vec, query_text="alpha beta", conn=ro_conn, top_k=5, pool_k=None, include_wiki=False
                )
                assert len(sr.ranked) >= 5
                assert sr.n_candidates == len(sr.ranked)
                sr_paths = [idx.rel_path_at(p) for cid, _ in sr.ranked if (p := idx.pos_of(cid)) is not None]
                assert "target.md" in sr_paths[:5]
                assert all(not p.startswith("wiki:") for p in sr_paths)

            from yaw.retrieval.forest import ExplanatoryForest
            from yaw.retrieval.ranking import assemble_search_result, resolve_top1_cosine

            tied_q_cos = np.array(
                [0.99 if idx.rel_path_at(i).startswith("wiki:") else 0.3 for i in range(idx.size)], dtype=np.float32
            )
            elig_all = np.ones(idx.size, dtype=bool)
            assert resolve_top1_cosine(
                idx, tied_q_cos, elig_all, all_elig=True, include_wiki=False, top1_cosine=None
            ) == pytest.approx(0.3)
            flat_field = np.full(idx.size, 0.5, dtype=np.float32)
            non_wiki_pos = [i for i in range(idx.size) if not idx.rel_path_at(i).startswith("wiki:")]
            wiki_pos = next(i for i in range(idx.size) if idx.rel_path_at(i).startswith("wiki:"))
            sr_nw = assemble_search_result(
                idx,
                elig_all,
                idx.size,
                flat_field,
                flat_field,
                flat_field,
                tied_q_cos,
                None,
                (),
                (),
                ExplanatoryForest((wiki_pos, non_wiki_pos[0]), 2, True, (), ()),
                top_k=5,
                pool_k=5,
                include_wiki=False,
            )
            assert len(sr_nw.ranked) >= 5
            assert all(sr_nw.ranked[k][1] > sr_nw.ranked[k + 1][1] for k in range(len(sr_nw.ranked) - 1))

            with pytest.raises(YawRuntimeError) as exc_info:
                await yrt.arecall_payload(rt, "alpha beta", top_k=5, allow_scout=False, include_wiki=cast(Any, "bad"))
            assert exc_info.value.code == "INVALID_INPUT"

    asyncio.run(_run())
