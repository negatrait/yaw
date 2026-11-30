"""Tests for dataset bundle management, slicing, extraction, and pure evaluation metrics."""

import ast
import hashlib
import json
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Any, cast

import pytest
from cocoindex.resources.file import PatternFilePathMatcher

from yaw.datasets import (
    DATASET_REGISTRY,
    DEFAULT_GEPA_DATASETS,
    HELD_OUT_DATASETS,
    allow_upstream_github_fallback,
    build_benchmark_slice,
    build_bundle_benchmark_slice,
    compute_qa_em_f1,
    dataset_spec,
    doc_matches_gold,
    document_filename,
    document_identity,
    document_shard_path,
    document_text,
    extract_gold_answers,
    get_gold_docs,
    load_dataset_bundle,
    load_dataset_files,
    normalize_answer,
    normalize_category_key,
    parse_dataset_slice_spec,
    partition_enterprise_rag_bench,
    prepare_dataset_bundle,
    prepare_sharded_dataset_bundle,
    render_document_markdown,
    resolve_dataset_bundle,
    resolve_dataset_name,
    resolve_slice_corpus_scope,
    score_qa_em_f1,
    score_retrieval_recalls,
    select_disjoint_dev_indices,
    validate_dataset_bundle,
)


def test_bundle_lifecycle_and_validation(tmp_path: Path) -> None:
    corpus = [
        {"title": "Doc 1", "text": "Content of document 1.", "idx": "d1"},
        {"title": "Doc 2", "text": "Content of document 2.", "idx": "d2"},
    ]
    questions = [
        {"question": "Q1?", "answer": "Ans 1", "gold_docs": ["Doc 1\nContent of document 1."]},
    ]
    corpus_p = tmp_path / "corpus.json"
    qa_p = tmp_path / "questions.json"
    corpus_p.write_text(json.dumps(corpus), encoding="utf-8")
    qa_p.write_text(json.dumps(questions), encoding="utf-8")

    bundle = prepare_dataset_bundle("sample", corpus_p, qa_p, tmp_path)
    assert bundle.dataset == "sample"
    assert len(bundle.documents) == 2
    assert bundle.documents[0].path == "documents/d1.md"
    assert bundle.documents[1].path == "documents/d2.md"
    assert (bundle.root / "documents" / "d1.md").read_text(encoding="utf-8") == "# Doc 1\n\nContent of document 1.\n"
    assert json.loads(bundle.manifest_path.read_text(encoding="utf-8"))["version"] == 2
    assert bundle.documents_root.exists()
    assert bundle.evaluation_path.exists()
    assert bundle.manifest_path.exists()

    loaded = load_dataset_bundle(bundle.root)
    assert loaded.dataset == "sample"
    assert len(loaded.documents) == 2
    validate_dataset_bundle(loaded)

    # Test read methods round-trip H1 strip and raw markdown lookup
    docs = bundle.read_documents()
    assert docs == [
        {"title": "Doc 1", "text": "Content of document 1.", "idx": "d1"},
        {"title": "Doc 2", "text": "Content of document 2.", "idx": "d2"},
    ]
    inputs_qa, inputs_docs = bundle.read_inputs()
    assert len(inputs_qa) == 1
    assert inputs_docs == docs
    by_id = bundle.corpus_by_id()
    assert by_id["d1"] == "# Doc 1\n\nContent of document 1."

    # Upgrading from a v1 .json manifest removes stale .json files automatically
    stale_json = bundle.documents_root / "legacy_01.json"
    stale_json.write_text('{"title": "Old", "text": "Body"}\n', encoding="utf-8")
    v1_manifest = json.loads(bundle.manifest_path.read_text(encoding="utf-8"))
    v1_manifest["documents"] = [{"document_id": "old", "path": "documents/legacy_01.json", "content_hash": "0" * 64}]
    bundle.manifest_path.write_text(json.dumps(v1_manifest), encoding="utf-8")
    upgraded = prepare_dataset_bundle("sample", corpus_p, qa_p, tmp_path)
    assert not stale_json.exists()
    validate_dataset_bundle(upgraded)

    # Test resolve_dataset_bundle
    resolved = resolve_dataset_bundle(bundle.root)
    assert resolved.dataset == "sample"

    # Corruption: tampered doc content
    doc_file = bundle.root / bundle.documents[0].path
    orig_bytes = doc_file.read_bytes()
    doc_file.write_text("# Tampered\n\nBad body.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt|invalid|hash"):
        validate_dataset_bundle(bundle)
    doc_file.write_bytes(orig_bytes)
    validate_dataset_bundle(bundle)

    # Corruption: unmanaged extra file in documents/
    extra_file = bundle.documents_root / "unmanaged.md"
    extra_file.write_text("# Rogue\n", encoding="utf-8")
    with pytest.raises(ValueError, match="inventory"):
        validate_dataset_bundle(bundle)
    extra_file.unlink()
    validate_dataset_bundle(bundle)

    # Corruption: tampered evaluation file
    eval_orig = bundle.evaluation_path.read_bytes()
    bundle.evaluation_path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest|evaluation"):
        validate_dataset_bundle(bundle)
    bundle.evaluation_path.write_bytes(eval_orig)
    validate_dataset_bundle(bundle)

    # Reject conflicting duplicate document IDs and case-insensitive filename collisions
    dup_corpus = tmp_path / "dup_corpus.json"
    dup_corpus.write_text(
        json.dumps([{"idx": "dup1", "title": "A", "text": "One"}, {"idx": "dup1", "title": "A", "text": "Two"}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Conflicting duplicate"):
        prepare_dataset_bundle("dup", dup_corpus, qa_p, tmp_path / "dup_out")

    case_corpus = tmp_path / "case_corpus.json"
    case_corpus.write_text(
        json.dumps([{"idx": "DocA", "title": "A", "text": "One"}, {"idx": "doca", "title": "B", "text": "Two"}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="collision"):
        prepare_dataset_bundle("case_dup", case_corpus, qa_p, tmp_path / "case_out")

    # Missing manifest
    with pytest.raises(FileNotFoundError):
        load_dataset_bundle(tmp_path / "nonexistent")


def test_markdown_helpers_scope_and_fallback_metadata(tmp_path: Path) -> None:
    assert allow_upstream_github_fallback("nq") is False
    assert allow_upstream_github_fallback("hotpotqa") is True

    assert document_filename("doc_1") == "doc_1.md"
    assert document_filename("CON") != "CON.md" and document_filename("CON").endswith(".md")
    assert "/" not in document_filename("nested/id:1")
    assert document_filename("..") != "...md"
    assert len(document_filename("x" * 160)) < 120

    assert render_document_markdown("Doc", "Line1\r\nLine2") == "# Doc\n\nLine1\nLine2\n"
    assert render_document_markdown("Plan", "Step 1\\n\\nStep 2\\r\\nStep 3") == "# Plan\n\nStep 1\n\nStep 2\nStep 3\n"
    assert render_document_markdown("Code", "line1\nprint('a\\nb\\nc')") == "# Code\n\nline1\nprint('a\\nb\\nc')\n"
    assert render_document_markdown("Intro", "# Intro\n\nAlready H1") == "# Intro\n\nAlready H1\n"

    # source_fields id_key=None uses SHA-256[:16] of rendered Markdown identically in prepare + slice
    c_path = tmp_path / "c2.json"
    q_path = tmp_path / "q2.json"
    c_rows = [
        {"title": "Alpha", "text": "Alpha body."},
        {"title": "Beta", "text": "Beta body."},
    ]
    q_rows = [
        {
            "question": "What?",
            "answer": "Alpha",
            "supporting_facts": [["Alpha", 0]],
            "context": [["Alpha", ["Alpha body."]], ["Beta", ["Beta body."]]],
        }
    ]
    c_path.write_text(json.dumps(c_rows), encoding="utf-8")
    q_path.write_text(json.dumps(q_rows), encoding="utf-8")
    b1 = prepare_dataset_bundle("2wikimultihopqa", c_path, q_path, tmp_path / "bundles", id_key=None)
    expected_alpha_id = document_identity(c_rows[0], id_key=None)
    expected_beta_id = document_identity(c_rows[1], id_key=None)
    assert len(expected_alpha_id) == 16
    assert b1.documents[0].document_id == expected_alpha_id
    slice_ids, _, _, _ = build_benchmark_slice("2wikimultihopqa", q_rows, c_rows, max_queries=1)
    assert slice_ids == [expected_alpha_id, expected_beta_id]

    assert resolve_slice_corpus_scope([(b1, [b1.documents[0].document_id, b1.documents[1].document_id])]) == (
        b1.documents_root.resolve(),
        ("**/*.md",),
    )
    assert resolve_slice_corpus_scope([(b1, [expected_alpha_id])]) == (
        b1.documents_root.resolve(),
        (f"{expected_alpha_id}.md",),
    )

    c_other = tmp_path / "c_other.json"
    c_other.write_text(json.dumps([{"idx": "other_1", "title": "Gamma", "text": "Gamma body."}]), encoding="utf-8")
    b2 = prepare_dataset_bundle("sample", c_other, q_path, tmp_path / "bundles")
    common_root, multi_patterns = resolve_slice_corpus_scope([(b1, [expected_alpha_id]), (b2, ["other_1"])])
    assert common_root == (tmp_path / "bundles").resolve()
    assert multi_patterns == (
        f"2wikimultihopqa/documents/{expected_alpha_id}.md",
        "sample/documents/other_1.md",
    )

    with pytest.raises(ValueError):
        resolve_slice_corpus_scope([])
    with pytest.raises(ValueError):
        resolve_slice_corpus_scope([(b1, ["missing_id"])])


def test_dataset_name_resolution() -> None:
    assert resolve_dataset_name("sample") == "sample"
    assert resolve_dataset_name("hotpotqa") == "hotpotqa"
    with pytest.raises(ValueError, match="Unknown dataset"):
        resolve_dataset_name("unknown_invalid_dataset")


def test_schemas_and_slicing() -> None:
    # HotpotQA schema: supporting_facts + context
    hotpot_samples = [
        {
            "question": "What happened?",
            "answer": "Something.",
            "supporting_facts": [["Doc A", 0]],
            "context": [["Doc A", ["Sent 1.", " Sent 2."]], ["Doc B", ["Distractor."]]],
        }
    ]
    hp_docs = get_gold_docs(hotpot_samples, "hotpotqa")
    assert hp_docs == [["Doc A\nSent 1. Sent 2."]]

    # MusiQue schema: paragraphs with is_supporting
    musique_samples = [
        {
            "question": "Who was born?",
            "answer": "Alice",
            "paragraphs": [
                {"title": "P1", "text": "Alice was born in Paris.", "is_supporting": True},
                {"title": "P2", "text": "Unrelated fact.", "is_supporting": False},
            ],
        }
    ]
    mq_docs = get_gold_docs(musique_samples, "musique")
    assert mq_docs == [["P1\nAlice was born in Paris."]]

    # 2WikiMultiHopQA schema: contexts with is_supporting
    twiki_samples = [
        {
            "question": "Where is it?",
            "answer": "Berlin",
            "contexts": [
                {"title": "City", "text": "Berlin is a city.", "is_supporting": True},
                {"title": "Noise", "text": "Random text.", "is_supporting": False},
            ],
        }
    ]
    tw_docs = get_gold_docs(twiki_samples, "2wikimultihopqa")
    assert tw_docs == [["City\nBerlin is a city."]]

    # PopQA schema: obj + o_aliases + possible_answers
    popqa_samples = [
        {
            "question": "Who directed the movie?",
            "obj": "Christopher Nolan",
            "o_wiki_title": "Christopher Nolan (Director)",
            "o_aliases": '["C. Nolan", "Nolan"]',
            "possible_answers": ["Christopher Edward Nolan"],
        }
    ]
    pop_ans = extract_gold_answers(popqa_samples[0])
    assert "Christopher Nolan" in pop_ans
    assert "Nolan" in pop_ans
    assert "Christopher Edward Nolan" in pop_ans

    # LVEval is QA-only: get_gold_docs returns None
    assert get_gold_docs(popqa_samples, "lveval") is None

    # Benchmark slice building
    corpus = [
        {"idx": "doc_a", "title": "Doc A", "text": "Sent 1. Sent 2."},
        {"idx": "doc_b", "title": "Doc B", "text": "Distractor."},
        {"idx": "doc_c", "title": "Doc C", "text": "Extra doc."},
    ]
    doc_ids, questions, gold_docs, gold_answers = build_benchmark_slice(
        "hotpotqa", hotpot_samples, corpus, max_queries=1
    )
    assert len(questions) == 1
    assert len(gold_answers) == 1
    assert gold_docs == [["Doc A\nSent 1. Sent 2."]]
    assert "doc_a" in doc_ids

    # Invalid slice bounds
    with pytest.raises(ValueError):
        build_benchmark_slice("hotpotqa", hotpot_samples, corpus, max_queries=0)
    with pytest.raises(ValueError):
        build_benchmark_slice("hotpotqa", hotpot_samples, corpus, query_offset=-1)

    # Full corpus slice
    fc_ids, _, _, _ = build_benchmark_slice("hotpotqa", hotpot_samples, corpus, full_corpus=True)
    assert len(fc_ids) == len(corpus)


def test_load_dataset_files(tmp_path: Path) -> None:
    samples = [{"question": "Q1?", "answer": "A1"}]
    corpus = [{"title": "T1", "text": "Body 1."}]
    q_file, c_file = DATASET_REGISTRY["sample"]
    q_path = tmp_path / q_file
    c_path = tmp_path / c_file
    q_path.write_text(json.dumps(samples), encoding="utf-8")
    c_path.write_text(json.dumps(corpus), encoding="utf-8")

    # Legacy raw-JSON fallback is retired; missing prepared bundle raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        load_dataset_files("sample", dataset_dir=tmp_path)

    prepare_dataset_bundle("sample", c_path, q_path, tmp_path)
    loaded_s, loaded_c = load_dataset_files("sample", dataset_dir=tmp_path)
    assert len(loaded_s) == 1
    assert len(loaded_c) == 1

    loaded_s_only, empty_c = load_dataset_files("sample", dataset_dir=tmp_path, include_corpus=False)
    assert len(loaded_s_only) == 1
    assert empty_c == []


def test_metrics_and_doc_matching() -> None:
    # normalize_answer
    assert normalize_answer("The quick brown Fox, jumps!") == "quick brown fox jumps"
    assert normalize_answer("an Apple") == "apple"
    assert normalize_answer("a cat") == "cat"

    # compute_qa_em_f1
    em, f1 = compute_qa_em_f1("Barack Obama", ["Barack Hussein Obama", "Obama"])
    assert em == 0.0
    assert f1 > 0.0
    em2, f12 = compute_qa_em_f1("Barack Obama", ["the barack obama"])
    assert em2 == 1.0
    assert f12 == 1.0
    assert compute_qa_em_f1("answer", []) == (0.0, 0.0)

    # score_qa_em_f1
    means, exs = score_qa_em_f1([["Paris"], ["42"]], ["Paris", "43"])
    assert means["ExactMatch"] == 0.5
    assert len(exs) == 2

    # doc_matches_gold
    assert doc_matches_gold("Exact match text", "Exact match text")
    # Title prefix strip (including Markdown H1 "# ")
    assert doc_matches_gold("Wikipedia Title: Paris\nCapital of France.", "Title: Paris\nCapital of France.")
    assert doc_matches_gold("# Paris\n\nCapital of France.", "Paris\nCapital of France.")
    assert doc_matches_gold("Paris\nCapital of France.", "# Paris\n\nCapital of France.")
    # AST section cropped
    assert doc_matches_gold("Paris\nCapital of France.\n[... AST section cropped", "Paris\nCapital of France.")
    # chunk- md5 match
    h = hashlib.md5(b"Some passage text content here.").hexdigest()
    assert doc_matches_gold(f"chunk-{h}", "Some passage text content here.")
    assert doc_matches_gold("Some passage text content here.", f"chunk-{h}")
    # Bidirectional >= 20 char containment
    long_passage = "A sufficiently long passage with twenty or more characters of text."
    assert doc_matches_gold(long_passage[:30], long_passage)
    assert doc_matches_gold(long_passage, long_passage[:30])
    # < 20 chars should not match on partial containment
    assert not doc_matches_gold("short", "short extra content")

    # Proportional Recall@k on 2 gold docs + word-boundary containment check
    assert not doc_matches_gold(
        "one two three four five six seven",
        "onetwothreefourfivesixseven",
    )
    gold = [["doc1", "doc2"], ["doc3"]]
    retrieved = [["doc1", "doc2"], ["doc4", "doc3"]]
    rec_means, rec_exs = score_retrieval_recalls(gold, retrieved, k_list=(1, 2))
    assert rec_exs[0]["Recall@1"] == pytest.approx(0.5)
    assert rec_exs[0]["Recall@2"] == pytest.approx(1.0)
    assert rec_means == {"Recall@1": 0.25, "Recall@2": 1.0}
    with pytest.raises(ValueError):
        score_retrieval_recalls([["d1"]], [["d1"], ["d2"]])


def test_regression_fixes() -> None:
    # 1. extract_gold_answers prioritizes answer over obj when both exist
    sample_both = {
        "question": "Who?",
        "answer": "Primary Answer",
        "obj": "Secondary Obj",
        "o_aliases": ["Alias 1"],
    }
    extracted = extract_gold_answers(sample_both)
    assert extracted == ["Primary Answer"]

    assert compute_qa_em_f1("", ["Paris"]) == (0.0, 0.0)
    assert compute_qa_em_f1("   ", ["Paris"]) == (0.0, 0.0)

    # 2. doc_matches_gold handles body-after-first-newline
    shared_body = "This is a sufficiently long shared body paragraph of text."
    doc_ret = f"Different Title\n{shared_body}"
    doc_gold = f"Original Title\n{shared_body}"
    assert doc_matches_gold(doc_ret, doc_gold)

    # 3. build_benchmark_slice selects matching corpus doc IDs via passage content + gold_docs + min_docs_per_query
    samples = [
        {
            "question": "Where is it?",
            "answer": "Somewhere",
            "supporting_facts": [["Passage Alpha", 0]],
            "context": [
                ["Passage Alpha", ["First sentence of alpha.", "Second sentence."]],
                ["Passage Beta", ["Distractor beta sentence."]],
            ],
        }
    ]
    corpus = [
        {"idx": "doc_id_101", "title": "Passage Alpha", "text": "First sentence of alpha.Second sentence."},
        {"idx": "doc_id_102", "title": "Passage Beta", "text": "Distractor beta sentence."},
        {"idx": "doc_id_103", "title": "Passage Gamma", "text": "Completely unrelated content."},
    ]
    doc_ids, questions, gold_docs, gold_answers = build_benchmark_slice("hotpotqa", samples, corpus, max_queries=1)
    assert "doc_id_101" in doc_ids
    assert len(questions) == 1
    assert gold_docs == [["Passage Alpha\nFirst sentence of alpha.Second sentence."]]
    assert gold_answers == [["Somewhere"]]

    # 4. expected_doc_ids + untitled corpus documents resolve accurately (nq)
    nq_corpus = [
        {"idx": "doc_1", "title": "", "text": "Content of doc 1."},
        {"idx": "doc_2", "title": "", "text": "Content of doc 2."},
    ]
    nq_samples = [{"question": "Where?", "answer": "Here", "expected_doc_ids": ["doc_1"]}]
    nq_ids, nq_q, nq_gd, nq_ga = build_benchmark_slice("nq", nq_samples, nq_corpus, max_queries=1)
    assert nq_ids == ["doc_1"]
    assert nq_q == ["Where?"]
    assert nq_gd == [["Content of doc 1."]]
    assert nq_ga == [["Here"]]


def test_extract_gold_answers_json_and_malformed_fail_fast() -> None:
    plain_sample = {
        "question": "Who?",
        "obj": "Alice",
        "o_aliases": "Plain Alias String",
        "possible_answers": '["Alias Two", "Alias Three"]',
    }
    answers = extract_gold_answers(plain_sample)
    assert answers == ["Alice", "Alias Two", "Alias Three", "Plain Alias String"]

    for field, bad_val in (("possible_answers", "[broken"), ("o_aliases", "{broken")):
        with pytest.raises(ValueError):
            extract_gold_answers({"question": "Who?", "obj": "Alice", field: bad_val})


def test_imports_and_no_oop_metric_wrappers() -> None:
    ds_dir = Path(__file__).resolve().parent.parent / "yaw" / "datasets"
    py_files = sorted(ds_dir.glob("*.py"))
    assert py_files
    for src_path in py_files:
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("dspy"), f"Forbidden import: {alias.name}"
                    assert not alias.name.startswith("yaw.daemon"), f"Forbidden import: {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("dspy"), f"Forbidden import from: {mod}"
                assert not mod.startswith("yaw.daemon"), f"Forbidden import from: {mod}"
            elif isinstance(node, ast.ClassDef):
                assert node.name not in (
                    "RetrievalRecall",
                    "QAExactMatch",
                    "QAF1Score",
                ), f"Forbidden OOP wrapper class: {node.name}"


def test_erb_catalog_specs_and_category_normalization() -> None:
    assert "enterprise_rag_bench" not in DATASET_REGISTRY
    assert "enterprise_rag_bench_dev" in DATASET_REGISTRY
    assert "enterprise_rag_bench_bench" in DATASET_REGISTRY
    assert frozenset({"nq", "enterprise_rag_bench_bench"}) == HELD_OUT_DATASETS
    assert "enterprise_rag_bench_dev" not in HELD_OUT_DATASETS

    dev_spec = dataset_spec("enterprise_rag_bench_dev")
    bench_spec = dataset_spec("enterprise_rag_bench_bench")
    assert dev_spec["held_out"] is False
    assert bench_spec["held_out"] is True
    assert dev_spec["train_partition_size"] == 135
    assert sum(v[0] for v in dev_spec["category_quotas"].values()) == 135
    assert sum(v[1] for v in dev_spec["category_quotas"].values()) == 27

    assert normalize_category_key("basic") == "Basic"
    assert normalize_category_key("intra_document_reasoning") == "Intra-Document Reasoning"
    assert normalize_category_key("project_related") == "Project Related"
    assert normalize_category_key("conflicting_info") == "Conflicting Info"
    assert normalize_category_key("info_not_found") == "Info Not Found"
    assert normalize_category_key("high_level") == "High Level"
    assert normalize_category_key("Intra-Document Reasoning") == "Intra-Document Reasoning"

    flat_path = document_shard_path("doc_1", sharded=False)
    sharded_path = document_shard_path("doc_1", sharded=True)
    expected_shard = hashlib.sha256(b"doc_1").hexdigest()[:2]
    assert flat_path == "documents/doc_1.md"
    assert sharded_path == f"documents/{expected_shard}/doc_1.md"


def test_partition_enterprise_rag_bench_invariants() -> None:
    # Duplicate doc_id (first-seen wins), multi-question connected component, snake_case question_type
    documents = [
        {"doc_id": "g1", "title": "Gold 1 First", "content": "Gold 1 body.", "source_type": "wiki"},
        {"doc_id": "g1", "title": "Gold 1 Dup", "content": "Duplicate ignored.", "source_type": "wiki"},
        {"doc_id": "g2", "title": "Gold 2", "content": "Gold 2 body.", "source_type": "pdf"},
        {"doc_id": "g3", "title": "Gold 3", "content": "Gold 3 body.", "source_type": "wiki"},
        {"doc_id": "g4", "title": "Gold 4", "content": "Gold 4 body.", "source_type": "pdf"},
        *[
            {"doc_id": f"d_wiki_{i}", "title": f"DW {i}", "content": f"Body {i}.", "source_type": "wiki"}
            for i in range(6)
        ],
        *[
            {"doc_id": f"d_pdf_{i}", "title": f"DP {i}", "content": f"Body {i}.", "source_type": "pdf"}
            for i in range(4)
        ],
    ]
    questions = [
        {
            "question_id": "q0",
            "question": "Q0?",
            "gold_answer": "A0",
            "question_type": "intra_document_reasoning",
            "expected_doc_ids": ["g1"],
            "answer_facts": ["fact0"],
            "source_types": ["wiki"],
        },
        {
            "question_id": "q1",
            "question": "Q1?",
            "gold_answer": "A1",
            "question_type": "intra_document_reasoning",
            "expected_doc_ids": ["g1", "g2"],
            "answer_facts": ["fact1"],
            "source_types": ["wiki", "pdf"],
        },
        {
            "question_id": "q2",
            "question": "Q2?",
            "gold_answer": "A2",
            "question_type": "basic",
            "expected_doc_ids": ["g3"],
            "answer_facts": ["fact2"],
            "source_types": ["wiki"],
        },
        {
            "question_id": "q3",
            "question": "Q3?",
            "gold_answer": "A3",
            "question_type": "basic",
            "expected_doc_ids": ["g4"],
            "answer_facts": ["fact3"],
            "source_types": ["pdf"],
        },
        {
            "question_id": "q4",
            "question": "Q4?",
            "gold_answer": "A4",
            "question_type": "basic",
            "expected_doc_ids": ["g4"],
            "answer_facts": ["fact4"],
            "source_types": ["pdf"],
        },
    ]
    quotas = {"Intra-Document Reasoning": [2, 0], "Basic": [0, 1]}
    dev_docs, dev_qs, bench_docs, bench_qs = partition_enterprise_rag_bench(
        documents, questions, category_quotas=quotas, seed=42
    )
    # First-seen dedup kept "Gold 1 First"
    all_docs_by_id = {d["idx"]: d for d in [*dev_docs, *bench_docs]}
    assert len(all_docs_by_id) == 14
    assert all_docs_by_id["g1"]["title"] == "Gold 1 First"
    assert all_docs_by_id["g1"]["text"] == "Gold 1 body."

    # Connected component {q0, q1} stayed together in train; q2 (Basic) went to val; {q3, q4} went to bench
    assert [q["split"] for q in dev_qs] == ["train", "train", "val"]
    assert all(q["split"] == "bench" for q in bench_qs)
    assert dev_qs[0]["id"] == "q0"
    assert dev_qs[0]["answer"] == "A0"
    assert dev_qs[0]["question_type"] == "Intra-Document Reasoning"
    assert dev_qs[0]["answer_facts"] == ["fact0"]
    assert dev_qs[0]["source_types"] == ["wiki"]

    gold_dev = {did for q in dev_qs for did in q["expected_doc_ids"]}
    gold_bench = {did for q in bench_qs for did in q["expected_doc_ids"]}
    assert gold_dev.isdisjoint(gold_bench)

    dev_ids = {d["idx"] for d in dev_docs}
    bench_ids = {d["idx"] for d in bench_docs}
    assert dev_ids.isdisjoint(bench_ids)
    assert dev_ids | bench_ids == set(all_docs_by_id)

    # max_distractors=0 retains ONLY gold docs per split
    d0_docs, _, b0_docs, _ = partition_enterprise_rag_bench(
        documents, questions, category_quotas=quotas, seed=42, max_distractors=0
    )
    assert {d["idx"] for d in d0_docs} == gold_dev
    assert {d["idx"] for d in b0_docs} == gold_bench

    # max_distractors=4 keeps ALL gold docs + 4 source_type-stratified non-gold distractors
    d4_docs, _, b4_docs, _ = partition_enterprise_rag_bench(
        documents, questions, category_quotas=quotas, seed=42, max_distractors=4
    )
    non_gold_kept = ({d["idx"] for d in d4_docs} | {d["idx"] for d in b4_docs}) - gold_dev - gold_bench
    assert len(non_gold_kept) == 4
    assert {d["idx"] for d in d4_docs}.isdisjoint({d["idx"] for d in b4_docs})


def test_sharded_bundle_validation_cleanup_and_cocoindex_scope(tmp_path: Path) -> None:
    docs = [
        {"idx": "doc_1", "title": "Title 1", "text": "Body 1."},
        {"idx": "doc_2", "title": "Title 2", "text": "Body 2."},
    ]
    qs = [{"id": "q1", "question": "Q1?", "answer": "A1", "expected_doc_ids": ["doc_1"]}]
    bundle = prepare_sharded_dataset_bundle("enterprise_rag_bench_dev", docs, qs, tmp_path)
    for doc in bundle.documents:
        assert doc.path == document_shard_path(doc.document_id, sharded=True)
        assert (bundle.root / doc.path).is_file()
    validate_dataset_bundle(bundle)

    # Reject unmanaged file inside a shard directory
    rogue = bundle.documents_root / "ff" / "rogue.md"
    rogue.parent.mkdir(parents=True, exist_ok=True)
    rogue.write_text("# Rogue\n", encoding="utf-8")
    with pytest.raises(ValueError, match="inventory"):
        validate_dataset_bundle(bundle)
    rogue.unlink()
    rogue.parent.rmdir()

    # Reject path escaping documents_root or equal to documents_root
    manifest = json.loads(bundle.manifest_path.read_text(encoding="utf-8"))
    manifest["documents"][0]["path"] = "evaluation/questions.json"
    bad_bundle = load_dataset_bundle(bundle.root)
    bundle.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid document path|changed"):
        load_dataset_bundle(bundle.root)
    # Restore valid bundle and re-prepare with only doc_1: doc_2 + its empty shard dir are removed
    prepare_sharded_dataset_bundle("enterprise_rag_bench_dev", docs[:1], qs, tmp_path)
    doc2_shard_dir = bundle.root / Path(document_shard_path("doc_2", sharded=True)).parent
    assert not doc2_shard_dir.exists()
    reloaded = load_dataset_bundle(bad_bundle.root)
    assert len(reloaded.documents) == 1

    # Full-scope returns **/*.md; sliced returns relative shard paths; verify CocoIndex PatternFilePathMatcher
    bundle_two = prepare_sharded_dataset_bundle("enterprise_rag_bench_dev", docs, qs, tmp_path / "two")
    root_full, pat_full = resolve_slice_corpus_scope([(bundle_two, [d.document_id for d in bundle_two.documents])])
    assert root_full == bundle_two.documents_root.resolve()
    assert pat_full == ("**/*.md",)
    matcher_full = PatternFilePathMatcher(
        included_patterns=list(pat_full), excluded_patterns=[".*", "*/.*", "__pycache__/*"]
    )
    assert matcher_full.is_file_included(PurePosixPath("flat.md"))
    sharded_rel = Path(bundle_two.documents[0].path).relative_to("documents").as_posix()
    assert matcher_full.is_file_included(PurePosixPath(sharded_rel))

    root_sliced, pat_sliced = resolve_slice_corpus_scope([(bundle_two, ["doc_1"])])
    assert root_sliced == bundle_two.documents_root.resolve()
    rel_doc1 = Path(document_shard_path("doc_1", sharded=True)).relative_to("documents").as_posix()
    rel_doc2 = Path(document_shard_path("doc_2", sharded=True)).relative_to("documents").as_posix()
    assert pat_sliced == (rel_doc1,)
    matcher_sliced = PatternFilePathMatcher(
        included_patterns=list(pat_sliced), excluded_patterns=[".*", "*/.*", "__pycache__/*"]
    )
    assert matcher_sliced.is_file_included(PurePosixPath(rel_doc1))
    assert not matcher_sliced.is_file_included(PurePosixPath(rel_doc2))


def test_manifest_direct_bundle_slice_zero_distractor_opens_and_quotas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs = [
        {"idx": "gold_1", "title": "Gold 1", "text": "Gold 1 body."},
        {"idx": "gold_2", "title": "Gold 2", "text": "Gold 2 body."},
        *[{"idx": f"dist_{i}", "title": f"Dist {i}", "text": f"Distractor {i} body."} for i in range(10)],
    ]
    qs = [
        {"id": "q1", "question": "Q1?", "answer": "A1", "question_type": "Basic", "expected_doc_ids": ["gold_1"]},
        {"id": "q2", "question": "Q2?", "answer": "A2", "question_type": "Semantic", "expected_doc_ids": ["gold_2"]},
        {"id": "q3", "question": "Q3?", "answer": "A3", "question_type": "Basic", "expected_doc_ids": ["gold_1"]},
        {"id": "q4", "question": "Q4?", "answer": "A4", "question_type": "High Level", "expected_doc_ids": ["gold_2"]},
    ]
    bundle = prepare_sharded_dataset_bundle("enterprise_rag_bench_dev", docs, qs, tmp_path)

    assert len(bundle.read_questions()) == 4
    assert set(bundle.read_docs_by_ids(["gold_1", "gold_1", "missing"])) == {"gold_1"}
    assert bundle.corpus_texts_by_ids(["gold_1"]) == {"gold_1": "Gold 1\nGold 1 body."}

    # Track file reads during build_bundle_benchmark_slice: dist_1..dist_9 must NEVER be opened!
    opened: list[Path] = []
    orig_read_text = Path.read_text

    def spy_read_text(self: Path, encoding: str | None = None, errors: str | None = None) -> str:
        opened.append(self)
        return orig_read_text(self, encoding=encoding, errors=errors)

    monkeypatch.setattr(Path, "read_text", spy_read_text)
    doc_ids, queries, gold_docs, gold_answers, probe_docs = build_bundle_benchmark_slice(bundle, max_queries=2)
    assert len(doc_ids) == 12
    assert len(queries) == 2
    assert gold_docs is not None and len(gold_docs) == 2
    assert len(gold_answers) == 2
    assert len(probe_docs) == 3
    # Only gold_1, gold_2, and bundle.documents[:3] (gold_1, gold_2, dist_0) could be read
    read_names = {p.name for p in opened}
    assert all(f"dist_{i}.md" not in read_names for i in range(1, 10))

    # max_queries >= len(samples) preserves exact question order
    _, all_queries, _, _, _ = build_bundle_benchmark_slice(bundle, max_queries=4)
    assert all_queries == ["Q1?", "Q2?", "Q3?", "Q4?"]


def test_manifest_direct_bundle_slice_custom_title_and_body_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs = [
        {"idx": "g1", "heading": "Heading 1", "body": "Body 1."},
        {"idx": "g2", "heading": "Heading 2", "body": "Body 2."},
        {"idx": "d0", "heading": "Distractor 0", "body": "Dist body 0."},
        *[{"idx": f"dist_{i}", "heading": f"Dist {i}", "body": f"Dist body {i}."} for i in range(1, 6)],
    ]
    qs = [
        {"id": "q1", "question": "Q1?", "answer": "A1", "question_type": "Basic", "expected_doc_ids": ["g1"]},
        {"id": "q2", "question": "Q2?", "answer": "A2", "question_type": "Basic", "expected_doc_ids": ["g2"]},
        {"id": "q3", "question": "Q3?", "answer": "A3", "question_type": "High Level", "expected_doc_ids": ["dist_5"]},
    ]
    bundle = prepare_sharded_dataset_bundle(
        "enterprise_rag_bench_dev",
        docs,
        qs,
        tmp_path,
        title_key="heading",
        body_key="body",
    )
    assert bundle.corpus_texts_by_ids(["g1"]) == {"g1": "Heading 1\nBody 1."}

    opened: list[Path] = []
    orig_read_text = Path.read_text

    def spy_read_text(self: Path, encoding: str | None = None, errors: str | None = None) -> str:
        opened.append(self)
        return orig_read_text(self, encoding=encoding, errors=errors)

    monkeypatch.setattr(Path, "read_text", spy_read_text)
    doc_ids, queries, gold_docs, gold_answers, probe_docs = build_bundle_benchmark_slice(bundle, max_queries=2)
    assert len(doc_ids) == 8
    assert queries == ["Q1?", "Q2?"]
    assert gold_docs == [["Heading 1\nBody 1."], ["Heading 2\nBody 2."]]
    assert gold_answers == [["A1"], ["A2"]]
    assert probe_docs == [
        "Heading 1\nBody 1.",
        "Heading 2\nBody 2.",
        "Distractor 0\nDist body 0.",
    ]
    read_names = {p.name for p in opened}
    assert all(f"dist_{i}.md" not in read_names for i in range(1, 6))


@pytest.mark.parametrize(
    ("raw_input", "expected_questions_file"),
    [
        (None, None),
        ("", None),
        ("   ", None),
        ("nonexistent_dataset_name", None),
        (Path("/tmp/hotpotqa.json"), "hotpotqa.json"),
        ("nq_rear.json", "nq_rear.json"),
        ("hotpotqa_v2.json", "hotpotqa.json"),
    ],
)
def test_dataset_spec_and_category_edges(raw_input: str | Path | None, expected_questions_file: str | None) -> None:
    spec = dataset_spec(raw_input)
    assert spec.get("questions_file") == expected_questions_file

    assert normalize_category_key("") == ""
    assert normalize_category_key("!!!") == ""
    assert normalize_category_key("custom_topic_area") == "Custom Topic Area"


@pytest.mark.parametrize(
    ("corpus_payload", "questions_payload", "match"),
    [
        ({"not": "a_list"}, [{"question": "Q", "answer": "A"}], "JSON arrays"),
        ([{"title": "T", "text": "B"}], ["not_an_object"], "JSON arrays"),
        (["not_a_mapping"], [{"question": "Q", "answer": "A"}], "must be an object"),
        ([{"title": "T"}], [{"question": "Q", "answer": "A"}], "missing document fields"),
        ([{"title": "T", "text": None}], [{"question": "Q", "answer": "A"}], "must be strings"),
        ([{"idx": "", "title": "T", "text": "B"}], [{"question": "Q", "answer": "A"}], "Empty document ID"),
    ],
)
def test_prepare_dataset_bundle_rejects_malformed_inputs(
    tmp_path: Path, corpus_payload: Any, questions_payload: Any, match: str
) -> None:
    c_path = tmp_path / "corpus.json"
    q_path = tmp_path / "questions.json"
    c_path.write_text(json.dumps(corpus_payload), encoding="utf-8")
    q_path.write_text(json.dumps(questions_payload), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        prepare_dataset_bundle("sample", c_path, q_path, tmp_path / "out")


def test_bundle_preparation_resolution_and_validation_edges(tmp_path: Path) -> None:
    docs = [
        {"doc_id": "d1", "title": "", "text": "Untitled body."},
        {"doc_id": "d1", "title": "", "text": "Untitled body."},
        {"doc_id": "d2", "title": "Title 2", "text": "Body 2."},
    ]
    qs = [{"question": "Q1?", "answer": "A1"}]
    bundle = prepare_sharded_dataset_bundle(
        "sample", docs, qs, tmp_path / "ws" / "outputs" / "datasets", id_key="doc_id", sharded=False
    )
    assert len(bundle.documents) == 2
    assert bundle.read_docs_by_ids([]) == {}
    rows = bundle.read_documents()
    assert rows[0]["doc_id"] == "d1" and rows[0]["text"] == "Untitled body."

    with pytest.raises(ValueError, match="must be strings"):
        document_text({"title": 123, "text": "ok"})
    assert document_identity({"idx": "fallback_id", "title": "T", "text": "B"}, id_key="missing_key") == "fallback_id"

    for bad_name in ("", "sub/dir", ".."):
        with pytest.raises(ValueError, match="single directory name"):
            prepare_sharded_dataset_bundle(bad_name, docs, qs, tmp_path / "bad_name")

    for bad_qs in ("not_a_sequence", [[("k", "v")]]):
        with pytest.raises(ValueError, match="Evaluation questions"):
            prepare_sharded_dataset_bundle("sample", docs, cast(Any, bad_qs), tmp_path / "bad_qs")

    # Unmanaged file in documents/ triggers failure during sync
    (bundle.documents_root / "stray.md").write_text("# Stray\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unmanaged files"):
        prepare_sharded_dataset_bundle(
            "sample", docs, qs, tmp_path / "ws" / "outputs" / "datasets", id_key="doc_id", sharded=False
        )
    (bundle.documents_root / "stray.md").unlink()

    # resolve_dataset_bundle via manifest.json, bad path, missing named dataset, and workspace_root
    ws = tmp_path / "ws"
    assert resolve_dataset_bundle(bundle.manifest_path).dataset == "sample"
    assert resolve_dataset_bundle("sample", workspace_root=ws).root == bundle.root
    with pytest.raises(ValueError, match="Expected a prepared bundle"):
        resolve_dataset_bundle("not/a/bundle.txt")
    with pytest.raises(FileNotFoundError, match="Prepared dataset missing"):
        resolve_dataset_bundle("hotpotqa", workspace_root=ws)

    # load_dataset_files via project_root and max_queries bounds
    with pytest.raises(ValueError, match="max_queries must be positive"):
        load_dataset_files("sample", project_root=ws, max_queries=0)
    s_loaded, _ = load_dataset_files("sample", project_root=ws, max_queries=1)
    assert len(s_loaded) == 1

    # validate_dataset_bundle edge errors: changed metadata, duplicate ID, wrong version, missing manifest
    changed = replace(bundle, title_key="other_title")
    with pytest.raises(ValueError, match="Dataset bundle changed"):
        validate_dataset_bundle(changed)

    manifest = json.loads(bundle.manifest_path.read_text(encoding="utf-8"))
    dup_doc = dict(manifest["documents"][0])
    manifest["documents"].append(dup_doc)
    bundle.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    dup_bundle = replace(bundle, documents=(*bundle.documents, bundle.documents[0]))
    with pytest.raises(ValueError, match="Duplicate document ID"):
        validate_dataset_bundle(dup_bundle)

    manifest["version"] = 1
    bundle.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported dataset manifest version"):
        load_dataset_bundle(bundle.root)
    with pytest.raises(ValueError, match="Unsupported dataset manifest version"):
        validate_dataset_bundle(bundle)

    bundle.manifest_path.unlink()
    with pytest.raises(ValueError, match="Dataset manifest missing"):
        validate_dataset_bundle(bundle)


def test_gold_extraction_slicing_and_erb_error_paths(tmp_path: Path) -> None:
    # extract_gold_answers variants + failures
    assert extract_gold_answers({"answers": ["A1", "A1", "A2"]}) == ["A1", "A2"]
    assert extract_gold_answers({"gold_answers": ["G1"]}) == ["G1"]
    assert extract_gold_answers({"reference": "Ref1"}) == ["Ref1"]
    assert extract_gold_answers({"obj": "Obj", "possible_answers": 42}) == ["Obj", "42"]
    with pytest.raises(ValueError, match="must contain an answer field"):
        extract_gold_answers({"question": "No answer?"})
    with pytest.raises(ValueError, match="must not be null"):
        extract_gold_answers({"question": "Null?", "answer": None})

    # Mapping gold_docs, missing supporting fields, and popqa min_docs_per_query pooling/padding
    assert get_gold_docs([{"gold_docs": [{"title": "T", "text": "Body."}]}], "hotpotqa") == [["T\nBody."]]
    with pytest.raises(ValueError, match="supporting_facts"):
        get_gold_docs([{"question": "Q?", "answer": "A"}], "hotpotqa")

    pop_corpus = [{"title": f"Pop {i}", "text": f"Pop body {i}.", "idx": f"p{i}"} for i in range(7)]
    pop_samples = [
        {
            "question": "Q0?",
            "answer": "A0",
            "paragraphs": [{"title": "Pop 0", "text": "Pop body 0.", "is_supporting": True}],
        },
        {"question": "Q1?", "answer": "A1"},
        {
            "question": "Q2?",
            "answer": "A2",
            "paragraphs": [
                {"title": "Pop 1", "text": "Pop body 1.", "is_supporting": True},
                {"title": "Pop 2", "text": "Pop body 2.", "is_supporting": True},
                {"title": "Pop 3", "text": "Pop body 3.", "is_supporting": True},
                {"title": "Pop 4", "text": "Pop body 4.", "is_supporting": True},
            ],
        },
        {
            "question": "Q3?",
            "answer": "A3",
            "paragraphs": [{"title": "Pop 5", "text": "Pop body 5.", "is_supporting": True}],
        },
    ]
    pop_ids, pop_qs, pop_golds, _ = build_benchmark_slice(
        "popqa", pop_samples, pop_corpus, max_queries=1, index_queries=2
    )
    assert pop_qs == ["Q0?"]
    assert pop_golds == [["Pop 0\nPop body 0."]]
    assert len(pop_ids) == 4  # minimum_docs = 2 * 2, stops cleanly on reaching cap

    pop_pad_ids, _, _, _ = build_benchmark_slice("popqa", pop_samples[:1], pop_corpus, max_queries=1, index_queries=2)
    assert len(pop_pad_ids) == 4  # padded from unused corpus rows when sample passages < minimum_docs

    # build_bundle_benchmark_slice on non-full-corpus bundle (hotpotqa), offset, out-of-range, and invalid bounds
    hp_docs = [
        {"idx": "d1", "title": "Doc 1", "text": "Alpha sentence."},
        {"idx": "d2", "title": "Doc 2", "text": "Beta sentence."},
        {"idx": "d3", "title": "Doc 3", "text": "Gamma sentence."},
    ]
    hp_qs = [
        {
            "question": "Q1?",
            "answer": "A1",
            "supporting_facts": [["Doc 1", 0]],
            "context": [["Doc 1", ["Alpha sentence."]]],
        },
        {
            "question": "Q2?",
            "answer": "A2",
            "supporting_facts": [["Doc 2", 0]],
            "context": [["Doc 2", ["Beta sentence."]]],
        },
    ]
    hp_bundle = prepare_sharded_dataset_bundle("hotpotqa", hp_docs, hp_qs, tmp_path, sharded=False)
    for bad_kw in ({"max_queries": 0}, {"index_queries": 0}, {"query_offset": -1}):
        with pytest.raises(ValueError):
            build_bundle_benchmark_slice(hp_bundle, **cast(dict[str, Any], bad_kw))
    ids_hp, q_hp, gd_hp, ga_hp, probe_hp = build_bundle_benchmark_slice(hp_bundle, max_queries=1, query_offset=1)
    assert q_hp == ["Q2?"]
    assert gd_hp == [["Doc 2\nBeta sentence."]]
    assert ga_hp == [["A2"]]
    assert "d2" in ids_hp
    assert probe_hp
    _, q_empty, _, _, _ = build_bundle_benchmark_slice(hp_bundle, max_queries=1, query_offset=10)
    assert q_empty == []

    # _select_slice_samples category quota fallback (unmatched categories) and partial-quota backfill
    erb_docs = [{"idx": f"ed{i}", "title": f"ED {i}", "text": f"Body {i}."} for i in range(4)]
    erb_unmatched = [
        {
            "id": f"uq{i}",
            "question": f"UQ{i}?",
            "answer": "A",
            "question_type": "UnmatchedCat",
            "expected_doc_ids": ["ed0"],
        }
        for i in range(3)
    ]
    b_unmatched = prepare_sharded_dataset_bundle("enterprise_rag_bench_dev", erb_docs, erb_unmatched, tmp_path / "u")
    _, uq, _, _, _ = build_bundle_benchmark_slice(b_unmatched, max_queries=2)
    assert uq == ["UQ0?", "UQ1?"]

    erb_partial = [
        {"id": "pq0", "question": "PQ0?", "answer": "A", "question_type": "High Level", "expected_doc_ids": ["ed0"]},
        {"id": "pq1", "question": "PQ1?", "answer": "A", "question_type": "UnmatchedCat", "expected_doc_ids": ["ed1"]},
        {"id": "pq2", "question": "PQ2?", "answer": "A", "question_type": "UnmatchedCat", "expected_doc_ids": ["ed2"]},
    ]
    b_partial = prepare_sharded_dataset_bundle("enterprise_rag_bench_dev", erb_docs, erb_partial, tmp_path / "p")
    _, pq, _, _, _ = build_bundle_benchmark_slice(b_partial, max_queries=2)
    assert len(pq) == 2 and "PQ0?" in pq

    # Multi-bundle scope with zero matched documents raises ValueError
    with pytest.raises(ValueError, match="matched zero documents"):
        resolve_slice_corpus_scope([(hp_bundle, ["missing"]), (b_partial, ["missing"])])

    # ERB partition error paths
    valid_doc = [{"doc_id": "g1", "title": "G1", "content": "Body 1.", "source_type": "wiki"}]
    valid_q = [{"question": "Q?", "answer": "A", "question_type": "basic", "expected_doc_ids": ["g1"]}]
    with pytest.raises(ValueError, match="questions must not be empty"):
        partition_enterprise_rag_bench(valid_doc, [])
    with pytest.raises(ValueError, match="missing question_type"):
        partition_enterprise_rag_bench(valid_doc, [{"question": "Q?", "answer": "A", "expected_doc_ids": ["g1"]}])
    with pytest.raises(ValueError, match="missing doc_id"):
        partition_enterprise_rag_bench([{"title": "T", "content": "B"}], valid_q)
    with pytest.raises(ValueError, match="category_quotas"):
        partition_enterprise_rag_bench(valid_doc, valid_q, category_quotas={"Basic": [5, 0]})
    with pytest.raises(ValueError, match="missing document IDs"):
        partition_enterprise_rag_bench(
            valid_doc,
            [{"question": "Q?", "answer": "A", "question_type": "basic", "expected_doc_ids": ["missing"]}],
            category_quotas={"Basic": [1, 0]},
        )
    with pytest.raises(ValueError, match="max_distractors"):
        partition_enterprise_rag_bench(valid_doc, valid_q, category_quotas={"Basic": [1, 0]}, max_distractors=-1)


def test_doc_matching_segments_and_metrics_edges() -> None:
    seg1 = "First segment with enough text here."
    seg2 = "Second segment with enough text here."
    gold_full = f"Title Header\n{seg1} middle words {seg2}"
    assert doc_matches_gold(f"{seg1}\n[... lines 10-20 omitted ...]\n{seg2}", gold_full)
    assert doc_matches_gold(f"Wrong Title\n{seg1}\n[... lines 10-20 omitted ...]\n{seg2}", gold_full)
    assert not doc_matches_gold("Short line\n[... lines 10-20 omitted ...]\nTiny", gold_full)
    assert doc_matches_gold(f"Leading wrapper {seg1} middle words {seg2} trailing", gold_full)
    assert not doc_matches_gold("", gold_full)
    assert not doc_matches_gold("[... lines 1-5 omitted ...]", gold_full)

    with pytest.raises(ValueError, match="k_list"):
        score_retrieval_recalls([["doc"]], [["doc"]], k_list=())
    assert score_retrieval_recalls([[]], [["doc"]], k_list=(1,)) == ({"Recall@1": 0.0}, [{"Recall@1": 0.0}])
    assert score_retrieval_recalls([], [], k_list=(1,)) == ({"Recall@1": 0.0}, [])
    with pytest.raises(ValueError, match="same length"):
        score_qa_em_f1([["a"]], ["a", "b"])


def test_select_disjoint_dev_indices_across_bundle_types(tmp_path: Path) -> None:
    assert DEFAULT_GEPA_DATASETS == (
        "enterprise_rag_bench_dev",
        "musique",
        "nq",
        "popqa",
        "hotpotqa",
        "2wikimultihopqa",
        "narrativeqa",
    )

    # 1. Hub-heavy multi-hop bundle (musique/popqa pattern): q0 & q1 share hub doc, q2..q5 are singletons
    mq_docs = [
        {"title": "Hub", "text": "Shared hub passage."},
        {"title": "S2", "text": "Singleton two body."},
        {"title": "S3", "text": "Singleton three body."},
        {"title": "S4", "text": "Singleton four body."},
        {"title": "S5", "text": "Singleton five body."},
        {"title": "Distractor", "text": "Unused distractor."},
    ]
    mq_qs = [
        {
            "question": "Q0 hub?",
            "answer": "A0",
            "paragraphs": [{"title": "Hub", "text": "Shared hub passage.", "is_supporting": True}],
        },
        {
            "question": "Q1 hub?",
            "answer": "A1",
            "paragraphs": [{"title": "Hub", "text": "Shared hub passage.", "is_supporting": True}],
        },
        {
            "question": "Q2?",
            "answer": "A2",
            "paragraphs": [{"title": "S2", "text": "Singleton two body.", "is_supporting": True}],
        },
        {
            "question": "Q3?",
            "answer": "A3",
            "paragraphs": [{"title": "S3", "text": "Singleton three body.", "is_supporting": True}],
        },
        {
            "question": "Q4?",
            "answer": "A4",
            "paragraphs": [{"title": "S4", "text": "Singleton four body.", "is_supporting": True}],
        },
        {
            "question": "Q5?",
            "answer": "A5",
            "paragraphs": [{"title": "S5", "text": "Singleton five body.", "is_supporting": True}],
        },
    ]
    mq_bundle = prepare_sharded_dataset_bundle("musique", mq_docs, mq_qs, tmp_path / "mq", id_key=None)
    train_idx, val_idx = select_disjoint_dev_indices(mq_bundle, train_count=2, val_count=1)
    assert train_idx == [2, 3]
    assert val_idx == [4]

    golds = get_gold_docs(mq_qs, "musique")
    assert golds is not None
    train_gold = {d for i in train_idx for d in golds[i]}
    val_gold = {d for i in val_idx for d in golds[i]}
    rem_gold = {d for i in range(len(mq_qs)) if i not in set(train_idx + val_idx) for d in golds[i]}
    assert train_gold.isdisjoint(val_gold)
    assert train_gold.isdisjoint(rem_gold)
    assert val_gold.isdisjoint(rem_gold)

    with pytest.raises(ValueError, match="singleton"):
        select_disjoint_dev_indices(mq_bundle, train_count=4, val_count=1)

    # expected_doc_ids-based non-ERB bundle (hydrates only referenced gold docs)
    nq_docs = [
        {"idx": "n0", "title": "N0", "text": "Body n0."},
        {"idx": "n1", "title": "N1", "text": "Body n1."},
        {"idx": "n2", "title": "N2", "text": "Body n2."},
    ]
    nq_qs = [
        {"question": "Q0?", "answer": "A0", "expected_doc_ids": ["n0"]},
        {"question": "Q1?", "answer": "A1", "expected_doc_ids": ["n0", "n1"]},
        {"question": "Q2?", "answer": "A2", "expected_doc_ids": ["n2"]},
    ]
    nq_bundle = prepare_sharded_dataset_bundle("nq", nq_docs, nq_qs, tmp_path / "nq")
    assert select_disjoint_dev_indices(nq_bundle, train_count=1, val_count=0) == ([2], [])

    # 2. NarrativeQA multi-story bundle
    nqa_docs = [
        {"idx": "storyA_0", "title": "A0", "text": "Story A part 0."},
        {"idx": "storyA_1", "title": "A1", "text": "Story A part 1."},
        {"idx": "storyB_0", "title": "B0", "text": "Story B part 0."},
        {"idx": "storyC_0", "title": "C0", "text": "Story C part 0."},
    ]
    nqa_qs = [
        {"question": "A q0?", "answer": "a0", "document": {"id": "storyA"}},
        {"question": "A q1?", "answer": "a1", "document": {"id": "storyA"}},
        {"question": "A q2?", "answer": "a2", "document": {"id": "storyA"}},
        {"question": "B q0?", "answer": "b0", "document": {"id": "storyB"}},
        {"question": "C q0?", "answer": "c0", "document": {"id": "storyC"}},
    ]
    nqa_bundle = prepare_sharded_dataset_bundle("narrativeqa", nqa_docs, nqa_qs, tmp_path / "nqa")
    assert select_disjoint_dev_indices(nqa_bundle, train_count=2, val_count=1) == ([0, 1], [3])

    with pytest.raises(ValueError, match="insufficient questions"):
        select_disjoint_dev_indices(nqa_bundle, train_count=2, val_count=2)

    nqa_one = prepare_sharded_dataset_bundle("narrativeqa", nqa_docs[:2], nqa_qs[:2], tmp_path / "nqa1")
    with pytest.raises(ValueError, match="at least 2 distinct stories"):
        select_disjoint_dev_indices(nqa_one, train_count=1, val_count=1)

    # 3. EnterpriseRAG-Bench dev split bundle
    erb_docs = [{"idx": "e0", "title": "E0", "text": "E0 body."}, {"idx": "e1", "title": "E1", "text": "E1 body."}]
    erb_qs = [
        {"id": "q0", "question": "Q0?", "answer": "A0", "expected_doc_ids": ["e0"], "split": "train"},
        {"id": "q1", "question": "Q1?", "answer": "A1", "expected_doc_ids": ["e1"], "split": "val"},
        {"id": "q2", "question": "Q2?", "answer": "A2", "expected_doc_ids": ["e0"], "split": "train"},
    ]
    erb_bundle = prepare_sharded_dataset_bundle("enterprise_rag_bench_dev", erb_docs, erb_qs, tmp_path / "erb")
    assert select_disjoint_dev_indices(erb_bundle) == ([0, 2], [1])

    erb_bad = prepare_sharded_dataset_bundle(
        "enterprise_rag_bench_dev", erb_docs, [{**erb_qs[0]}], tmp_path / "erb_bad"
    )
    with pytest.raises(ValueError, match="'train' and 'val'"):
        select_disjoint_dev_indices(erb_bad)

    # 4. qa_only without custom logic + strict int validation
    lv_bundle = prepare_sharded_dataset_bundle(
        "lveval", [{"idx": "0", "title": "", "text": "Long ctx."}], [{"question": "Q?", "answer": "A"}], tmp_path / "lv"
    )
    with pytest.raises(ValueError, match="qa_only"):
        select_disjoint_dev_indices(lv_bundle)
    for bad in (-1, True):
        with pytest.raises(ValueError, match="non-negative integer"):
            select_disjoint_dev_indices(mq_bundle, train_count=cast(int, bad), val_count=1)
        with pytest.raises(ValueError, match="non-negative integer"):
            select_disjoint_dev_indices(mq_bundle, train_count=1, val_count=cast(int, bad))


def test_parse_dataset_slice_spec_variants_windows_paths_and_errors(tmp_path: Path) -> None:
    existing_dir = tmp_path / "bundle_dir"
    existing_dir.mkdir()
    assert parse_dataset_slice_spec(str(existing_dir)) == (str(existing_dir), None, None, None)

    assert parse_dataset_slice_spec("musique") == ("musique", None, None, None)
    assert parse_dataset_slice_spec("  nq  ") == ("nq", None, None, None)
    assert parse_dataset_slice_spec("musique:10:5") == ("musique", "slice", 10, 5)
    assert parse_dataset_slice_spec("musique@disjoint:5:1") == ("musique", "disjoint", 5, 1)
    assert parse_dataset_slice_spec("musique:disjoint:5:1") == ("musique", "disjoint", 5, 1)
    assert parse_dataset_slice_spec("musique@disjoint:0:0") == ("musique", "disjoint", 0, 0)

    # Windows drive paths (non-existent on disk) must not split on drive colon
    assert parse_dataset_slice_spec(r"C:\path\to\bundle") == (r"C:\path\to\bundle", None, None, None)
    assert parse_dataset_slice_spec("D:/datasets/hotpotqa") == ("D:/datasets/hotpotqa", None, None, None)
    assert parse_dataset_slice_spec(r"C:\path\to\bundle:2:4") == (r"C:\path\to\bundle", "slice", 2, 4)
    assert parse_dataset_slice_spec(r"C:\path\to\bundle@disjoint:5:1") == (r"C:\path\to\bundle", "disjoint", 5, 1)
    assert parse_dataset_slice_spec(r"C:\path\to\bundle:disjoint:5:1") == (r"C:\path\to\bundle", "disjoint", 5, 1)

    for bad_spec in (
        "",
        "   ",
        "musique:",
        "musique:10",
        "musique:10:0",
        "musique:-1:5",
        "musique:abc:5",
        "musique:10:5:1",
        ":10:5",
        "musique@",
        "musique@disjoint",
        "musique@disjoint:5",
        "musique@disjoint:5:abc",
        "musique@slice:0:5",
        "musique:disjoint:5",
        "@disjoint:5:1",
        "C::0:5",
    ):
        with pytest.raises(ValueError):
            parse_dataset_slice_spec(bad_spec)


def test_bundle_slice_selected_exclude_and_narrativeqa_doc_scoping(tmp_path: Path) -> None:
    # Multi-doc dataset (hotpotqa) with selected_indices and exclude_indices
    hp_docs = [
        {"idx": "d0", "title": "Doc 0", "text": "Fact zero."},
        {"idx": "d1", "title": "Doc 1", "text": "Fact one."},
        {"idx": "d2", "title": "Doc 2", "text": "Fact two."},
        {"idx": "d3", "title": "Doc 3", "text": "Distractor three."},
    ]
    hp_qs = [
        {
            "question": "Q0?",
            "answer": "A0",
            "supporting_facts": [["Doc 0", 0]],
            "context": [["Doc 0", ["Fact zero."]]],
        },
        {
            "question": "Q1?",
            "answer": "A1",
            "supporting_facts": [["Doc 1", 0]],
            "context": [["Doc 1", ["Fact one."]]],
        },
        {
            "question": "Q2?",
            "answer": "A2",
            "supporting_facts": [["Doc 2", 0]],
            "context": [["Doc 2", ["Fact two."]]],
        },
    ]
    hp_bundle = prepare_sharded_dataset_bundle("hotpotqa", hp_docs, hp_qs, tmp_path / "hp", sharded=False)

    # Validation errors
    with pytest.raises(ValueError, match="mutually exclusive"):
        build_bundle_benchmark_slice(hp_bundle, selected_indices=[0], exclude_indices=[1])
    with pytest.raises(ValueError, match="cannot be combined"):
        build_bundle_benchmark_slice(hp_bundle, selected_indices=[0], max_queries=1)
    with pytest.raises(ValueError, match="cannot be combined"):
        build_bundle_benchmark_slice(hp_bundle, selected_indices=[0], query_offset=1)
    for bad_sel in ([3], [-1], [True], [0, 0]):
        with pytest.raises(ValueError):
            build_bundle_benchmark_slice(hp_bundle, selected_indices=cast(list[int], bad_sel))
    for bad_excl in ([3], [-1], [False]):
        with pytest.raises(ValueError):
            build_bundle_benchmark_slice(hp_bundle, exclude_indices=cast(list[int], bad_excl))

    # selected_indices scopes documents to active samples only when full_corpus=False
    sel_ids, sel_q, sel_gd, sel_ga, _ = build_bundle_benchmark_slice(hp_bundle, selected_indices=[2, 0])
    assert sel_q == ["Q2?", "Q0?"]
    assert sel_gd == [["Doc 2\nFact two."], ["Doc 0\nFact zero."]]
    assert sel_ga == [["A2"], ["A0"]]
    assert set(sel_ids) == {"d0", "d2"}

    # exclude_indices with full_corpus=False excludes dev doc d0; full_corpus=True keeps all corpus docs
    ex_ids, ex_q, ex_gd, _, _ = build_bundle_benchmark_slice(hp_bundle, exclude_indices=[0], full_corpus=False)
    assert ex_q == ["Q1?", "Q2?"]
    assert ex_gd == [["Doc 1\nFact one."], ["Doc 2\nFact two."]]
    assert set(ex_ids) == {"d1", "d2"}

    ex_full_ids, ex_full_q, _, _, _ = build_bundle_benchmark_slice(hp_bundle, exclude_indices=[0], full_corpus=True)
    assert ex_full_q == ["Q1?", "Q2?"]
    assert set(ex_full_ids) == {"d0", "d1", "d2", "d3"}

    assert build_bundle_benchmark_slice(hp_bundle, selected_indices=[]) == ([], [], [], [], [])
    full_empty_ids, full_empty_q, _, _, _ = build_bundle_benchmark_slice(
        hp_bundle, exclude_indices=[0, 1, 2], full_corpus=True
    )
    assert full_empty_q == []
    assert set(full_empty_ids) == {"d0", "d1", "d2", "d3"}

    # NarrativeQA doc-prefix scoping: full_corpus=False scopes by <story_id>_, full_corpus=True keeps all
    nqa_docs = [
        {"idx": "storyA_0", "title": "A0", "text": "Alpha 0."},
        {"idx": "storyA_1", "title": "A1", "text": "Alpha 1."},
        {"idx": "storyB_0", "title": "B0", "text": "Beta 0."},
        {"idx": "storyC_0", "title": "C0", "text": "Gamma 0."},
    ]
    nqa_qs = [
        {"question": "QA?", "answer": "AnsA", "document": {"id": "storyA"}},
        {"question": "QB?", "answer": "AnsB", "document": {"id": "storyB"}},
        {"question": "QC?", "answer": "AnsC", "document": {"id": "storyC"}},
    ]
    nqa_bundle = prepare_sharded_dataset_bundle("narrativeqa", nqa_docs, nqa_qs, tmp_path / "nqa_scope")

    s_ids, s_q, s_gd, _, _ = build_bundle_benchmark_slice(nqa_bundle, selected_indices=[0, 2], full_corpus=False)
    assert s_q == ["QA?", "QC?"]
    assert s_gd is None
    assert s_ids == ["storyA_0", "storyA_1", "storyC_0"]

    m_ids, m_q, _, _, _ = build_bundle_benchmark_slice(nqa_bundle, max_queries=1, full_corpus=False)
    assert m_q == ["QA?"]
    assert m_ids == ["storyA_0", "storyA_1"]

    e_ids, e_q, _, _, _ = build_bundle_benchmark_slice(nqa_bundle, exclude_indices=[0], full_corpus=False)
    assert e_q == ["QB?", "QC?"]
    assert e_ids == ["storyB_0", "storyC_0"]

    full_sel_ids, full_sel_q, _, _, _ = build_bundle_benchmark_slice(nqa_bundle, selected_indices=[0], full_corpus=True)
    assert full_sel_q == ["QA?"]
    assert full_sel_ids == ["storyA_0", "storyA_1", "storyB_0", "storyC_0"]

    all_ids, all_q, _, _, _ = build_bundle_benchmark_slice(nqa_bundle, full_corpus=False)
    assert all_q == ["QA?", "QB?", "QC?"]
    assert all_ids == ["storyA_0", "storyA_1", "storyB_0", "storyC_0"]


def test_load_dataset_bundle_single_parse_and_non_full_slice_content_hash_hydration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hp_docs = [
        {"idx": "gold_1", "title": "Gold One", "text": "Alpha lunar telemetry."},
        {"idx": "gold_2", "title": "Gold Two", "text": "Beta orbital relay."},
        *[{"idx": f"dist_{i}", "title": f"Dist {i}", "text": f"Distractor prose {i}."} for i in range(8)],
    ]
    hp_qs = [
        {
            "question": "Q1?",
            "answer": "Alpha",
            "supporting_facts": [["Gold One", 0]],
            "context": [["Gold One", ["Alpha lunar telemetry."]], ["Gold Two", ["Beta orbital relay."]]],
        },
        {
            "question": "Q2?",
            "answer": "Beta",
            "supporting_facts": [["Gold Two", 0]],
            "context": [["Gold Two", ["Beta orbital relay."]]],
        },
    ]
    hp_bundle = prepare_sharded_dataset_bundle("hotpotqa", hp_docs, hp_qs, tmp_path / "hp")

    nq_docs = [
        {"idx": "nq_gold", "title": "NQ Gold", "text": "Target passage."},
        *[{"idx": f"nq_dist_{i}", "title": f"NQ Dist {i}", "text": f"Noise {i}."} for i in range(8)],
    ]
    nq_qs = [
        {"question": "Q_nq?", "answer": "Target", "expected_doc_ids": ["nq_gold"]},
        {"question": "Q_nq2?", "answer": "Noise", "expected_doc_ids": ["nq_dist_7"]},
    ]
    nq_bundle = prepare_sharded_dataset_bundle("nq", nq_docs, nq_qs, tmp_path / "nq")

    bytes_reads: list[Path] = []
    text_reads: list[Path] = []
    orig_read_bytes = Path.read_bytes
    orig_read_text = Path.read_text

    def spy_read_bytes(self: Path) -> bytes:
        bytes_reads.append(self)
        return orig_read_bytes(self)

    def spy_read_text(self: Path, encoding: str | None = None, errors: str | None = None) -> str:
        text_reads.append(self)
        return orig_read_text(self, encoding=encoding, errors=errors)

    monkeypatch.setattr(Path, "read_bytes", spy_read_bytes)
    monkeypatch.setattr(Path, "read_text", spy_read_text)

    # Normal load_dataset_bundle reads manifest.json once and hashes zero corpus/eval files
    loaded_hp = load_dataset_bundle(hp_bundle.root)
    assert loaded_hp == hp_bundle
    assert [p.name for p in bytes_reads] == ["manifest.json"]
    assert text_reads == []

    # verify=True also parses manifest.json once while verifying all document hashes
    bytes_reads.clear()
    assert load_dataset_bundle(hp_bundle.root, verify=True) == hp_bundle
    assert sum(1 for p in bytes_reads if p.name == "manifest.json") == 1
    assert sum(1 for p in bytes_reads if p.suffix == ".md") == len(hp_docs)

    # Non-full-corpus inline slice (hotpotqa) resolves via content_hash without reading distractors
    bytes_reads.clear()
    text_reads.clear()
    hp_ids, hp_q, hp_gd, hp_ga, hp_probes = build_bundle_benchmark_slice(loaded_hp, max_queries=1)
    assert hp_ids == ["gold_1", "gold_2"]
    assert hp_q == ["Q1?"]
    assert hp_gd == [["Gold One\nAlpha lunar telemetry."]]
    assert hp_ga == [["Alpha"]]
    assert hp_probes == ["Gold One\nAlpha lunar telemetry.", "Gold Two\nBeta orbital relay."]
    assert all(f"dist_{i}.md" not in p.name for p in text_reads for i in range(8))

    # Non-full-corpus expected_doc_ids slice (nq) hydrates only needed_ids without reading distractors
    bytes_reads.clear()
    text_reads.clear()
    nq_ids, nq_q, nq_gd, nq_ga, nq_probes = build_bundle_benchmark_slice(nq_bundle, max_queries=1)
    assert nq_ids == ["nq_gold"]
    assert nq_q == ["Q_nq?"]
    assert nq_gd == [["NQ Gold\nTarget passage."]]
    assert nq_ga == [["Target"]]
    assert nq_probes == ["NQ Gold\nTarget passage."]
    assert [p.name for p in text_reads] == ["nq_gold.md"]
