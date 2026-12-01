"""Tests for gold extraction, EnterpriseRAG-Bench partitioning, and disjoint benchmark slicing."""

from pathlib import Path
from typing import Any, cast

import pytest

from yaw.datasets import (
    DEFAULT_GEPA_DATASETS,
    build_benchmark_slice,
    build_bundle_benchmark_slice,
    extract_gold_answers,
    get_gold_docs,
    load_dataset_bundle,
    parse_dataset_slice_spec,
    partition_enterprise_rag_bench,
    prepare_sharded_dataset_bundle,
    resolve_slice_corpus_scope,
    select_disjoint_dev_indices,
)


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
