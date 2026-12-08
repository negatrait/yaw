"""Executable specifications for YAW benchmark slicing, evaluation, and integrity gates."""

from __future__ import annotations

import contextlib
import json
import re
import sqlite3
import tempfile
import unittest
from dataclasses import replace
from importlib import resources
from pathlib import Path
from typing import Any, override

import numpy as np
from numpy.typing import NDArray

import scripts.benchmark as benchmark_mod
from scripts.benchmark import (
    BASELINES,
    DATASET_REGISTRY,
    DATASETS,
    _build_arg_parser,
    _compute_pass_delta,
    _resolve_resume_path,
    _score_dpr_batched,
    _validate_passes,
    build_benchmark_slice,
    check_benchmark_integrity,
    get_gold_answers,
    get_gold_docs,
    load_dataset_files,
)
from yaw.core import ChunkPointer, YawConfig, YawRuntimeError, render_document_text
from yaw.datasets import document_identity, prepare_dataset_bundle, resolve_dataset_name, score_retrieval_recalls
from yaw.pipeline import chunk_file_content, close_pipeline, start_pipeline, update_pipeline_once
from yaw.retrieval import (
    build_retrieval_index,
    dedup_ranked_positions,
    empty_retrieval_index,
    hydrate_passage,
    hydrate_ranked_passages,
    open_readonly_db,
    search_index,
)


def selected_texts(ids: list[str], corpus: list[dict[str, Any]]) -> list[str]:
    by_id = {document_identity(row): render_document_text(str(row["title"]), str(row["text"])) for row in corpus}
    return [by_id[document_id] for document_id in ids]


class DatasetSliceTests(unittest.TestCase):
    @override
    def setUp(self) -> None:
        self.musique_samples = [
            {
                "id": "m1",
                "question": "What county is Erik Hort's birthplace a part of?",
                "answer": "Rockland County",
                "answer_aliases": ["Rockland County, New York"],
                "paragraphs": [
                    {
                        "title": "Erik Hort",
                        "paragraph_text": "Erik Hort was born in Montebello.",
                        "is_supporting": True,
                    },
                    {
                        "title": "Montebello",
                        "paragraph_text": "Montebello is in Rockland County.",
                        "is_supporting": True,
                    },
                    {
                        "title": "Distractor 1",
                        "paragraph_text": "Unrelated text.",
                        "is_supporting": False,
                    },
                ],
            },
            {
                "id": "m2",
                "question": "What is George Rankin's occupation?",
                "answer": ["Politician"],
                "paragraphs": [
                    {
                        "title": "George Rankin",
                        "paragraph_text": "George Rankin is a politician.",
                        "is_supporting": True,
                    },
                    {
                        "title": "Distractor 2",
                        "paragraph_text": "More unrelated text.",
                        "is_supporting": False,
                    },
                ],
            },
        ]
        self.musique_corpus = [
            {"title": "Erik Hort", "text": "Erik Hort was born in Montebello."},
            {"title": "Montebello", "text": "Montebello is in Rockland County."},
            {"title": "Distractor 1", "text": "Unrelated text."},
            {"title": "George Rankin", "text": "George Rankin is a politician."},
            {"title": "Distractor 2", "text": "More unrelated text."},
            {"title": "Extra Corpus Doc", "text": "Only in full corpus."},
        ]

    def test_musique_gold_docs_and_answers_preserve_aliases_and_order(self) -> None:
        gold_docs = get_gold_docs(self.musique_samples, "musique")
        self.assertEqual(
            gold_docs,
            [
                [
                    "Erik Hort\nErik Hort was born in Montebello.",
                    "Montebello\nMontebello is in Rockland County.",
                ],
                ["George Rankin\nGeorge Rankin is a politician."],
            ],
        )
        gold_answers = get_gold_answers(self.musique_samples)
        self.assertEqual(
            gold_answers,
            [["Rockland County", "Rockland County, New York"], ["Politician"]],
        )

    def test_2wiki_and_hotpotqa_supporting_facts_separator_contract(self) -> None:
        sample = {
            "question": "Who directed film X?",
            "answer": "Director Y",
            "supporting_facts": [["Film X", 0]],
            "context": [
                ["Film X", ["Sentence one.", "Sentence two."]],
                ["Other", ["Ignored sentence."]],
            ],
        }
        wiki_gold = get_gold_docs([sample], "2wikimultihopqa")
        hotpot_gold = get_gold_docs([sample], "hotpotqa")
        self.assertEqual(wiki_gold, [["Film X\nSentence one. Sentence two."]])
        self.assertEqual(hotpot_gold, [["Film X\nSentence one.Sentence two."]])

    def test_slice_invariant_gold_docs_always_subset_of_candidate_docs(self) -> None:
        for max_q in (1, 2):
            doc_ids, queries, gold_docs, gold_answers = build_benchmark_slice(
                "musique",
                self.musique_samples,
                self.musique_corpus,
                max_queries=max_q,
                full_corpus=False,
            )
            docs = selected_texts(doc_ids, self.musique_corpus)
            self.assertIsNotNone(gold_docs)
            assert gold_docs is not None
            self.assertEqual(len(queries), max_q)
            self.assertEqual(len(gold_docs), max_q)
            self.assertEqual(len(gold_answers), max_q)
            self.assertEqual(len(docs), len(set(docs)), "Candidate docs must be deduplicated")
            for g in gold_docs:
                self.assertTrue(set(g).issubset(set(docs)))
            self.assertNotIn("Extra Corpus Doc\nOnly in full corpus.", docs)

    def test_full_corpus_flag_includes_entire_corpus(self) -> None:
        doc_ids, queries, _, _ = build_benchmark_slice(
            "musique", self.musique_samples, self.musique_corpus, max_queries=1, full_corpus=True
        )
        docs = selected_texts(doc_ids, self.musique_corpus)
        self.assertEqual(len(queries), 1)
        self.assertEqual(len(docs), 6)
        self.assertIn("Extra Corpus Doc\nOnly in full corpus.", docs)

    def test_negative_boundaries_on_malformed_samples_and_max_queries(self) -> None:
        with self.assertRaises(ValueError):
            build_benchmark_slice("musique", self.musique_samples, self.musique_corpus, max_queries=0)
        with self.assertRaises(ValueError):
            get_gold_docs([{"question": "No context fields"}], "musique")
        with self.assertRaises(ValueError):
            get_gold_answers([{"question": "No answer field"}])
        with self.assertRaises(ValueError):
            get_gold_answers([{"question": "Null answer", "answer": None}])

    def test_load_dataset_files_reads_local_disk_without_network(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "sample.json").write_text(json.dumps(self.musique_samples), encoding="utf-8")
            (tmp_path / "sample_corpus.json").write_text(json.dumps(self.musique_corpus[:3]), encoding="utf-8")
            prepare_dataset_bundle("sample", tmp_path / "sample_corpus.json", tmp_path / "sample.json", tmp_path)
            samples, corpus = load_dataset_files("sample", dataset_dir=tmp_path)
            self.assertEqual(len(samples), 2)
            self.assertEqual(len(corpus), 3)

            (tmp_path / "sample_corpus.json").unlink()
            sliced_samples, empty_corpus = load_dataset_files(
                "sample",
                dataset_dir=tmp_path,
                max_queries=1,
                include_corpus=False,
            )
            self.assertEqual(len(sliced_samples), 1)
            self.assertEqual(empty_corpus, [])
            with self.assertRaises(ValueError):
                load_dataset_files("sample", dataset_dir=tmp_path, max_queries=0, include_corpus=False)

    def test_dataset_aliasing_and_registry_resolution(self) -> None:
        rejected_aliases = (
            "2wiki",
            "hotpot",
            "naturalquestions",
            "nq_rear",
            "narrative",
            "enterprise",
            "enterprise_rag_bench",
        )
        for alias in rejected_aliases:
            with self.assertRaises(ValueError):
                resolve_dataset_name(alias)

        expected_registry = {
            "sample": ("sample.json", "sample_corpus.json"),
            "2wikimultihopqa": ("2wikimultihopqa.json", "2wikimultihopqa_corpus.json"),
            "hotpotqa": ("hotpotqa.json", "hotpotqa_corpus.json"),
            "musique": ("musique.json", "musique_corpus.json"),
            "nq": ("nq_rear.json", "nq_rear_corpus.json"),
            "popqa": ("popqa.json", "popqa_corpus.json"),
            "lveval": ("lveval.json", "lveval_corpus.json"),
            "narrativeqa": ("narrativeqa_dev_10_doc.json", "narrativeqa_dev_10_doc_corpus.json"),
            "case_study_university": (
                "case_study_university.json",
                "case_study_university_corpus.json",
            ),
            "enterprise_rag_bench_dev": (
                "enterprise_rag_bench_dev_questions.json",
                "enterprise_rag_bench_dev_corpus.json",
            ),
            "enterprise_rag_bench_bench": (
                "enterprise_rag_bench_bench_questions.json",
                "enterprise_rag_bench_bench_corpus.json",
            ),
        }
        for name, files in expected_registry.items():
            self.assertEqual(resolve_dataset_name(name), name)
            self.assertEqual(DATASET_REGISTRY.get(name), files)

        for ds in DATASETS:
            self.assertIn(ds, DATASET_REGISTRY)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "nq_rear.json").write_text(
                json.dumps([{"question": "Q1", "reference": ["A1"], "contexts": []}]),
                encoding="utf-8",
            )
            (tmp_path / "nq_rear_corpus.json").write_text(json.dumps([]), encoding="utf-8")
            prepare_dataset_bundle("nq", tmp_path / "nq_rear_corpus.json", tmp_path / "nq_rear.json", tmp_path)
            samples, _ = load_dataset_files("nq", dataset_dir=tmp_path)
            self.assertEqual(len(samples), 1)
            self.assertEqual(samples[0]["question"], "Q1")

            for alias in ("naturalquestions", "nq_rear"):
                with self.assertRaises(ValueError):
                    load_dataset_files(alias, dataset_dir=tmp_path)

    def test_distractor_padding_in_benchmark_slice(self) -> None:
        samples: list[dict[str, Any]] = [
            {
                "question": f"Question {i}?",
                "reference": [f"Ans {i}"],
                "contexts": [
                    {"title": f"Doc {i}", "text": f"Content {i}", "is_supporting": True},
                    {"title": f"Distractor {i}", "text": f"Noise {i}", "is_supporting": False},
                ],
            }
            for i in range(15)
        ]
        corpus = [{"title": c["title"], "text": c["text"]} for q in samples for c in q["contexts"]]
        doc_ids, queries, gold_docs, gold_answers = build_benchmark_slice(
            "nq", samples, corpus=corpus, max_queries=2, index_queries=4, full_corpus=False
        )
        docs = selected_texts(doc_ids, corpus)
        self.assertIsNotNone(gold_docs)
        assert gold_docs is not None
        self.assertEqual(len(queries), 2)
        self.assertEqual(len(gold_docs), 2)
        self.assertEqual(len(gold_answers), 2)
        self.assertIn("Doc 0\nContent 0", docs)
        self.assertIn("Distractor 0\nNoise 0", docs)
        self.assertIn("Doc 3\nContent 3", docs)
        self.assertIn("Distractor 3\nNoise 3", docs)
        self.assertNotIn("Doc 4\nContent 4", docs)

        doc_ids_def, queries_def, gold_docs_def, _ = build_benchmark_slice(
            "nq", samples, corpus=corpus, max_queries=10, index_queries=None, full_corpus=False
        )
        docs_def = selected_texts(doc_ids_def, corpus)
        self.assertIsNotNone(gold_docs_def)
        assert gold_docs_def is not None
        self.assertEqual(len(queries_def), 10)
        self.assertEqual(len(gold_docs_def), 10)
        self.assertIn("Doc 13\nContent 13", docs_def)
        self.assertNotIn("Doc 14\nContent 14", docs_def)

        with self.assertRaises(ValueError):
            build_benchmark_slice("nq", samples, corpus=corpus, max_queries=2, index_queries=0)

    def test_nq_gold_extraction(self) -> None:
        samples = [
            {
                "question": "who has the oldest team in the nba",
                "reference": ["Sacramento Kings", "New York Knickerbockers"],
                "answer_aliases": ["Kings", "Knicks"],
                "contexts": [
                    {
                        "title": "Eddie Gottlieb",
                        "text": "Basketball Association...",
                        "is_supporting": True,
                    },
                    {"title": "Unrelated", "text": "Some text...", "is_supporting": False},
                ],
            }
        ]
        gold_answers = get_gold_answers(samples)
        self.assertEqual(
            gold_answers,
            [["Sacramento Kings", "New York Knickerbockers", "Kings", "Knicks"]],
        )
        gold_docs = get_gold_docs(samples, "nq")
        self.assertEqual(gold_docs, [["Eddie Gottlieb\nBasketball Association..."]])

    def test_popqa_gold_extraction(self) -> None:
        samples = [
            {
                "question": "What is George Rankin's occupation?",
                "obj": "politician",
                "o_wiki_title": "Politician",
                "possible_answers": '["politician", "political leader", "political figure"]',
                "o_aliases": '["statesman"]',
                "paragraphs": [
                    {
                        "title": "George Rankin",
                        "text": "George was a politician.",
                        "is_supporting": True,
                    },
                    {"title": "Irrelevant", "text": "Irrelevant text.", "is_supporting": False},
                ],
            },
            {
                "question": "Native list possible answers test",
                "obj": "author",
                "possible_answers": ["author", "writer"],
                "paragraphs": [
                    {
                        "title": "Author Doc",
                        "paragraph_text": "Author text.",
                        "is_supporting": True,
                    },
                ],
            },
        ]
        gold_answers = get_gold_answers(samples)
        self.assertEqual(
            gold_answers[0],
            ["politician", "Politician", "political leader", "political figure", "statesman"],
        )
        self.assertEqual(gold_answers[1], ["author", "writer"])

        gold_docs = get_gold_docs(samples, "popqa")
        assert gold_docs is not None
        self.assertEqual(gold_docs[0], ["George Rankin\nGeorge was a politician."])
        self.assertEqual(gold_docs[1], ["Author Doc\nAuthor text."])

    def test_lveval_gold_extraction(self) -> None:
        samples = [
            {
                "question": "Who is Poly Ii, Duke Of Bob's paternal grandfather?",
                "answers": ["Arenas"],
                "gold_ans": "Arenas",
                "context": (
                    "### Passage 1\n"
                    "Arenas de Savoie, duc de Bob was a military commander.\n"
                    "### Passage 2\n"
                    "Formula Renault season was in 2003.\n"
                ),
            }
        ]
        gold_answers = get_gold_answers(samples)
        self.assertEqual(gold_answers, [["Arenas"]])
        self.assertIsNone(get_gold_docs(samples, "lveval"))

        corpus = [
            {"title": "", "text": text.strip()}
            for text in re.split(r"### Passage \d+\n", samples[0]["context"])
            if text.strip()
        ]
        doc_ids, queries, s_gold, _ = build_benchmark_slice(
            "lveval", samples, corpus=corpus, max_queries=1, index_queries=2, full_corpus=False
        )
        slice_docs = selected_texts(doc_ids, corpus)
        self.assertEqual(len(queries), 1)
        self.assertIsNone(s_gold)
        self.assertEqual(len(slice_docs), len(corpus))

    def test_narrativeqa_gold_extraction(self) -> None:
        samples = [
            {
                "question": "What is Mary Horowitz's job?",
                "answer": [
                    "She is a crossword writer for the Sacramento Herald.",
                    "Crossword puzzle writer.",
                ],
                "document": {
                    "id": "doc123",
                    "summary": {
                        "title": "All About Steve",
                        "text": "Mary Horowitz, a crossword puzzle writer for the Sacramento Herald.",
                    },
                },
            }
        ]
        gold_answers = get_gold_answers(samples)
        self.assertEqual(
            gold_answers,
            [["She is a crossword writer for the Sacramento Herald.", "Crossword puzzle writer."]],
        )
        self.assertIsNone(get_gold_docs(samples, "narrativeqa"))

        corpus = [
            {"idx": "doc123_0", "title": "Script", "text": "Unrelated scene."},
            {"idx": "doc123_1", "title": "Script", "text": "Mary works as a crossword writer for the Herald."},
            {"idx": "other_0", "title": "Other", "text": "Different document."},
        ]
        self.assertIsNone(get_gold_docs(samples, "narrativeqa", corpus=corpus))

        doc_ids, queries, s_gold, _ = build_benchmark_slice(
            "narrativeqa", samples, corpus, max_queries=1, index_queries=2, full_corpus=False
        )
        slice_docs = selected_texts(doc_ids, corpus)
        self.assertEqual(len(queries), 1)
        self.assertIsNone(s_gold)
        self.assertEqual(len(slice_docs), len(corpus))

    def test_enterprise_rag_bench_expected_doc_ids_slicing_and_bundle(self) -> None:
        documents = [
            {"idx": "doc-a", "title": "Spec A", "text": "Service A listens on port 8080."},
            {"idx": "doc-b", "title": "Spec B", "text": "Service B uses SQLite WAL."},
            {"idx": "distractor", "title": "Noise", "text": "Unrelated archive notes."},
        ]
        questions = [
            {
                "question_id": "q1",
                "question": "What port does Service A use?",
                "gold_answer": "8080",
                "expected_doc_ids": ["doc-a"],
            }
        ]
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            cp, qp = root / "corpus.json", root / "questions.json"
            cp.write_text(json.dumps(documents), encoding="utf-8")
            qp.write_text(json.dumps(questions), encoding="utf-8")
            bundle = prepare_dataset_bundle("enterprise_rag_bench_dev", cp, qp, root / "outputs/datasets")
            loaded_q, loaded_c = load_dataset_files("enterprise_rag_bench_dev", dataset_dir=root / "outputs/datasets")
            doc_ids, queries, gold_docs, gold_answers = build_benchmark_slice(
                "enterprise_rag_bench_dev", loaded_q, loaded_c, max_queries=1
            )
            self.assertEqual(len(bundle.documents), 3)
            self.assertEqual(doc_ids, ["doc-a", "doc-b", "distractor"])
            self.assertEqual(queries, ["What port does Service A use?"])
            self.assertEqual(gold_docs, [["Spec A\nService A listens on port 8080."]])
            self.assertEqual(gold_answers, [["8080"]])

    def test_paper_baselines_and_catalog_consistency(self) -> None:
        for name in ("musique", "2wikimultihopqa", "hotpotqa", "nq", "popqa", "lveval", "narrativeqa"):
            self.assertIn(name, BASELINES)
            entry = BASELINES[name]["monkeypatched_hipporag"]
            for key in ("Recall@1", "Recall@2", "Recall@5", "ExactMatch", "F1"):
                self.assertIn(key, entry)
            self.assertGreater(entry["indexing_seconds"], 0.0)
            self.assertGreater(entry["evaluation_seconds"], 0.0)
            self.assertGreater(entry["elapsed_seconds"], 0.0)

        spec = json.loads(resources.files("yaw").joinpath("baselines.json").read_text(encoding="utf-8"))
        self.assertEqual(set(spec["datasets"]), set(DATASETS))
        self.assertEqual(spec["baselines"], BASELINES)


class EvaluationAndIntegrityTests(unittest.TestCase):
    def test_integrity_gate_catches_silent_failures(self) -> None:
        valid_records = [
            {
                "question": "Q1?",
                "answer": "Rockland County",
                "retrieved_chunk_ids": [101],
            },
            {
                "question": "Q2?",
                "answer": "Politician",
                "retrieved_chunk_ids": [],
            },
        ]
        valid_graph = {"num_passage_nodes": 5, "num_indexed_docs": 5}
        self.assertEqual(
            check_benchmark_integrity(valid_records, valid_graph, expected_doc_count=5),
            [],
        )

        # Trap 1: indexing/extraction errors and qa errors
        errs = check_benchmark_integrity(
            valid_records,
            valid_graph,
            expected_doc_count=5,
            extraction_errors=["ValueError: bad"],
            qa_errors=["TimeoutError: qa"],
        )
        self.assertTrue(any("extraction_llm" in e for e in errs))
        self.assertTrue(any("qa_llm" in e for e in errs))

        # Trap 2: passage/doc count mismatch, partial drop hidden behind multi-chunk count, and zero chunks
        errs = check_benchmark_integrity(
            valid_records,
            {"num_passage_nodes": 0, "num_indexed_docs": 0},
            expected_doc_count=5,
        )
        self.assertTrue(any("passage count" in e.lower() for e in errs))
        self.assertTrue(any("no chunks indexed" in e.lower() for e in errs))

        drop_errs = check_benchmark_integrity(
            valid_records,
            {"num_passage_nodes": 8, "num_indexed_docs": 4},
            expected_doc_count=5,
        )
        self.assertEqual(drop_errs, ["Index passage count mismatch: 4 != 5"])

        # Trap 3: all retrieved_chunk_ids/graph_seeds empty on multi-query benchmark
        no_seed_records = [{**r, "retrieved_chunk_ids": []} for r in valid_records]
        errs = check_benchmark_integrity(no_seed_records, valid_graph, expected_doc_count=5)
        self.assertTrue(any("empty retrieval results" in e for e in errs))


class PaperParityGateTests(unittest.TestCase):
    def test_popqa_slice_pads_to_at_least_two_passages_per_index_query(self) -> None:
        samples: list[dict[str, Any]] = [
            {
                "question": f"PopQA Q{i}?",
                "obj": f"Ans{i}",
                "paragraphs": [
                    {"title": f"PopDoc{i}", "text": f"PopText{i}", "is_supporting": True},
                ],
            }
            for i in range(10)
        ]
        corpus = [{"title": p["title"], "text": p["text"]} for q in samples for p in q["paragraphs"]]
        doc_ids, queries, gold_docs, _ = build_benchmark_slice(
            "popqa", samples, corpus=corpus, max_queries=2, index_queries=4, full_corpus=False
        )
        self.assertEqual(len(queries), 2)
        self.assertIsNotNone(gold_docs)
        assert gold_docs is not None
        self.assertEqual(len(gold_docs), 2)
        self.assertEqual(len(doc_ids), 8)
        docs = selected_texts(doc_ids, corpus)
        for g in gold_docs:
            self.assertTrue(set(g).issubset(set(docs)))

    def test_maxp_passage_hydration_and_retrieval_recall_parity_on_split_passages(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_path = Path(tmp_str)
            corpus_dir = tmp_path / "corpus"
            corpus_dir.mkdir()

            long_body = (
                "Montebello is an incorporated village in the town of Ramapo, Rockland County, New York. "
                "Erik Hort was born in Montebello and grew up near the Hudson Valley region.\n\n"
                "Rockland County is the southernmost county on the west side of the Hudson River in New York. "
                "The county seat of Rockland County is New City, and it borders Bergen County, New Jersey.\n\n"
                "Additional historical records confirm that Montebello was incorporated as a village in 1986 "
                "within the town of Ramapo in Rockland County."
            )
            full_gold_passage = f"Montebello\n{long_body}"
            (corpus_dir / "montebello.md").write_text(f"# Montebello\n\n{long_body}\n", encoding="utf-8")
            (corpus_dir / "albany.md").write_text(
                "# Albany\n\nAlbany is the capital city of the U.S. state of New York and seat of Albany County.\n",
                encoding="utf-8",
            )

            def semantic_embed(texts: list[str]) -> NDArray[np.float32]:
                out = []
                for t in texts:
                    low = t.lower()
                    v = np.array(
                        [
                            1.0 if "montebello" in low or "erik hort" in low else 0.1,
                            1.0 if "rockland" in low else 0.1,
                            0.5,
                            0.2,
                        ],
                        dtype=np.float32,
                    )
                    v /= np.linalg.norm(v)
                    out.append(v)
                return np.vstack(out)

            cfg = YawConfig(
                workspace_root=tmp_path,
                corpus_root=corpus_dir,
                db_path=tmp_path / ".yaw" / "yaw.db",
                lock_path=tmp_path / ".yaw" / "yaw.db.lock",
                state_dir=tmp_path / ".yaw" / "coco_lmdb",
                log_path=tmp_path / ".yaw" / "yaw.log",
                status_path=tmp_path / ".yaw" / "status.json",
                chunk_size=180,
                chunk_overlap=20,
                min_chunk_size=30,
            )
            session = start_pipeline(cfg, embed_fn=semantic_embed, live=False)
            try:
                update_pipeline_once(session)
            finally:
                close_pipeline(session)

            assert cfg.db_path is not None
            with contextlib.closing(open_readonly_db(cfg.db_path)) as conn:
                idx = build_retrieval_index(
                    conn,
                    expected_embedding_model=cfg.embedding_model,
                    expected_task_mode=cfg.embedding_task_mode,
                )
                self.assertGreaterEqual(idx.size, 3)
                q_vec = semantic_embed(["task: question answering | query: Which county is Erik Hort born in?"])[0]
                q_text = "Which county is Erik Hort's birthplace part of?"
                res_pool = search_index(idx, q_vec, query_text=q_text, conn=conn, top_k=5, pool_k=50)
                ranked_none_pool = search_index(idx, q_vec, query_text=q_text, conn=conn, top_k=None, pool_k=50).ranked
                self.assertGreaterEqual(len(ranked_none_pool), 2)
                self.assertLessEqual(len(ranked_none_pool), len(res_pool.ranked))
                self.assertEqual(res_pool.ranked[: len(ranked_none_pool)], ranked_none_pool)
                ranked_deduped = search_index(idx, q_vec, query_text=q_text, conn=conn, top_k=50).ranked
                expected_deduped = tuple(
                    (cid, sc)
                    for _, cid, sc in dedup_ranked_positions(idx, res_pool.ranked, limit=50, include_island=True)
                )
                self.assertEqual(ranked_deduped, expected_deduped)
                ranked = res_pool.ranked
                hits = hydrate_ranked_passages(idx, ranked, corpus_dir, conn=conn, top_k=5)
                self.assertEqual([hp.pointer.rel_posix_path for hp in hits], ["montebello.md", "albany.md"])
                mont_lines = (corpus_dir / "montebello.md").read_text(encoding="utf-8").splitlines()
                self.assertEqual(hits[0].resolved_start_line, 1)
                self.assertEqual(hits[0].resolved_end_line, len(mont_lines))
                self.assertTrue(hits[0].text.startswith("# Montebello\n"))
                self.assertFalse(hits[0].text.startswith("Montebello\n# Montebello"))
                self.assertIn("Montebello is an incorporated village", hits[0].text)
                self.assertIn("Rockland County is the southernmost county", hits[0].text)
                self.assertIn("incorporated as a village in 1986", hits[0].text)

                exact = hydrate_passage(hits[0].pointer, corpus_dir)
                self.assertEqual(exact.resolved_start_line, hits[0].pointer.start_line)
                self.assertEqual(exact.resolved_end_line, hits[0].pointer.end_line)
                self.assertNotEqual(
                    (exact.resolved_start_line, exact.resolved_end_line),
                    (hits[0].resolved_start_line, hits[0].resolved_end_line),
                )
                self.assertLess(len(exact.text), len(hits[0].text))

                overall, _ = score_retrieval_recalls(
                    gold_docs=[[full_gold_passage]],
                    retrieved_docs=[[hp.text for hp in hits]],
                    k_list=[1, 2, 5],
                )
                self.assertEqual(overall["Recall@1"], 1.0)

    def test_benchmark_bundle_snapshot_is_complete_and_source_aligned(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            cp, qp = root / "corpus.json", root / "questions.json"
            cp.write_text(json.dumps([{"idx": "a", "title": "A", "text": "Grounded text"}]), encoding="utf-8")
            qp.write_text(json.dumps([{"question": "Evaluation only", "answer": "Secret"}]), encoding="utf-8")
            bundle = prepare_dataset_bundle("sample", cp, qp, root / "prepared")
            doc = bundle.documents[0]
            self.assertEqual(doc.path, "documents/a.md")
            raw_md = (bundle.root / doc.path).read_text(encoding="utf-8")
            self.assertEqual(raw_md, "# A\n\nGrounded text\n")
            pieces = chunk_file_content(f"{bundle.dataset}/{doc.path}", raw_md, min_chunk_size=1)
            self.assertEqual(len(pieces), 1)
            piece = pieces[0]
            ptr = ChunkPointer(
                chunk_id=piece.chunk_id,
                rel_path=piece.rel_path,
                source_hash=piece.source_hash,
                start_line=piece.start_line,
                end_line=piece.end_line,
                char_start=piece.char_start,
                char_end=piece.char_end,
                ast_island_start=piece.ast_island_start,
                ast_island_end=piece.ast_island_end,
                title=piece.title,
            )
            self.assertIn("/documents/", ptr.rel_posix_path)
            self.assertEqual(hydrate_passage(ptr, bundle.root.parent).text, piece.body)

    def test_score_dpr_batched_multiblock_tile_parity_and_errors(self) -> None:
        rng = np.random.default_rng(123)
        n_rows, dim, n_queries, pool_k = 210, 64, 15, 12
        raw = rng.standard_normal((n_rows, dim)).astype(np.float32)
        f16 = raw.astype("<f2")
        f32 = f16.astype(np.float32)
        ref_mat = f32 / np.linalg.norm(f32, axis=1, keepdims=True)
        q_vecs = rng.standard_normal((n_queries, dim)).astype(np.float32)
        q_vecs /= np.linalg.norm(q_vecs, axis=1, keepdims=True)
        cids = np.arange(100, 100 + n_rows * 2, 2, dtype=np.int64)
        idx = replace(empty_retrieval_index(), chunk_ids=cids, dim=dim)

        with contextlib.closing(sqlite3.connect(":memory:")) as conn:
            conn.execute("CREATE TABLE chunks (chunk_id INTEGER PRIMARY KEY, embedding_f16 BLOB NOT NULL)")
            conn.executemany(
                "INSERT INTO chunks VALUES (?, ?)",
                [(int(cids[i]), f16[i].tobytes()) for i in range(n_rows)],
            )
            got = _score_dpr_batched(conn, idx, q_vecs, pool_k, batch_size=37, query_tile=4)
            self.assertEqual(len(got), n_queries)
            full_scores = (ref_mat @ q_vecs.T).T
            for qi in range(n_queries):
                order = np.lexsort((np.arange(n_rows, dtype=np.int64), -full_scores[qi]))[:pool_k]
                exp_ids = [int(cids[int(p)]) for p in order]
                exp_sc = [float(full_scores[qi, int(p)]) for p in order]
                self.assertEqual([c for c, _ in got[qi]], exp_ids)
                self.assertTrue(np.allclose([s for _, s in got[qi]], exp_sc, atol=1e-6))

            # Tied scores spanning > k_blk rows inside a block preserve lowest-chunk_id order
            with contextlib.closing(sqlite3.connect(":memory:")) as tie_conn:
                tie_conn.execute("CREATE TABLE chunks (chunk_id INTEGER PRIMARY KEY, embedding_f16 BLOB)")
                tie_f16 = f16.copy()
                # Make 20 rows inside block 0 (batch_size=37) and 5 rows in block 1 identical to row 0
                for p in (2, 7, 11, 14, 19, 25, 29, 33, 36, 40, 44):
                    tie_f16[p] = tie_f16[0]
                tie_f32 = tie_f16.astype(np.float32)
                tie_ref = tie_f32 / np.linalg.norm(tie_f32, axis=1, keepdims=True)
                tie_q = tie_ref[[0, 1]].copy()
                tie_conn.executemany(
                    "INSERT INTO chunks VALUES (?, ?)",
                    [(int(cids[i]), tie_f16[i].tobytes()) for i in range(n_rows)],
                )
                tie_got = _score_dpr_batched(tie_conn, idx, tie_q, 6, batch_size=37, query_tile=4)
                tie_full = (tie_ref @ tie_q.T).T
                for qi in range(2):
                    order = np.lexsort((np.arange(n_rows, dtype=np.int64), -tie_full[qi]))[:6]
                    self.assertEqual([c for c, _ in tie_got[qi]], [int(cids[int(p)]) for p in order])

                # NULL embedding BLOB fails fast with RuntimeError
                tie_conn.execute("UPDATE chunks SET embedding_f16 = NULL WHERE chunk_id = ?", (int(cids[3]),))
                with self.assertRaises(RuntimeError):
                    _score_dpr_batched(tie_conn, idx, tie_q, 6, batch_size=37, query_tile=4)

            # NaN vector fails fast with RuntimeError
            conn.execute(
                "UPDATE chunks SET embedding_f16 = ? WHERE chunk_id = ?",
                (np.full(dim, np.nan, dtype="<f2").tobytes(), int(cids[5])),
            )
            with self.assertRaises(RuntimeError):
                _score_dpr_batched(conn, idx, q_vecs, pool_k, batch_size=37, query_tile=4)

    def test_benchmark_cli_flags_and_canonical_engine_imports(self) -> None:
        source = Path(benchmark_mod.__file__).read_text(encoding="utf-8")
        for forbidden in ("start_pipeline", "update_pipeline_once", "close_pipeline", "search_index", "make_qa_tools"):
            self.assertNotIn(forbidden, source)

        parser = _build_arg_parser()
        default_args = parser.parse_args([])
        self.assertEqual(default_args.passes, 1)
        self.assertIsNone(default_args.enable_scout)
        self.assertFalse(default_args.disjoint)

        enabled_args = parser.parse_args(["--passes", "2", "--enable-scout", "--disjoint"])
        self.assertEqual(enabled_args.passes, 2)
        self.assertIs(enabled_args.enable_scout, True)
        self.assertTrue(enabled_args.disjoint)

        disabled_args = parser.parse_args(["--no-enable-scout"])
        self.assertIs(disabled_args.enable_scout, False)

        self.assertEqual(_validate_passes(2), 2)
        for bad in (0, -1, True):
            with self.assertRaises(ValueError):
                _validate_passes(bad)

        ckpt_dir = Path("resume")
        self.assertIsNone(_resolve_resume_path(None, "musique", 1, 1))
        self.assertEqual(_resolve_resume_path(ckpt_dir, "musique", 1, 1), ckpt_dir / "musique_records.jsonl")
        self.assertEqual(_resolve_resume_path(ckpt_dir, "musique", 2, 2), ckpt_dir / "musique_pass2_records.jsonl")

        delta = _compute_pass_delta(
            {
                "retrieval": {"Recall@1": 0.0, "Recall@2": 0.5, "Recall@5": 1.0},
                "qa": {"ExactMatch": 0.0, "F1": 0.25},
                "graph": {"num_wiki_docs": 0},
            },
            {
                "retrieval": {"Recall@1": 1.0, "Recall@2": 1.0, "Recall@5": 1.0},
                "qa": {"ExactMatch": 1.0, "F1": 1.0},
                "graph": {"num_wiki_docs": 1},
            },
        )
        self.assertEqual(
            delta,
            {"Recall@1": 1.0, "Recall@2": 0.5, "Recall@5": 0.0, "ExactMatch": 1.0, "F1": 0.75, "num_wiki_docs": 1},
        )

    def test_score_bm25_query_and_fuse_rrf_rankings_real_sqlite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_path = Path(tmp_str)
            corpus_dir = tmp_path / "corpus"
            wiki_dir = tmp_path / "wiki"
            corpus_dir.mkdir()
            wiki_dir.mkdir()

            (corpus_dir / "gold_cobalt.md").write_text(
                "# Cobalt Sterilization\n\nMüller's Cobalt-60 gamma irradiation sterilization protocol.\n",
                encoding="utf-8",
            )
            (corpus_dir / "distractor_a.md").write_text(
                "# Aerogel Insulation\n\nSilica aerogel thermal insulation blanket.\n",
                encoding="utf-8",
            )
            (corpus_dir / "distractor_b.md").write_text(
                "# Titanium Bracket\n\nTitanium alloy structural mounting bracket.\n",
                encoding="utf-8",
            )
            (wiki_dir / "wiki_cobalt.md").write_text(
                "# Wiki Cobalt Note\n\nMüller's Cobalt-60 gamma sterilization summary card.\n",
                encoding="utf-8",
            )

            def det_embed(texts: list[str]) -> NDArray[np.float32]:
                out = []
                for t in texts:
                    low = t.lower()
                    v = np.array(
                        [
                            1.0 if "aerogel" in low else 0.2,
                            1.0 if "titanium" in low else 0.2,
                            1.0 if "cobalt" in low else 0.2,
                            0.1,
                        ],
                        dtype=np.float32,
                    )
                    v /= np.linalg.norm(v)
                    out.append(v)
                return np.vstack(out)

            cfg = YawConfig(
                workspace_root=tmp_path,
                corpus_root=corpus_dir,
                wiki_root=wiki_dir,
                db_path=tmp_path / ".yaw" / "yaw.db",
                lock_path=tmp_path / ".yaw" / "yaw.db.lock",
                state_dir=tmp_path / ".yaw" / "coco_lmdb",
                log_path=tmp_path / ".yaw" / "yaw.log",
                status_path=tmp_path / ".yaw" / "status.json",
                min_chunk_size=10,
            )
            session = start_pipeline(cfg, embed_fn=det_embed, live=False)
            try:
                update_pipeline_once(session)
            finally:
                close_pipeline(session)

            assert cfg.db_path is not None
            with contextlib.closing(open_readonly_db(cfg.db_path)) as conn:
                idx = build_retrieval_index(
                    conn,
                    expected_embedding_model=cfg.embedding_model,
                    expected_task_mode=cfg.embedding_task_mode,
                )
                bm25_hits = benchmark_mod._score_bm25_query(conn, idx, "Müller's Cobalt-60 sterilization?", 80)
                self.assertEqual(len(bm25_hits), 1)
                gold_cid, bm25_score = bm25_hits[0]
                gold_pos = idx.pos_of(gold_cid)
                self.assertIsNotNone(gold_pos)
                assert gold_pos is not None
                self.assertEqual(idx.rel_path_at(gold_pos), "gold_cobalt.md")
                self.assertLess(bm25_score, 0.0)
                self.assertEqual(benchmark_mod._score_bm25_query(conn, idx, "?!...", 80), [])

                dist_cids = [
                    int(idx.chunk_ids[p])
                    for p in range(idx.size)
                    if idx.rel_path_at(p) in {"distractor_a.md", "distractor_b.md"}
                ]
                self.assertEqual(len(dist_cids), 2)
                dpr_ranked = [(dist_cids[0], 0.99), (dist_cids[1], 0.95), (gold_cid, 0.80)]
                fused = benchmark_mod._fuse_rrf_rankings(dpr_ranked, bm25_hits, k_rrf=60, pool_k=80)
                self.assertEqual(fused[0][0], gold_cid)
                self.assertAlmostEqual(fused[0][1], (1.0 / 63.0) + (1.0 / 61.0), places=12)

            tied = benchmark_mod._fuse_rrf_rankings([(200, 0.9), (999, 0.1)], [(100, -5.0)], k_rrf=60, pool_k=2)
            self.assertEqual([cid for cid, _ in tied], [100, 200])
            self.assertAlmostEqual(tied[0][1], tied[1][1], places=12)

            sliced = benchmark_mod._fuse_rrf_rankings(
                [(1, 0.9), (2, 0.8), (3, 0.7)],
                [(3, -5.0), (4, -4.0), (5, -3.0)],
                k_rrf=60,
                pool_k=2,
            )
            self.assertEqual([cid for cid, _ in sliced], [1, 3])
            self.assertAlmostEqual(sliced[1][1], 1.0 / 61.0, places=12)

            legacy_records = [
                {
                    "recall": {f"@{k}": 1.0 for k in (1, 2, 5, 10, 20)},
                    "dpr_recall": {f"@{k}": 0.5 for k in (1, 2, 5, 10, 20)},
                }
            ]
            ret_l, dpr_l, rrf_l = benchmark_mod._collect_records_recall(legacy_records, True)
            legacy_metrics = benchmark_mod._assemble_benchmark_metrics(
                "musique", legacy_records, ret_l, dpr_l, None, has_gold_docs=True, active_queries=1, rrf_lists=rrf_l
            )
            self.assertEqual(legacy_metrics["hybrid_rrf"], {"retrieval": {}, "qa": None})
            self.assertEqual(legacy_metrics["delta_vs_rrf"], {})

    def test_prepare_pass_dpr_and_graph_validation_and_snapshot_tx(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_path = Path(tmp_str)
            corpus_dir = tmp_path / "corpus"
            corpus_dir.mkdir()
            (corpus_dir / "gold_cobalt.md").write_text(
                "# Cobalt Sterilization\n\nCobalt-60 gamma irradiation protocol.\n",
                encoding="utf-8",
            )
            (corpus_dir / "distractor.md").write_text(
                "# Aerogel Insulation\n\nSilica aerogel thermal insulation.\n",
                encoding="utf-8",
            )

            def det_embed(texts: list[str]) -> NDArray[np.float32]:
                out = []
                for t in texts:
                    low = t.lower()
                    v = np.array(
                        [1.0 if "aerogel" in low else 0.1, 1.0 if "cobalt" in low else 0.1, 0.2, 0.1],
                        dtype=np.float32,
                    )
                    v /= np.linalg.norm(v)
                    out.append(v)
                return np.vstack(out)

            cfg = YawConfig(workspace_root=tmp_path, corpus_root=corpus_dir, min_chunk_size=10)
            session = start_pipeline(cfg, embed_fn=det_embed, live=False)
            try:
                update_pipeline_once(session)
            finally:
                close_pipeline(session)

            assert cfg.db_path is not None
            with contextlib.closing(open_readonly_db(cfg.db_path)) as conn:
                idx = build_retrieval_index(
                    conn,
                    expected_embedding_model=cfg.embedding_model,
                    expected_task_mode=cfg.embedding_task_mode,
                )

            with self.assertRaises(ValueError):
                benchmark_mod._prepare_pass_dpr_and_graph(cfg.db_path, idx, corpus_dir, None, None, ["Cobalt-60?"])
            q_vecs = det_embed(["query: Cobalt-60?"])
            with self.assertRaises(ValueError):
                benchmark_mod._prepare_pass_dpr_and_graph(cfg.db_path, idx, corpus_dir, None, q_vecs, [])

            graph_empty, dpr_empty, rrf_empty = benchmark_mod._prepare_pass_dpr_and_graph(
                cfg.db_path, idx, corpus_dir, None, None, []
            )
            self.assertEqual(graph_empty["num_indexed_docs"], 2)
            self.assertEqual(dpr_empty, [])
            self.assertEqual(rrf_empty, [])

            graph_ok, dpr_ok, rrf_ok = benchmark_mod._prepare_pass_dpr_and_graph(
                cfg.db_path, idx, corpus_dir, None, q_vecs, ["Cobalt-60 protocol"]
            )
            self.assertEqual(graph_ok["num_indexed_docs"], 2)
            self.assertEqual(len(dpr_ok), 1)
            self.assertEqual(len(rrf_ok), 1)
            self.assertIn("Cobalt-60", rrf_ok[0][0])

            no_fts_db = tmp_path / "no_fts.db"
            with contextlib.closing(sqlite3.connect(no_fts_db)) as raw_conn:
                raw_conn.execute("CREATE TABLE chunks (chunk_id INTEGER PRIMARY KEY)")
                raw_conn.commit()
            with self.assertRaises(YawRuntimeError) as ctx:
                benchmark_mod._prepare_pass_dpr_and_graph(no_fts_db, idx, corpus_dir, None, None, [])
            self.assertEqual(ctx.exception.code, "CONSISTENCY_ERROR")

    def test_run_yaw_benchmark_records_hybrid_rrf_metrics_and_delta(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_path = Path(tmp_str)
            docs_rows = [
                {
                    "idx": "gold",
                    "title": "Cobalt Sterilizer",
                    "text": "Cobalt-60 gamma irradiation sterilizes medical instruments.",
                },
                {
                    "idx": "dist",
                    "title": "Aerogel Blanket",
                    "text": "Silica aerogel provides lightweight thermal insulation.",
                },
            ]
            cp = tmp_path / "corpus.json"
            qp = tmp_path / "qa.json"
            cp.write_text(json.dumps(docs_rows), encoding="utf-8")
            qp.write_text("[]", encoding="utf-8")
            bundle = prepare_dataset_bundle("musique", cp, qp, tmp_path / "outputs" / "datasets")

            def adversarial_dpr_embed(texts: list[str]) -> NDArray[np.float32]:
                out = []
                for t in texts:
                    low = t.lower()
                    if "query:" in low:
                        v = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
                    elif "aerogel" in low:
                        v = np.array([0.99, 0.14, 0.0, 0.0], dtype=np.float32)
                    else:
                        v = np.array([0.70, 0.71, 0.0, 0.0], dtype=np.float32)
                    v /= np.linalg.norm(v)
                    out.append(v)
                return np.vstack(out)

            cfg = YawConfig(workspace_root=tmp_path, min_chunk_size=10)
            report: dict[str, Any] = {}
            benchmark_mod.run_yaw_benchmark(
                dataset="musique",
                document_ids=["gold", "dist"],
                queries=["How does Cobalt-60 sterilize medical instruments?"],
                gold_docs=[["Cobalt Sterilizer\nCobalt-60 gamma irradiation sterilizes medical instruments."]],
                gold_answers=[["gamma irradiation"]],
                config=cfg,
                include_qa=False,
                index_dir=tmp_path / "index",
                report=report,
                embed_fn=adversarial_dpr_embed,
                bundle=bundle,
                enable_scout=False,
            )

            self.assertTrue(report["integrity"]["passed"], report["integrity"])
            metrics = report["evaluation_metrics"]
            self.assertEqual(metrics["standard_dpr"]["retrieval"]["Recall@1"], 0.0)
            self.assertEqual(metrics["standard_dpr"]["retrieval"]["Recall@2"], 1.0)
            self.assertEqual(metrics["hybrid_rrf"]["retrieval"]["Recall@1"], 1.0)
            self.assertIsNone(metrics["hybrid_rrf"]["qa"])
            self.assertEqual(
                metrics["delta_vs_rrf"],
                {
                    k: round(metrics["hipporag"]["retrieval"][k] - metrics["hybrid_rrf"]["retrieval"][k], 4)
                    for k in metrics["hipporag"]["retrieval"]
                },
            )
            rec = report["records"][0]
            self.assertEqual(rec["dpr_recall"]["@1"], 0.0)
            self.assertEqual(rec["rrf_recall"]["@1"], 1.0)

    def test_render_retrieval_benchmarks_svg_writes_valid_paired_svg(self) -> None:
        import xml.etree.ElementTree as ET

        import scripts.render_retrieval_benchmarks_svg as render_svg_mod

        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_path = Path(tmp_str)
            idx_dir = tmp_path / "idx_2wiki"
            idx_dir.mkdir()
            db_path = idx_dir / "yaw.db"
            with contextlib.closing(sqlite3.connect(db_path)) as conn:
                conn.execute("CREATE TABLE chunks (chunk_id INTEGER PRIMARY KEY)")
                conn.executemany("INSERT INTO chunks (chunk_id) VALUES (?)", [(1,), (2,), (3,), (4,)])
                conn.execute("CREATE TABLE embedding_meta (dim INTEGER, embedding_model TEXT)")
                conn.execute("INSERT INTO embedding_meta (dim, embedding_model) VALUES (768, 'test-embed-v1')")
                conn.commit()
            gen_id = "abc123"
            (idx_dir / "yaw.ivf.current").write_text(gen_id, encoding="utf-8")
            (idx_dir / f"yaw.ivf.{gen_id}.meta").write_bytes(b"M" * 40)
            (idx_dir / f"yaw.ivf.{gen_id}.rabitq").write_bytes(b"R" * 160)

            rep1 = {
                "dataset": "2wikimultihopqa",
                "embedding_model": "test-embed-v1",
                "index_dir": str(idx_dir),
                "graph": {"num_passage_nodes": 4},
                "evaluation_metrics": {"paper_baselines": {"hipporag2_llama3.3_70b_nvembed_v2": {"Recall@5": 0.8000}}},
                "records": [
                    {
                        "recall": {"@1": 0.5, "@2": 1.0, "@5": 1.0, "@10": 1.0, "@20": 1.0},
                        "rrf_recall": {"@1": 0.5, "@2": 0.5, "@5": 0.5, "@10": 1.0, "@20": 1.0},
                        "retrieved_chunk_ids": [1, 2, 3, 4],
                        "retrieval_seconds": 0.020,
                    },
                    {
                        "recall": {"@1": 0.0, "@2": 0.5, "@5": 1.0, "@10": 1.0, "@20": 1.0},
                        "rrf_recall": {"@1": 0.0, "@2": 0.5, "@5": 0.5, "@10": 0.5, "@20": 0.5},
                        "retrieved_chunk_ids": [1, 2, 3, 4],
                        "retrieval_seconds": 0.040,
                    },
                ],
            }
            rep2 = {
                "dataset": "nq",
                "embedding_model": "test-embed-v1",
                "embedding_dim": 768,
                "graph": {"num_passage_nodes": 6},
                "sqlite_bytes": 6000,
                "ivf_bytes": 600,
                "evaluation_metrics": {"paper_baselines": {"hipporag2_llama3.3_70b_nvembed_v2": {"Recall@5": 0.7000}}},
                "records": [
                    {
                        "recall": {"@1": 1.0, "@2": 1.0, "@5": 1.0, "@10": 1.0, "@20": 1.0},
                        "rrf_recall": {"@1": 0.0, "@2": 0.0, "@5": 1.0, "@10": 1.0, "@20": 1.0},
                        "retrieved_chunk_ids": [1, 2],
                        "retrieval_seconds": 0.030,
                    },
                    {
                        "recall": {"@1": 0.0, "@2": 0.0, "@5": 0.0, "@10": 1.0, "@20": 1.0},
                        "rrf_recall": {"@1": 0.0, "@2": 0.0, "@5": 0.0, "@10": 0.0, "@20": 0.0},
                        "retrieved_chunk_ids": [1, 2],
                        "retrieval_seconds": 0.050,
                    },
                ],
            }
            p1 = tmp_path / "r1.json"
            p2 = tmp_path / "r2.json"
            p1.write_text(json.dumps(rep1), encoding="utf-8")
            p2.write_text(json.dumps(rep2), encoding="utf-8")
            out_svg = tmp_path / "out" / "retrieval_benchmarks.svg"

            rc = render_svg_mod.main(["--reports", str(p1), str(p2), "--output", str(out_svg)])
            self.assertEqual(rc, 0)
            self.assertTrue(out_svg.is_file())

            tree = ET.parse(out_svg)
            root = tree.getroot()
            self.assertTrue(root.tag.endswith("svg"))
            svg_text = out_svg.read_text(encoding="utf-8")
            self.assertIn("4-Query Disjoint Held-Out Benchmark", svg_text)
            self.assertIn("test-embed-v1 768-dim", svg_text)
            self.assertIn("Paired DPR+BM25 RRF (k=60) vs. YAW Recall", svg_text)
            self.assertIn("Macro Recall vs DPR + BM25 RRF (k=60)", svg_text)
            self.assertIn(">2Wiki</text>", svg_text)
            self.assertIn(">NQ</text>", svg_text)
            self.assertIn(">Macro</text>", svg_text)
            self.assertIn("HippoRAG 2 (70B+NV-Embed) Macro R@5 = 0.7500", svg_text)
            self.assertIn("(+0.2500)", svg_text)
            self.assertIn("AllGold = 1.0000 | k_mean = 3.0", svg_text)
            self.assertIn("10 chunks:", svg_text)


if __name__ == "__main__":
    unittest.main()
