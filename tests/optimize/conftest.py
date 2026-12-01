"""Session-scoped dataset bundle fixtures for `tests/optimize/`."""

from __future__ import annotations

import pytest

from tests.optimize.optimize_helpers import make_sample_bundle
from yaw.datasets import DatasetBundle

_G3_CORPUS = [
    {
        "idx": "cb",
        "title": "Continuous Batching",
        "text": "Iteration-level scheduling packs incoming decoder workloads extra0 extra1.",
    },
    *[
        {"idx": f"pad_{i}", "title": f"Static Padding {i}", "text": f"Static buffer {tag} slot capacity {i}."}
        for i, tag in enumerate(("alpha", "beta", "gamma", "delta", "epsilon"))
    ],
    *[
        {"idx": f"arch_{i}", "title": f"Archive Log {i}", "text": f"Mineral survey archive record {tag} {i}."}
        for i, tag in enumerate(("zeta", "eta", "theta", "iota", "kappa", "lambda"))
    ],
    {
        "idx": "kv",
        "title": "Paged Attention",
        "text": "Paged attention virtual memory blocks eliminate KV cache fragmentation.",
    },
]

_G3_QUESTIONS = [
    {
        "question": "uneven prompt lengths q0 q1 q2",
        "answer": "Iteration-level scheduling",
        "gold_docs": [
            "Continuous Batching\nIteration-level scheduling packs incoming decoder workloads extra0 extra1."
        ],
    },
    {
        "question": "What eliminates KV cache fragmentation?",
        "answer": "Paged attention",
        "gold_docs": ["Paged Attention\nPaged attention virtual memory blocks eliminate KV cache fragmentation."],
    },
    {
        "question": "What is the undisclosed Mars launch frequency?",
        "answer": "Insufficient references in corpus",
        "expected_doc_ids": [],
    },
    {
        "question": "Which protocol reduces KV cache fragmentation?",
        "answer": "Paged attention",
        "gold_docs": ["Paged Attention\nPaged attention virtual memory blocks eliminate KV cache fragmentation."],
    },
]

_REFLECTION_CORPUS = [
    {
        "idx": "slot_engine",
        "title": "Slot Engine",
        "text": "Iteration-level scheduler zqzqslotengine packs variable sequences.",
    },
    *[
        {
            "idx": f"pad_{i}",
            "title": f"Static Padding {i}",
            "text": (
                f"Static buffer {tag} allocation; see zqzqslotengine notes."
                if i == 0
                else f"Static buffer {tag} fixed slot padding {i}."
            ),
        }
        for i, tag in enumerate(("alpha", "beta", "gamma", "delta", "epsilon", "zeta"))
    ],
]

_REFLECTION_QUESTIONS = [
    {
        "question": "uneven prompt lengths q0 q1 q2",
        "answer": "Iteration-level scheduler",
        "gold_docs": ["Slot Engine\nIteration-level scheduler zqzqslotengine packs variable sequences."],
    },
    {
        "question": "What is the secret Mars launch frequency?",
        "answer": "Insufficient references in corpus",
        "expected_doc_ids": [],
    },
]

_SPACE_CORPUS = [
    {"idx": "d1", "title": "Apollo 11", "text": "Neil Armstrong commanded Apollo 11 to the Moon."},
    {"idx": "d2", "title": "Voyager 1", "text": "Voyager 1 entered interstellar space in August 2012."},
    {"idx": "d3", "title": "Hubble", "text": "Hubble Space Telescope launched aboard Discovery in 1990."},
    {"idx": "d4", "title": "Cassini", "text": "Cassini orbited Saturn for thirteen years until 2017."},
]

_SPACE_QUESTIONS = [
    {
        "question": "Who commanded Apollo 11?",
        "answer": "Neil Armstrong",
        "gold_docs": ["Apollo 11\nNeil Armstrong commanded Apollo 11 to the Moon."],
    },
    {
        "question": "When did Voyager 1 enter interstellar space?",
        "answer": "August 2012",
        "gold_docs": ["Voyager 1\nVoyager 1 entered interstellar space in August 2012."],
    },
    {
        "question": "When did Hubble launch?",
        "answer": "1990",
        "gold_docs": ["Hubble\nHubble Space Telescope launched aboard Discovery in 1990."],
    },
    {
        "question": "Until what year did Cassini orbit Saturn?",
        "answer": "2017",
        "gold_docs": ["Cassini\nCassini orbited Saturn for thirteen years until 2017."],
    },
]


@pytest.fixture(scope="session")
def g3_bundle(tmp_path_factory: pytest.TempPathFactory) -> DatasetBundle:
    """Prepared dataset bundle shared across G3 end-to-end optimization tests."""
    return make_sample_bundle(tmp_path_factory.mktemp("g3_bundle"), "sample", _G3_CORPUS, _G3_QUESTIONS)


@pytest.fixture(scope="session")
def reflection_bundle(tmp_path_factory: pytest.TempPathFactory) -> DatasetBundle:
    """Prepared dataset bundle shared across decoupled reflection tests."""
    return make_sample_bundle(
        tmp_path_factory.mktemp("reflection_bundle"), "sample", _REFLECTION_CORPUS, _REFLECTION_QUESTIONS
    )


@pytest.fixture(scope="session")
def space_bundle(tmp_path_factory: pytest.TempPathFactory) -> DatasetBundle:
    """Prepared 4-doc space dataset bundle shared across runner tests."""
    return make_sample_bundle(tmp_path_factory.mktemp("space_bundle"), "sample", _SPACE_CORPUS, _SPACE_QUESTIONS)
