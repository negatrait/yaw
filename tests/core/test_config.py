"""Unit tests for slim YawConfig contract, active local defaults, yaw.toml bijection, and strict loading."""

from __future__ import annotations

import os
import re
import tomllib
from dataclasses import fields, replace
from pathlib import Path
from typing import Any, cast

import pytest

import yaw.core.config as config_mod
from yaw.core import (
    DEFAULT_EXCLUDED_PATTERNS,
    DEFAULT_INCLUDED_PATTERNS,
    YawConfig,
    YawRuntimeError,
    get_config_value,
    load_config,
    parse_dataset_list,
    resolve_coco_state_root,
    set_config_value,
    write_text_atomic,
    write_via_temp_atomic,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_OPTIONAL_COMMENT_KV_RE = re.compile(r"^#\s*([a-z][a-z0-9_]*)\s*=")
_SECTION_HEADER_RE = re.compile(r"^\[([a-z][a-z0-9_]*)\]\s*$")


def test_yaw_config_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "YAW_AUTH_TOKEN",
        "YAW_HTTP_HOST",
        "YAW_HTTP_PORT",
        "YAW_ALLOWED_HOSTS",
        "YAW_BASE_URL",
        "YAW_EMBEDDING_MODEL",
        "YAW_QA_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)
    cfg = YawConfig()
    assert len(fields(YawConfig)) == 39
    assert cfg.corpus_root is not None and cfg.corpus_root.name == "corpus"
    assert cfg.corpus_subpaths == ()
    assert cfg.wiki_root is None
    assert cfg.raw_root is None
    assert cfg.state_dir is not None and cfg.state_dir.name == "coco_lmdb"
    assert cfg.compiled_program_path is not None and cfg.compiled_program_path.name == "compiled_program.json"
    assert cfg.compiled_scout_path is not None and cfg.compiled_scout_path.name == "compiled_scout.json"
    assert cfg.included_patterns == DEFAULT_INCLUDED_PATTERNS
    assert cfg.excluded_patterns == DEFAULT_EXCLUDED_PATTERNS
    assert cfg.chunk_size == 1000
    assert cfg.chunk_overlap == 150
    assert cfg.min_chunk_size == 100
    assert cfg.embed_batch_size == 16
    assert cfg.base_url == "http://127.0.0.1:8888/v1"
    assert cfg.provider == "openai"
    assert cfg.embedding_model == "embeddinggemma-2"
    assert cfg.embedding_task_mode == "distinct-titled"
    assert cfg.embed_max_in_flight == 4
    assert cfg.qa_model == "gemma-4-e4b"
    assert cfg.max_output_tokens is None
    assert cfg.react_max_iters == 6
    assert cfg.queue_maxsize == 32
    assert cfg.http_host == "127.0.0.1"
    assert cfg.http_port == 13306
    assert cfg.http_path == "/mcp"
    assert cfg.auth_token == ""
    assert cfg.allowed_hosts == ()
    assert cfg.optimize_datasets == ("enterprise_rag_bench_dev",)
    assert cfg.optimize_max_queries == 162
    assert cfg.optimize_query_offset == 0
    assert cfg.optimize_auto == "light"
    assert cfg.reflection_model == ""
    assert cfg.reflection_base_url == ""

    for retired in (
        "poll_interval_seconds",
        "json_keys_whitelist",
        "json_keys_blacklist",
        "extraction_model",
        "context_window_tokens",
        "rlm_max_iters",
        "rlm_max_llm_calls",
        "rlm_max_output_chars",
        "reflection_input_chars",
        "enable_gbnf",
        "gbnf_max_entities",
        "gbnf_max_triples",
        "gbnf_max_facts",
        "gbnf_max_reasoning_chars",
        "linking_top_k",
        "retrieval_top_k",
        "damping",
        "retriever_mode",
        "candidate_dense_threshold",
        "candidate_lexical_threshold",
        "auto_merge_threshold",
        "candidate_volume_ratio",
        "semantic_adjudication_batch_size",
        "max_context_chars",
        "max_ast_expansion_hops",
        "ast_context_hops",
        "optimize_mode",
        "optimize_train_queries",
        "optimize_sleep_seconds",
        "optimize_max_bootstrapped_demos",
        "optimize_max_labeled_demos",
        "retrieval",
        "manifold_overrides",
    ):
        assert not hasattr(cfg, retired), f"Retired attribute {retired} still on YawConfig"

    for retired_sym in (
        "RetrievalParams",
        "write_manifold_section",
        "write_retrieval_section",
        "scale_context_budget",
        "context_char_limit",
        "DEFAULT_CONTEXT_WINDOW_TOKENS",
    ):
        assert not hasattr(config_mod, retired_sym), f"Retired symbol {retired_sym} still in yaw.core.config"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"optimize_auto": "invalid"},
        {"embedding_task_mode": "invalid"},
        {"chunk_size": 0},
        {"chunk_overlap": -1},
        {"chunk_size": 100, "chunk_overlap": 100},
        {"chunk_size": 100, "chunk_overlap": 150},
        {"min_chunk_size": 0},
        {"embed_batch_size": 0},
        {"embed_max_in_flight": 0},
        {"react_max_iters": 0},
        {"queue_maxsize": 0},
        {"max_output_tokens": 0},
        {"max_output_tokens": -5},
        {"max_output_tokens": True},
        {"max_output_tokens": 1.5},
        {"http_port": 0},
        {"http_port": 65536},
        {"http_path": "mcp"},
        {"http_path": ""},
        {"optimize_max_queries": 0},
        {"optimize_query_offset": -1},
        {"chunk_size": True},
        {"http_port": 80.5},
        {"react_max_iters": None},
    ],
)
def test_yaw_config_validation(kwargs: dict[str, Any]) -> None:
    with pytest.raises(YawRuntimeError) as exc_info:
        YawConfig(**kwargs)
    assert exc_info.value.code == "INVALID_INPUT"


def test_yaw_config_for_optimization(tmp_path: Path) -> None:
    cfg = YawConfig(workspace_root=tmp_path)
    opt = cfg.for_optimization()

    assert opt.corpus_root == cfg.workspace_root
    assert opt.db_path is not None and opt.db_path.name == "optimize_yaw.db"
    assert opt.lock_path is not None and opt.lock_path.name == "optimize_yaw.db.lock"
    assert opt.status_path is not None and opt.status_path.name == "dspy_status.json"
    assert cfg.state_dir is not None
    assert opt.state_dir is not None and opt.state_dir.name == "coco_lmdb"
    assert opt.state_dir == (tmp_path / ".yaw" / "optimize_coco" / "coco_lmdb").resolve()
    assert resolve_coco_state_root(opt.state_dir) != resolve_coco_state_root(cfg.state_dir)
    assert opt.compiled_program_path is not None and opt.compiled_program_path.name == "optimize_program.json"
    assert opt.compiled_scout_path is not None and opt.compiled_scout_path.name == "optimize_scout.json"
    assert opt.embedding_model == cfg.embedding_model
    assert opt.qa_model == cfg.qa_model
    assert opt.optimize_auto == cfg.optimize_auto
    assert opt.react_max_iters == cfg.react_max_iters

    unsuffixed = cfg.for_optimization(tmp_path / "custom" / "optimize_yaw.db")
    assert unsuffixed.status_path == (tmp_path / "custom" / "dspy_status.json").resolve()
    assert unsuffixed.state_dir == (tmp_path / "custom" / "optimize_coco" / "coco_lmdb").resolve()
    assert unsuffixed.compiled_program_path == (tmp_path / "custom" / "optimize_program.json").resolve()
    assert unsuffixed.compiled_scout_path == (tmp_path / "custom" / "optimize_scout.json").resolve()

    custom = cfg.for_optimization(tmp_path / "custom" / "optimize_yaw_custom.db")
    assert custom.db_path == (tmp_path / "custom" / "optimize_yaw_custom.db").resolve()
    assert custom.status_path == (tmp_path / "custom" / "optimize_status_custom.json").resolve()
    assert custom.state_dir == (tmp_path / "custom" / "optimize_coco_custom" / "coco_lmdb").resolve()
    assert custom.compiled_program_path == (tmp_path / "custom" / "optimize_program_custom.json").resolve()
    assert custom.compiled_scout_path == (tmp_path / "custom" / "optimize_scout_custom.json").resolve()
    assert resolve_coco_state_root(tmp_path / "coco_state") == (tmp_path / "coco_state" / "coco_lmdb").resolve()
    assert resolve_coco_state_root(tmp_path / "coco_lmdb") == (tmp_path / "coco_lmdb").resolve()
    assert resolve_coco_state_root(tmp_path / "yaw.db") == (tmp_path / "coco_lmdb").resolve()
    plain_state_file = tmp_path / "state_marker"
    plain_state_file.write_text("x", encoding="utf-8")
    assert resolve_coco_state_root(plain_state_file) == (tmp_path / "coco_lmdb").resolve()


def test_optimization_empty_db_override_raises(tmp_path: Path) -> None:
    cfg = YawConfig(workspace_root=tmp_path)
    with pytest.raises(YawRuntimeError, match="cannot be empty"):
        cfg.for_optimization(db_override="   ")
    assert not (tmp_path / ".yaw").exists()


def test_optimization_custom_database_has_stable_paths(tmp_path: Path) -> None:
    cfg = YawConfig(workspace_root=tmp_path)
    database = tmp_path / "custom" / "experiment.db"
    database.parent.mkdir()
    database.touch()
    first = cfg.for_optimization(db_override="custom/experiment.db")
    second = cfg.for_optimization(db_override=database)
    assert first == second
    assert first.lock_path == database.with_suffix(".db.lock")
    assert first.status_path == (database.parent / "optimize_status_experiment.json")
    assert cfg.state_dir is not None and first.state_dir is not None
    assert first.state_dir == (database.parent / "optimize_coco_experiment" / "coco_lmdb")
    assert resolve_coco_state_root(first.state_dir) != resolve_coco_state_root(cfg.state_dir)
    assert first.compiled_program_path == (database.parent / "optimize_program_experiment.json")
    assert first.compiled_scout_path == (database.parent / "optimize_scout_experiment.json")


def test_parse_dataset_list() -> None:
    assert parse_dataset_list(None) == []
    assert parse_dataset_list("") == []
    assert parse_dataset_list("popqa, 2wikimultihopqa , , hotpotqa") == [
        "popqa",
        "2wikimultihopqa",
        "hotpotqa",
    ]
    assert parse_dataset_list(["popqa,musique", " hotpotqa "]) == [
        "popqa",
        "musique",
        "hotpotqa",
    ]


def test_config_get_and_set_values(tmp_path: Path) -> None:
    toml_file = tmp_path / "yaw.toml"
    toml_file.write_text(
        """[optimization]
auto = "light"

[inference]
qa_model = "gemma-4-e4b"
""",
        encoding="utf-8",
    )

    assert get_config_value(path=toml_file, key="optimization.auto", workspace_override=tmp_path) == "light"
    assert get_config_value(path=toml_file, key="auto", workspace_override=tmp_path) == "light"

    key, val = set_config_value(
        key="optimization.auto",
        raw_value="heavy",
        path=toml_file,
        workspace_override=tmp_path,
    )
    assert key == "optimization.auto"
    assert val == "heavy"
    assert get_config_value(path=toml_file, key="optimization.auto", workspace_override=tmp_path) == "heavy"

    all_cfg = get_config_value(path=toml_file, workspace_override=tmp_path)
    assert isinstance(all_cfg, dict)
    assert all_cfg["optimize_auto"] == "heavy"


def test_yaw_config_patterns(tmp_path: Path) -> None:
    cfg = YawConfig(workspace_root=tmp_path)
    for ext in ("*.md", "*.txt", "*.json", "*.jsonl", "*.py", "*.rs", "*.ts", "*.html", "*.toml", "*.yaml"):
        assert ext in cfg.included_patterns
    assert not hasattr(cfg, "for_benchmark")
    assert not hasattr(cfg, "config_fingerprint")


def test_default_patterns_and_write_text_atomic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = YawConfig(workspace_root=tmp_path)
    assert cfg.included_patterns == DEFAULT_INCLUDED_PATTERNS
    assert cfg.excluded_patterns == DEFAULT_EXCLUDED_PATTERNS
    assert "*.md" in DEFAULT_INCLUDED_PATTERNS
    assert "**/__pycache__/**" in DEFAULT_EXCLUDED_PATTERNS
    assert "**/node_modules/**" in DEFAULT_EXCLUDED_PATTERNS

    target = tmp_path / "nested" / "atomic.json"
    write_text_atomic(target, '{"status": "ok"}\n')
    assert target.read_text(encoding="utf-8") == '{"status": "ok"}\n'
    write_text_atomic(str(target), '{"status": "updated"}\n', retries=2)
    assert target.read_text(encoding="utf-8") == '{"status": "updated"}\n'
    write_via_temp_atomic(target, lambda tmp: tmp.write_bytes(b'{"status": "via_fn"}\n'))
    assert target.read_text(encoding="utf-8") == '{"status": "via_fn"}\n'
    assert not list(target.parent.glob(".*tmp*"))

    real_replace = os.replace
    attempts = 0

    def flaky_replace(src: Any, dst: Any) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise PermissionError("Simulated transient Windows file lock")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", flaky_replace)
    write_text_atomic(target, '{"status": "recovered"}\n', retries=2)
    assert attempts == 2
    assert target.read_text(encoding="utf-8") == '{"status": "recovered"}\n'

    def always_locked_replace(_src: Any, _dst: Any) -> None:
        raise PermissionError("Simulated persistent Windows file lock")

    monkeypatch.setattr(os, "replace", always_locked_replace)
    with pytest.raises(PermissionError, match="Simulated persistent Windows file lock"):
        write_text_atomic(target, '{"status": "fallback"}\n', retries=2)
    assert target.read_text(encoding="utf-8") == '{"status": "recovered"}\n'
    assert not list(target.parent.glob(".*tmp*"))


def test_project_yaw_toml_bijection_with_yaw_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """Checked-in yaw.toml loads equal to YawConfig defaults and matches _FIELD_TO_SECTION 1-to-1."""
    for var in (
        "YAW_API_KEY",
        "OPENAI_API_KEY",
        "YAW_AUTH_TOKEN",
        "YAW_HTTP_HOST",
        "YAW_HTTP_PORT",
        "YAW_ALLOWED_HOSTS",
        "YAW_BASE_URL",
        "YAW_EMBEDDING_MODEL",
        "YAW_QA_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)

    toml_path = PROJECT_ROOT / "yaw.toml"
    loaded = load_config(toml_path)
    expected = YawConfig(workspace_root=PROJECT_ROOT, wiki_root=Path(".yaw/wiki"), raw_root=Path(".yaw/raw"))
    assert loaded.corpus_root == PROJECT_ROOT
    assert loaded.corpus_subpaths == (
        "yaw",
        "docs",
        ".agents",
        "scripts",
        "README.md",
        "FOUNDATIONAL.md",
        "AGENTS.md",
        "CHANGELOG.md",
        "SECURITY.md",
        "pyproject.toml",
    )
    assert "**/compiled_scout.json" in loaded.excluded_patterns
    assert replace(
        loaded,
        api_key="",
        corpus_root=expected.corpus_root,
        corpus_subpaths=(),
        excluded_patterns=expected.excluded_patterns,
    ) == replace(expected, api_key="")

    raw_text = toml_path.read_text(encoding="utf-8")
    parsed = tomllib.loads(raw_text)
    assert set(parsed.keys()) == {"paths", "ingestion", "inference", "runtime", "optimization"}

    toml_pairs: set[tuple[str, str]] = set()
    for sec_name, table in parsed.items():
        assert isinstance(table, dict)
        for key in table:
            field_name = config_mod.OPTIMIZATION_KEY_ALIASES.get(key, key) if sec_name == "optimization" else key
            toml_pairs.add((sec_name, field_name))

    commented_optional: set[tuple[str, str]] = set()
    cur_section: str | None = None
    for line in raw_text.splitlines():
        stripped = line.strip()
        if sec_match := _SECTION_HEADER_RE.match(stripped):
            sec_name_match = sec_match.group(1)
            assert isinstance(sec_name_match, str)
            cur_section = sec_name_match
            continue
        if cur_section is not None and (opt_match := _OPTIONAL_COMMENT_KV_RE.match(stripped)):
            commented_optional.add((cur_section, opt_match.group(1)))

    optional_1_0 = {
        ("optimization", "reflection_model"),
        ("optimization", "reflection_base_url"),
        ("runtime", "auth_token"),
        ("runtime", "allowed_hosts"),
    }
    assert {("inference", "api_key"), ("inference", "max_output_tokens")} <= commented_optional
    assert commented_optional <= {("inference", "api_key"), ("inference", "max_output_tokens"), *optional_1_0}
    assert toml_pairs.isdisjoint(commented_optional)

    expected_pairs = {(sec, field_name) for field_name, sec in config_mod.FIELD_TO_SECTION.items()}
    assert len(config_mod.FIELD_TO_SECTION) == 37
    present_pairs = toml_pairs | commented_optional
    assert present_pairs <= expected_pairs
    assert (expected_pairs - present_pairs) <= optional_1_0


@pytest.mark.parametrize(
    "bad_toml",
    [
        "[graph]\n",
        "[graph]\nlinking_top_k = 8\n",
        "[retrieval]\n",
        "[retrieval]\npeclet = 0.338\n",
        "[manifold]\npeclet = 0.55\n",
        "[unknown]\nfoo = 1\n",
        "[unknown]\nchunk_size = 500\n",
        'manifold = "not_a_table"\n',
        "manifold = [1, 2, 3]\n",
        'inference = "not_a_table"\n',
        "[ingestion]\npoll_interval_seconds = 0.2\n",
        "[ingestion]\nembed_batch_chars = 2048\n",
        "[inference]\nrlm_max_iters = 20\n",
        "[inference]\nextraction_model = 'gemma-4-e4b'\n",
        "[optimization]\nmode = 'gepa'\n",
        "[optimization]\ntrain_queries = 10\n",
        "[paths]\ncorpus_dir = 'corpus'\n",
        "[runtime]\nchunk_size = 500\n",
        "[ingestion]\nhttp_port = 13306\n",
        "[paths]\nqa_model = 'gemma-4-e4b'\n",
        "[inference]\nworkspace_root = '.'\n",
        "[inference]\nauto = 'light'\n",
        "[inference]\noptimize_auto = 'light'\n",
    ],
)
def test_load_config_rejects_retired_sections_keys_and_wrong_sections(tmp_path: Path, bad_toml: str) -> None:
    toml_path = tmp_path / "yaw.toml"
    toml_path.write_text(bad_toml, encoding="utf-8")
    with pytest.raises(YawRuntimeError) as exc_info:
        load_config(toml_path)
    assert exc_info.value.code == "INVALID_INPUT"


def test_get_and_set_reject_retired_and_wrong_section_keys(tmp_path: Path) -> None:
    toml_path = tmp_path / "yaw.toml"
    original = "[runtime]\nhttp_port = 13306\n\n[ingestion]\nchunk_size = 1000\n"
    toml_path.write_text(original, encoding="utf-8")

    for bad_key in (
        "manifold",
        "manifold.peclet",
        "retrieval",
        "retrieval.peclet",
        "poll_interval_seconds",
        "mode",
        "runtime.chunk_size",
        "ingestion.http_port",
        "paths.qa_model",
    ):
        with pytest.raises(YawRuntimeError) as exc_get:
            get_config_value(toml_path, bad_key)
        assert exc_get.value.code == "INVALID_INPUT"

        with pytest.raises(YawRuntimeError) as exc_set:
            set_config_value(bad_key, "1", toml_path)
        assert exc_set.value.code == "INVALID_INPUT"

    assert toml_path.read_text(encoding="utf-8") == original


def test_wiki_root_validation_disjointness_toml_and_optimization_isolation(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = YawConfig(workspace_root=ws, wiki_root=Path("wiki"))
    assert cfg.wiki_root == (ws / "wiki").resolve()
    assert YawConfig(workspace_root=ws, wiki_root=cast(Any, "wiki")).wiki_root == (ws / "wiki").resolve()

    opt = cfg.for_optimization()
    assert opt.wiki_root is None

    ext_wiki = (tmp_path / "ext_wiki").resolve()
    opt_with_wiki = cfg.for_optimization(db_override=ws / "opt" / "yaw.db", wiki_root=ext_wiki)
    assert opt_with_wiki.wiki_root == ext_wiki

    with pytest.raises(YawRuntimeError) as exc_opt_overlap:
        cfg.for_optimization(wiki_root=ws / "wiki")
    assert exc_opt_overlap.value.code == "INVALID_INPUT"

    for bad_wiki in ("", "   ", True, 123):
        with pytest.raises(YawRuntimeError) as exc_bad:
            YawConfig(workspace_root=ws, wiki_root=cast(Any, bad_wiki))
        assert exc_bad.value.code == "INVALID_INPUT"

    for overlap_kwargs in (
        {"corpus_root": "corpus", "wiki_root": "corpus"},
        {"corpus_root": "corpus", "wiki_root": "corpus/cards"},
        {"corpus_root": "corpus/sub", "wiki_root": "corpus"},
        {"corpus_root": "corpus", "wiki_root": "."},
    ):
        with pytest.raises(YawRuntimeError) as exc_overlap:
            YawConfig(workspace_root=ws, **cast(dict[str, Any], overlap_kwargs))
        assert exc_overlap.value.code == "INVALID_INPUT"

    toml_path = ws / "yaw.toml"
    toml_path.write_text('[paths]\ncorpus_root = "corpus"\n', encoding="utf-8")
    assert get_config_value(toml_path, "paths.wiki_root") is None

    assert set_config_value("paths.wiki_root", "wiki", toml_path) == ("paths.wiki_root", "wiki")
    assert load_config(toml_path).wiki_root == (ws / "wiki").resolve()
    assert get_config_value(toml_path, "paths.wiki_root") == str((ws / "wiki").resolve())

    assert set_config_value("paths.wiki_root", "null", toml_path) == ("paths.wiki_root", None)
    assert load_config(toml_path).wiki_root is None

    with pytest.raises(YawRuntimeError) as exc_empty:
        set_config_value("paths.wiki_root", '""', toml_path)
    assert exc_empty.value.code == "INVALID_INPUT"
    assert load_config(toml_path).wiki_root is None

    # Mirror checks for raw_root: resolution, optimization isolation, disjointness from corpus_root & wiki_root
    cfg_raw = YawConfig(workspace_root=ws, wiki_root=Path(".yaw/wiki"), raw_root=Path(".yaw/raw"))
    assert cfg_raw.raw_root == (ws / ".yaw/raw").resolve()
    assert YawConfig(workspace_root=ws, raw_root=cast(Any, ".yaw/raw")).raw_root == (ws / ".yaw/raw").resolve()
    assert cfg_raw.for_optimization().raw_root is None
    ext_raw = (tmp_path / "ext_raw").resolve()
    assert cfg_raw.for_optimization(db_override=ws / "opt" / "yaw.db", raw_root=ext_raw).raw_root == ext_raw
    with pytest.raises(YawRuntimeError) as exc_opt_raw:
        cfg_raw.for_optimization(raw_root=ws / "raw")
    assert exc_opt_raw.value.code == "INVALID_INPUT"

    cfg_dot_corpus = YawConfig(
        workspace_root=ws, corpus_root=Path(), wiki_root=Path(".yaw/wiki"), raw_root=Path(".yaw/raw")
    )
    assert cfg_dot_corpus.corpus_root == ws.resolve()
    assert cfg_dot_corpus.wiki_root == (ws / ".yaw/wiki").resolve()
    assert cfg_dot_corpus.raw_root == (ws / ".yaw/raw").resolve()

    for bad_dot_kwargs in (
        {"corpus_root": ".", "wiki_root": ".yaw/wiki", "excluded_patterns": ()},
        {"corpus_root": ".yaw", "wiki_root": ".yaw/wiki"},
    ):
        with pytest.raises(YawRuntimeError) as exc_dot_bad:
            YawConfig(workspace_root=ws, **cast(dict[str, Any], bad_dot_kwargs))
        assert exc_dot_bad.value.code == "INVALID_INPUT"

    for bad_raw in ("", "   ", True, 123):
        with pytest.raises(YawRuntimeError) as exc_bad_raw:
            YawConfig(workspace_root=ws, raw_root=cast(Any, bad_raw))
        assert exc_bad_raw.value.code == "INVALID_INPUT"

    for overlap_raw in (
        {"corpus_root": "corpus", "raw_root": "corpus"},
        {"corpus_root": "corpus", "raw_root": "corpus/raw"},
        {"corpus_root": "corpus/sub", "raw_root": "corpus"},
        {"corpus_root": "corpus", "raw_root": "."},
        {"wiki_root": ".yaw/wiki", "raw_root": ".yaw/wiki"},
        {"wiki_root": ".yaw/wiki", "raw_root": ".yaw/wiki/sub"},
        {"wiki_root": ".yaw/wiki/sub", "raw_root": ".yaw/wiki"},
    ):
        with pytest.raises(YawRuntimeError) as exc_overlap_raw:
            YawConfig(workspace_root=ws, **cast(dict[str, Any], overlap_raw))
        assert exc_overlap_raw.value.code == "INVALID_INPUT"

    assert set_config_value("paths.raw_root", ".yaw/raw", toml_path) == ("paths.raw_root", ".yaw/raw")
    assert load_config(toml_path).raw_root == (ws / ".yaw/raw").resolve()
    assert get_config_value(toml_path, "paths.raw_root") == str((ws / ".yaw/raw").resolve())
    assert set_config_value("paths.raw_root", "null", toml_path) == ("paths.raw_root", None)
    assert load_config(toml_path).raw_root is None


def test_runtime_http_env_overrides_and_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    toml_path = tmp_path / "yaw.toml"
    toml_path.write_text(
        '[runtime]\nhttp_host = "127.0.0.1"\nhttp_port = 13306\nallowed_hosts = ["local:13306"]\n',
        encoding="utf-8",
    )
    # Empty/whitespace env overrides leave TOML and defaults intact
    monkeypatch.setenv("YAW_HTTP_HOST", "   ")
    monkeypatch.setenv("YAW_HTTP_PORT", "")
    monkeypatch.setenv("YAW_ALLOWED_HOSTS", " , ")
    baseline = load_config(toml_path)
    assert baseline.http_host == "127.0.0.1"
    assert baseline.http_port == 13306
    assert baseline.allowed_hosts == ("local:13306",)

    # Non-empty env overrides win over yaw.toml (Docker Compose pattern) and YawConfig defaults
    monkeypatch.setenv("YAW_HTTP_HOST", " 0.0.0.0 ")
    monkeypatch.setenv("YAW_HTTP_PORT", " 14444 ")
    monkeypatch.setenv("YAW_ALLOWED_HOSTS", " yaw:13306 , localhost:13306 , ")
    overridden = load_config(toml_path)
    assert overridden.http_host == "0.0.0.0"
    assert overridden.http_port == 14444
    assert overridden.allowed_hosts == ("yaw:13306", "localhost:13306")

    no_toml_dir = tmp_path / "no_toml"
    no_toml_dir.mkdir()
    no_toml_cfg = load_config(workspace_override=no_toml_dir)
    assert no_toml_cfg.http_host == "0.0.0.0"
    assert no_toml_cfg.http_port == 14444
    assert no_toml_cfg.allowed_hosts == ("yaw:13306", "localhost:13306")

    direct_cfg = YawConfig(workspace_root=tmp_path)
    assert direct_cfg.http_host == "0.0.0.0"
    assert direct_cfg.http_port == 14444
    assert direct_cfg.allowed_hosts == ("yaw:13306", "localhost:13306")

    explicit_cfg = YawConfig(workspace_root=tmp_path, http_host="127.0.0.1", http_port=15555, allowed_hosts=())
    assert explicit_cfg.http_host == "127.0.0.1"
    assert explicit_cfg.http_port == 15555
    assert explicit_cfg.allowed_hosts == ()

    for bad_port in ("0", "-1", "65536", "abc", "80.5", "true", "1_000"):
        monkeypatch.setenv("YAW_HTTP_PORT", bad_port)
        with pytest.raises(YawRuntimeError) as exc_toml:
            load_config(toml_path)
        assert exc_toml.value.code == "INVALID_INPUT"
        with pytest.raises(YawRuntimeError) as exc_direct:
            YawConfig(workspace_root=tmp_path)
        assert exc_direct.value.code == "INVALID_INPUT"


def test_runtime_and_inference_env_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    toml_path = tmp_path / "yaw.toml"
    toml_path.write_text(
        "[inference]\n"
        'base_url = "http://127.0.0.1:8888/v1"\n'
        'embedding_model = "toml-embed"\n'
        'qa_model = "toml-qa"\n'
        "[runtime]\n"
        'auth_token = "toml-auth-token"\n',
        encoding="utf-8",
    )

    # Whitespace-only values do not override TOML/defaults for non-empty env vars
    monkeypatch.setenv("YAW_AUTH_TOKEN", "  ")
    monkeypatch.setenv("YAW_BASE_URL", " ")
    monkeypatch.setenv("YAW_EMBEDDING_MODEL", "\t")
    monkeypatch.delenv("YAW_QA_MODEL", raising=False)
    base_cfg = load_config(toml_path)
    assert base_cfg.auth_token == "toml-auth-token"
    assert base_cfg.base_url == "http://127.0.0.1:8888/v1"
    assert base_cfg.embedding_model == "toml-embed"
    assert base_cfg.qa_model == "toml-qa"

    # Non-empty values override both load_config(toml_path) and YawConfig defaults
    monkeypatch.setenv("YAW_AUTH_TOKEN", " env-secret-token ")
    monkeypatch.setenv("YAW_BASE_URL", " http://inference:11434/v1 ")
    monkeypatch.setenv("YAW_EMBEDDING_MODEL", " nomic-embed-text ")
    monkeypatch.setenv("YAW_QA_MODEL", " qwen3:4b ")
    overridden = load_config(toml_path)
    assert overridden.auth_token == "env-secret-token"
    assert overridden.base_url == "http://inference:11434/v1"
    assert overridden.embedding_model == "nomic-embed-text"
    assert overridden.qa_model == "qwen3:4b"

    no_toml_dir = tmp_path / "no_toml_inf"
    no_toml_dir.mkdir()
    no_toml_cfg = load_config(workspace_override=no_toml_dir)
    assert no_toml_cfg.auth_token == "env-secret-token"
    assert no_toml_cfg.base_url == "http://inference:11434/v1"
    assert no_toml_cfg.embedding_model == "nomic-embed-text"
    assert no_toml_cfg.qa_model == "qwen3:4b"

    # Explicit empty YAW_QA_MODEL enables Tier-0 container mode across TOML and default YawConfig
    monkeypatch.setenv("YAW_QA_MODEL", "")
    assert load_config(toml_path).qa_model == ""
    assert YawConfig(workspace_root=tmp_path).qa_model == ""


def test_optimization_status_path_api_key_strip_and_custom_excluded_patterns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("YAW_API_KEY", "  \t ")
    monkeypatch.setenv("OPENAI_API_KEY", " sk-openai-42 \n")
    cfg_openai = YawConfig(workspace_root=tmp_path)
    assert cfg_openai.api_key == "sk-openai-42"

    monkeypatch.setenv("YAW_API_KEY", " sk-yaw-99 ")
    cfg_yaw = YawConfig(workspace_root=tmp_path)
    assert cfg_yaw.api_key == "sk-yaw-99"
    assert cfg_yaw.optimization_status_path == (tmp_path / ".yaw" / "dspy_status.json").resolve()
    assert not (tmp_path / ".yaw").exists()

    custom_cfg = YawConfig(workspace_root=tmp_path, excluded_patterns=("*.pyc",))
    opt_cfg = custom_cfg.for_optimization(wiki_root=".yaw/opt_wiki", raw_root=".yaw/opt_raw")
    assert "*.pyc" in opt_cfg.excluded_patterns
    assert "**/.*" in opt_cfg.excluded_patterns
    assert "**/.*/**" in opt_cfg.excluded_patterns
    assert opt_cfg.wiki_root == (tmp_path / ".yaw" / "opt_wiki").resolve()
    assert opt_cfg.raw_root == (tmp_path / ".yaw" / "opt_raw").resolve()


def test_array_corpus_root_validation_serialization_and_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "repo"
    (ws / "src").mkdir(parents=True)
    (ws / ".agents").mkdir()
    (ws / "README.md").write_text("# Readme\n", encoding="utf-8")
    toml_path = ws / "yaw.toml"
    toml_path.write_text(
        '[paths]\ncorpus_root = ["src", ".agents", "README.md"]\nwiki_root = ".yaw/wiki"\nraw_root = ".yaw/raw"\n',
        encoding="utf-8",
    )

    monkeypatch.setenv("YAW_QA_MODEL", "custom-qa")
    cfg = load_config(toml_path)
    assert cfg.corpus_root == ws.resolve()
    assert cfg.corpus_subpaths == ("src", ".agents", "README.md")
    expected_list = [str((ws / p).resolve()) for p in ("src", ".agents", "README.md")]
    assert get_config_value(toml_path, "corpus_root") == expected_list
    all_vals = get_config_value(toml_path)
    assert all_vals["corpus_root"] == expected_list
    assert "corpus_subpaths" not in all_vals

    opt_cfg = cfg.for_optimization(wiki_root=".yaw/opt_wiki", raw_root=".yaw/opt_raw")
    assert opt_cfg.corpus_root == ws.resolve()
    assert opt_cfg.corpus_subpaths == ()

    key, val = set_config_value("paths.corpus_root", '["."]', toml_path)
    assert key == "paths.corpus_root" and val == ["."]
    dot_cfg = load_config(toml_path)
    assert dot_cfg.corpus_root == ws.resolve()
    assert dot_cfg.corpus_subpaths == ()

    set_config_value("paths.corpus_root", '["src", "README.md"]', toml_path)
    assert load_config(toml_path).corpus_subpaths == ("src", "README.md")

    for bad_toml in (
        "[paths]\ncorpus_root = []\n",
        '[paths]\ncorpus_root = ["../outside"]\n',
        '[paths]\ncorpus_root = ["src", "src"]\n',
        '[paths]\ncorpus_root = ["src", "src/nested"]\n',
        '[paths]\ncorpus_root = [".", "src"]\n',
        '[paths]\ncorpus_root = [".yaw"]\nwiki_root = ".yaw/wiki"\n',
    ):
        bad_path = ws / "bad.toml"
        bad_path.write_text(bad_toml, encoding="utf-8")
        with pytest.raises(YawRuntimeError) as exc_info:
            load_config(bad_path)
        assert exc_info.value.code == "INVALID_INPUT"
