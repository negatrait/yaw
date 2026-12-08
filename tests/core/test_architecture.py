"""AST-enforced architecture containment and zero-cross-domain import boundary tests."""

import ast
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import pytest

from tests.core.arch_checks import (
    _ALLOWED_DOMAIN_IMPORTS,
    AGENTS_DIR,
    DOCS_DIR,
    PROJECT_ROOT,
    RULES_DIR,
    SKILLS_DIR,
    YAW_DIR,
    _build_rule12_specs,
    _extract_public_api_dict,
    _find_private_attr_violations,
    _validate_cli_lazy_imports,
    _validate_import_boundary,
    _validate_yaw_vocabulary_and_bases,
    _yaw_domain,
    build_internal_import_graph,
    find_import_cycles,
    find_suppression_comments,
    find_unresolvable_dynamic_imports,
    get_canonical_package,
    is_allowed_internal_import,
    is_leaf_package,
    parse_module_imports,
)


class ArchitectureTests(unittest.TestCase):
    def test_all_init_files_are_strictly_empty(self):
        """Rule 1: Intermediate package __init__.py files in yaw/ are strictly empty (0 bytes or comments only).

        Leaf packages (e.g. yaw/core, yaw/pipeline, yaw/retrieval, yaw/wiki) may define public
        API facades and re-exports, while intermediate parent packages (yaw/) must remain strictly
        empty to prevent parent-level side-effects or horizontal coupling.
        """
        init_files = list(YAW_DIR.rglob("__init__.py"))
        self.assertGreater(len(init_files), 0, "No __init__.py files found in yaw/")

        intermediate_inits = [f for f in init_files if not is_leaf_package(f.parent)]
        self.assertGreater(len(intermediate_inits), 0, "No intermediate packages found in yaw/")

        for init_file in intermediate_inits:
            content = init_file.read_text(encoding="utf-8").strip()
            # Must not contain any non-comment executable code
            lines = [line.strip() for line in content.splitlines() if line.strip() and not line.strip().startswith("#")]
            self.assertEqual(
                lines,
                [],
                f"Non-empty intermediate __init__.py with executable statements "
                f"found at: {init_file.relative_to(PROJECT_ROOT)}",
            )

    def test_leaf_package_facades_allow_contract_import_without_knowing_file(self):
        """Rule 1b: yaw.core and yaw.wiki export slim public contracts and retired legacy files stay absent."""
        import yaw.core as core
        import yaw.pipeline as pipeline
        import yaw.retrieval as retrieval
        import yaw.runtime as runtime
        import yaw.wiki as wiki
        from yaw.core import (
            EMBEDDING_TASK_MODES,
            RAW_REL_PREFIX,
            WIKI_REL_PREFIX,
            ChunkPointer,
            DaemonStatus,
            HydratedPassage,
            QAResult,
            YawConfig,
            YawRuntimeError,
            advance_markdown_fence,
            compute_chunk_int_id,
            configure_logging,
            extract_inline_chunk_ids,
            format_doc_for_embedding,
            format_query_for_embedding,
            get_config_value,
            get_logger,
            inclusive_end_line,
            is_raw_rel_path,
            is_strict_int,
            is_wiki_rel_path,
            leading_frontmatter_end,
            load_config,
            make_raw_rel_path,
            make_wiki_rel_path,
            normalize_lf,
            parse_dataset_list,
            read_utf8_lf,
            redact_secrets,
            render_document_text,
            require_path,
            require_strict_int,
            resolve_coco_state_root,
            resolve_corpus_path,
            resolve_h1_at,
            resolve_source_path,
            set_config_value,
            strip_host_brackets,
            strip_inline_citations,
            strip_raw_rel_path,
            strip_wiki_rel_path,
            write_text_atomic,
            write_via_temp_atomic,
        )
        from yaw.pipeline import PipelineEmbedder
        from yaw.retrieval import hydrate_chunk_ids, normalize_embedding_batch, recall_pool_k
        from yaw.wiki import (
            LintIssue,
            LintReport,
            ScoutCardSignature,
            WikiCard,
            WikiCardSource,
            build_scout_predictor,
            create_lm,
            evaluate_scout_prediction,
            find_stale_card_sources,
            is_fresh_passage,
            is_ignored_wiki_rel,
            is_wiki_card_stale_on_disk,
            iter_wiki_card_paths,
            lint_wiki,
            list_wiki_cards,
            parse_csv_items,
            parse_wiki_card,
            read_wiki_card,
            render_wiki_card,
            should_queue_scout,
            synthesize_scout_card,
            validate_wiki_slug,
            verify_wiki_passages_freshness,
            write_raw_note,
            write_wiki_card,
        )

        self.assertEqual(WIKI_REL_PREFIX, "wiki:")
        self.assertEqual(RAW_REL_PREFIX, "raw:")
        self.assertIsInstance(EMBEDDING_TASK_MODES, frozenset)
        for cls in (
            ChunkPointer,
            DaemonStatus,
            HydratedPassage,
            PipelineEmbedder,
            QAResult,
            YawConfig,
            WikiCard,
            WikiCardSource,
            LintIssue,
            LintReport,
            ScoutCardSignature,
        ):
            self.assertTrue(isinstance(cls, type))
        self.assertTrue(issubclass(YawRuntimeError, RuntimeError))
        for fn in (
            advance_markdown_fence,
            compute_chunk_int_id,
            configure_logging,
            extract_inline_chunk_ids,
            format_doc_for_embedding,
            format_query_for_embedding,
            get_config_value,
            get_logger,
            inclusive_end_line,
            is_raw_rel_path,
            is_strict_int,
            is_wiki_rel_path,
            leading_frontmatter_end,
            load_config,
            make_raw_rel_path,
            make_wiki_rel_path,
            normalize_lf,
            parse_dataset_list,
            read_utf8_lf,
            redact_secrets,
            render_document_text,
            require_path,
            require_strict_int,
            resolve_coco_state_root,
            resolve_corpus_path,
            resolve_h1_at,
            resolve_source_path,
            set_config_value,
            strip_host_brackets,
            strip_inline_citations,
            strip_raw_rel_path,
            strip_wiki_rel_path,
            write_text_atomic,
            write_via_temp_atomic,
            find_stale_card_sources,
            build_scout_predictor,
            create_lm,
            evaluate_scout_prediction,
            is_fresh_passage,
            is_ignored_wiki_rel,
            is_wiki_card_stale_on_disk,
            iter_wiki_card_paths,
            lint_wiki,
            list_wiki_cards,
            parse_csv_items,
            parse_wiki_card,
            read_wiki_card,
            render_wiki_card,
            should_queue_scout,
            synthesize_scout_card,
            validate_wiki_slug,
            verify_wiki_passages_freshness,
            write_raw_note,
            write_wiki_card,
            hydrate_chunk_ids,
            normalize_embedding_batch,
            recall_pool_k,
        ):
            self.assertTrue(callable(fn))

        for retired in (
            "json_document_fields",
            "IndexStats",
            "FatalGraphPublicationError",
            "RetrievalParams",
            "write_manifold_section",
            "write_retrieval_section",
            "compute_chunk_id",
        ):
            self.assertFalse(hasattr(core, retired), f"Retired symbol {retired} leaked through yaw.core")

        for mod, retired_syms in (
            (
                retrieval,
                (
                    "format_evidence_route",
                    "compute_db_fingerprints",
                    "SentenceRescorePlan",
                    "prepare_search_rescore",
                    "finalize_search_rescore",
                    "compute_rabitq_streaming",
                    "rabitq_dot_lut",
                    "rabitq_cosine_lut_positions",
                    "eval_pos_beta_nats_lut",
                    "split_chunk_sentences",
                    "apply_tangent_steer_ops",
                    "diffuse_citation",
                    "sigmoid",
                    "compute_all_query_cosines",
                    "compute_query_cosines_with_probed",
                    "backfill_probed_cosines",
                    "build_rotator",
                    "pack_rabitq_soa",
                    "rotate_vectors",
                    "pack_sign_codes",
                    "eval_pos_beta_nats",
                    "pack_beta_lut",
                    "resolve_roots",
                    "prepare_keff_plan",
                    "apply_keff_rescore_mass",
                    "shannon_keff",
                    "build_rabitq_lut",
                    "pack_doc_1bit_codes",
                    "compute_edge_ham_cos",
                    "grouped_softmax",
                    "parametric_null_nats_vec",
                    "build_beta_nats_lut",
                    "eval_signed_beta_nats_lut",
                    "unpack_1bit_bool",
                    "hydrate_keff_sentences",
                    "prune_inert_keff_candidates",
                    "ExplanatoryForest",
                    "fit_explanatory_forest",
                    "apply_hilbert_steer_ops",
                    "transport_superspace_matrix",
                    "grouped_l1_normalize",
                    "HyperEdge",
                    "sorted_pos_intersection",
                    "INV_E",
                ),
            ),
            (pipeline, ("make_dspy_embed_fn",)),
            (
                runtime,
                (
                    "start_runtime",
                    "close_runtime",
                    "wait_ready",
                    "recall",
                    "recall_once",
                    "arecall",
                    "ask",
                    "ask_once",
                    "aask",
                    "recall_once_payload",
                    "lint_workspace",
                ),
            ),
        ):
            for sym in retired_syms:
                self.assertFalse(hasattr(mod, sym), f"Retired symbol {sym} leaked through {mod.__name__}")

        self.assertTrue(all(not name.startswith("_") for name in core.__all__))
        self.assertTrue(all(not name.startswith("_") for name in wiki.__all__))
        with self.assertRaises(AttributeError):
            _ = core._parse_config_scalar
        with self.assertRaises(AttributeError):
            _ = wiki._lint_single_card

        self.assertFalse((YAW_DIR / "daemon").exists(), "Retired yaw/daemon/ directory must remain absent")
        self.assertFalse((YAW_DIR / "core" / "constants.py").exists(), "Retired yaw/core/constants.py must be deleted")
        self.assertFalse(
            (YAW_DIR / "retrieval" / "rabitq.py").exists(), "Retired yaw/retrieval/rabitq.py must be deleted"
        )
        self.assertFalse(
            (YAW_DIR / "retrieval" / "rescore.py").exists(), "Retired yaw/retrieval/rescore.py must be deleted"
        )
        self.assertFalse(
            (YAW_DIR / "retrieval" / "forest.py").exists(), "Retired yaw/retrieval/forest.py must be deleted"
        )

    def test_domain_containment_and_zero_cross_domain_imports(self):
        """Rule 2 & 3: Monotonic L0-L7 DAG containment with zero upward or horizontal cross-domain edges."""
        py_files = sorted(YAW_DIR.rglob("*.py"))
        self.assertGreater(len(py_files), 0, "No .py files found in yaw/")

        violations = []
        for py_file in py_files:
            importer_pkg = get_canonical_package(py_file)
            if importer_pkg != "yaw":
                self.assertIn(
                    _yaw_domain(importer_pkg),
                    _ALLOWED_DOMAIN_IMPORTS,
                    f"{py_file.relative_to(PROJECT_ROOT)} belongs to undeclared domain '{importer_pkg}'",
                )
            imports = parse_module_imports(py_file)

            for lineno, imported_mod in imports:
                if (imported_mod.startswith("yaw.") or imported_mod == "yaw") and not is_allowed_internal_import(
                    importer_pkg, imported_mod
                ):
                    violations.append(
                        f"{py_file.relative_to(PROJECT_ROOT)}:{lineno}: "
                        f"package '{importer_pkg}' forbidden to import '{imported_mod}'"
                    )

        self.assertEqual(
            violations,
            [],
            "Architecture containment violations detected:\n" + "\n".join(violations),
        )

    def test_core_imports_stdlib_only(self):
        """Rule: yaw/core/** must strictly import standard library only (zero third-party, zero runtime)."""
        core_files = sorted((YAW_DIR / "core").rglob("*.py"))
        self.assertGreater(len(core_files), 0, "No .py files found in yaw/core/")

        # Python supplies the authoritative set, including platform-specific modules.
        stdlib_whitelist = sys.stdlib_module_names

        violations = []
        for py_file in core_files:
            imports = parse_module_imports(py_file)
            for lineno, mod in imports:
                top_pkg = mod.split(".")[0]
                if top_pkg == "yaw":
                    # Only yaw.core is permitted inside yaw.core
                    if not (mod == "yaw.core" or mod.startswith("yaw.core.")):
                        violations.append(f"{py_file.relative_to(PROJECT_ROOT)}:{lineno}: imports non-core '{mod}'")
                elif top_pkg not in stdlib_whitelist:
                    violations.append(f"{py_file.relative_to(PROJECT_ROOT)}:{lineno}: imports non-stdlib '{mod}'")

        self.assertEqual(
            violations,
            [],
            "yaw/core non-stdlib imports detected:\n" + "\n".join(violations),
        )

    def test_synthetic_boundary_violation_detection(self):
        """Verify monotonic L0-L7 DAG checks reject L0->L1, same-layer sibling, and upward edges."""
        # L0 -> higher layers forbidden; own descendants allowed
        self.assertFalse(is_allowed_internal_import("yaw.core", "yaw.datasets"))
        self.assertFalse(is_allowed_internal_import("yaw.core", "yaw.retrieval"))
        self.assertFalse(is_allowed_internal_import("yaw.core", "yaw.runtime"))
        self.assertTrue(is_allowed_internal_import("yaw.core", "yaw.core.types"))

        # Same-layer horizontal siblings forbidden across L1, L2, L5
        self.assertFalse(is_allowed_internal_import("yaw.datasets", "yaw.retrieval"))
        self.assertFalse(is_allowed_internal_import("yaw.retrieval", "yaw.datasets"))
        self.assertFalse(is_allowed_internal_import("yaw.pipeline", "yaw.wiki"))
        self.assertFalse(is_allowed_internal_import("yaw.wiki", "yaw.pipeline"))
        self.assertFalse(is_allowed_internal_import("yaw.mcp_server", "yaw.optimize"))
        self.assertFalse(is_allowed_internal_import("yaw.optimize", "yaw.mcp_server"))

        # Upward cross-layer and non-declared skip edges forbidden
        self.assertFalse(is_allowed_internal_import("yaw.retrieval", "yaw.pipeline"))
        self.assertFalse(is_allowed_internal_import("yaw.pipeline", "yaw.runtime"))
        self.assertFalse(is_allowed_internal_import("yaw.qa", "yaw.pipeline"))
        self.assertFalse(is_allowed_internal_import("yaw.runtime", "yaw.qa"))
        self.assertFalse(is_allowed_internal_import("yaw.optimize", "yaw.pipeline"))
        self.assertFalse(is_allowed_internal_import("yaw.wiki", "yaw.qa"))
        self.assertFalse(is_allowed_internal_import("yaw.wiki", "yaw.runtime"))
        self.assertFalse(is_allowed_internal_import("yaw.wiki", "yaw.mcp_server"))
        self.assertFalse(is_allowed_internal_import("yaw.runtime", "yaw.mcp_server"))
        self.assertFalse(is_allowed_internal_import("yaw.mcp_server", "yaw.cli"))
        self.assertFalse(is_allowed_internal_import("yaw.cli", "yaw.__main__"))
        self.assertFalse(is_allowed_internal_import("yaw.mcp_server", "yaw.retrieval"))
        self.assertFalse(is_allowed_internal_import("yaw.__main__", "yaw.core"))

        # Intra-package upward edges forbidden; downward edges and L0 core imports allowed
        self.assertFalse(is_allowed_internal_import("yaw.pkg_a", "yaw.pkg_b"))
        self.assertFalse(is_allowed_internal_import("yaw.pkg_a.sub", "yaw.pkg_a"))
        self.assertFalse(is_allowed_internal_import("yaw.retrieval.sub", "yaw.retrieval"))
        self.assertTrue(is_allowed_internal_import("yaw.pkg_a", "yaw.pkg_a.sub"))
        self.assertTrue(is_allowed_internal_import("yaw.pkg_a", "yaw.core.types"))
        self.assertTrue(is_allowed_internal_import("yaw.retrieval", "yaw.retrieval.graph"))
        self.assertTrue(is_allowed_internal_import("yaw.retrieval.sub", "yaw.core.types"))
        self.assertFalse(is_allowed_internal_import("yaw.pipeline", "yaw.retrieval.graph"))
        self.assertTrue(is_allowed_internal_import("yaw.pipeline", "yaw.retrieval"))
        self.assertTrue(is_allowed_internal_import("yaw.qa", "yaw.retrieval"))
        self.assertTrue(is_allowed_internal_import("yaw.qa", "yaw.wiki"))
        self.assertTrue(is_allowed_internal_import("yaw.qa", "yaw.runtime"))
        self.assertTrue(is_allowed_internal_import("yaw.wiki", "yaw.core"))
        self.assertTrue(is_allowed_internal_import("yaw.wiki", "yaw.retrieval"))
        self.assertTrue(is_allowed_internal_import("yaw.runtime", "yaw.pipeline"))
        self.assertTrue(is_allowed_internal_import("yaw.runtime", "yaw.wiki"))
        self.assertTrue(is_allowed_internal_import("yaw.optimize", "yaw.datasets"))
        self.assertTrue(is_allowed_internal_import("yaw.optimize", "yaw.wiki"))
        self.assertTrue(is_allowed_internal_import("yaw.optimize", "yaw.runtime"))
        self.assertTrue(is_allowed_internal_import("yaw.mcp_server", "yaw.qa"))
        self.assertTrue(is_allowed_internal_import("yaw.mcp_server", "yaw.runtime"))
        self.assertTrue(is_allowed_internal_import("yaw.cli", "yaw.mcp_server"))
        self.assertTrue(is_allowed_internal_import("yaw.__main__", "yaw.cli"))

    def test_zero_hipporag_imports_in_yaw(self):
        """Rule 4: Zero hipporag imports across the entire repository (yaw/, scripts/, tests/)."""
        py_files = (
            list(YAW_DIR.rglob("*.py"))
            + list((PROJECT_ROOT / "scripts").rglob("*.py"))
            + list((PROJECT_ROOT / "tests").rglob("*.py"))
        )
        self.assertGreater(len(py_files), 0)

        violations = []
        for py_file in py_files:
            if not py_file.exists():
                continue
            imports = parse_module_imports(py_file)
            for lineno, mod in imports:
                top_pkg = mod.split(".")[0]
                if top_pkg == "hipporag":
                    violations.append(
                        f"{py_file.relative_to(PROJECT_ROOT)}:{lineno}: forbidden upstream import '{mod}'"
                    )

        self.assertEqual(
            violations,
            [],
            "Forbidden hipporag imports detected in repository:\n" + "\n".join(violations),
        )

    def test_zero_cross_module_private_imports_and_exports(self):
        """Rule 5: Zero protected (_) or private (__) symbols in public facades or cross-module imports."""
        # 1. Check leaf package facades
        init_files = list(YAW_DIR.rglob("__init__.py"))
        for init_file in init_files:
            source = init_file.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(init_file))
            if (public_api := _extract_public_api_dict(tree)) is not None:
                for key in public_api.keys:
                    if isinstance(key, ast.Constant) and isinstance(key.value, str):
                        self.assertFalse(
                            key.value.startswith("_"),
                            f"Public facade {init_file.relative_to(PROJECT_ROOT)} exports "
                            f"protected/private symbol '{key.value}'",
                        )

        # 2. Check all yaw/**/*.py files for cross-module private imports
        py_files = list(YAW_DIR.rglob("*.py"))
        violations: list[str] = []
        for py_file in py_files:
            source = py_file.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    is_internal = node.level > 0 or (
                        bool(node.module) and (node.module.startswith("yaw.") or node.module == "yaw")
                    )
                    if is_internal:
                        violations.extend(
                            f"{py_file.relative_to(PROJECT_ROOT)}:{node.lineno}: "
                            f"cross-module import of protected/private symbol '{alias.name}' is forbidden"
                            for alias in node.names
                            if alias.name.startswith("_")
                        )

        self.assertEqual(
            violations,
            [],
            "Protected/private cross-module imports detected:\n" + "\n".join(violations),
        )

    def test_zero_cross_module_private_attributes(self):
        """Rule 5b: Zero cross-object private/protected attribute access across all Python files in yaw/.

        Forbids accessing _-prefixed attributes on objects other than self, cls, or super()
        (allowing stdlib os._exit), and forbids any access to ._provider across yaw/.
        """
        target_files = sorted(YAW_DIR.rglob("*.py"))
        self.assertGreater(len(target_files), 0, "No Python files found in yaw/")

        violations, provider_violations = _find_private_attr_violations(target_files)
        self.assertEqual(
            violations,
            [],
            "Cross-object private attribute accesses detected:\n" + "\n".join(violations),
        )
        self.assertEqual(
            provider_violations,
            [],
            "Forbidden ._provider attribute accesses detected in yaw/:\n" + "\n".join(provider_violations),
        )

    def test_zero_circular_dependencies_across_all_yaw_modules(self):
        """Rule 6: The global module import graph must form a strict DAG with zero circular dependencies."""
        graph = build_internal_import_graph()
        self.assertGreater(len(graph), 0, "No yaw modules detected for cycle analysis.")

        cycles = find_import_cycles(graph)
        cycle_strs = [" -> ".join(c) for c in cycles]
        self.assertEqual(
            cycle_strs,
            [],
            f"Detected {len(cycles)} circular import cycle(s) in yaw:\n" + "\n".join(cycle_strs),
        )

    def test_synthetic_cycle_detection(self):
        """Verify the cycle finder algorithm reliably identifies cycles when introduced."""
        synthetic_dag = {
            "a": {"b", "c"},
            "b": {"c"},
            "c": set(),
        }
        self.assertEqual(find_import_cycles(synthetic_dag), [])

        synthetic_cyclic = {
            "a": {"b"},
            "b": {"c"},
            "c": {"a"},
        }
        cycles = find_import_cycles(synthetic_cyclic)
        self.assertEqual(len(cycles), 1)
        self.assertEqual(cycles[0], ["a", "b", "c", "a"])

    def test_canonical_module_purity_and_behavioral_contracts(self):
        """Rule 12: Monotonic L0-L7 DAG, zero wrappers/legacy terms, recursive yaw/ & scripts/ allowlists."""
        stdlib = set(sys.stdlib_module_names)
        py_files = sorted(YAW_DIR.rglob("*.py"))
        self.assertGreater(len(py_files), 0, "No Python files found in yaw/")
        self.assertFalse((YAW_DIR / "daemon").exists(), "Retired yaw/daemon/ directory must not exist")

        vocab_violations = _validate_yaw_vocabulary_and_bases(py_files)
        self.assertEqual(vocab_violations, [], "Legacy vocabulary/wrapper violations:\n" + "\n".join(vocab_violations))

        yaw_rules, script_rules = _build_rule12_specs(stdlib)
        violations: list[str] = []
        for py_file in py_files:
            rel = py_file.relative_to(YAW_DIR)
            if rel == Path("__init__.py"):
                self.assertEqual(parse_module_imports(py_file), [])
                self.assertEqual(find_unresolvable_dynamic_imports(py_file), [])
                continue
            domain = rel.parts[0][:-3] if len(rel.parts) == 1 else rel.parts[0]
            self.assertIn(domain, yaw_rules, f"Unmapped file in yaw/: {rel.as_posix()}")
            spec = yaw_rules[domain]
            allow_getattr = py_file.name == "__init__.py" and is_leaf_package(py_file.parent)
            violations.extend(
                _validate_import_boundary(
                    py_file,
                    spec.allowed_top,
                    spec.allowed_yaw,
                    spec.forbidden,
                    allowed_exact=spec.allowed_exact,
                    forbidden_prefixes=spec.forbidden_prefixes,
                    allow_public_api_getattr=allow_getattr,
                )
            )

        script_files = sorted((PROJECT_ROOT / "scripts").rglob("*.py"))
        self.assertGreater(len(script_files), 0, "No Python files found in scripts/")
        for script_file in script_files:
            rel_script = script_file.relative_to(PROJECT_ROOT / "scripts").as_posix()
            self.assertIn(rel_script, script_rules, f"Unmapped file in scripts/: {rel_script}")
            spec = script_rules[rel_script]
            violations.extend(
                _validate_import_boundary(
                    script_file,
                    spec.allowed_top,
                    spec.allowed_yaw,
                    spec.forbidden,
                    allowed_exact=spec.allowed_exact,
                    forbidden_prefixes=spec.forbidden_prefixes,
                )
            )

        cli_files = [p for p in py_files if p.relative_to(YAW_DIR).parts[0] in {"cli.py", "cli"}]
        violations.extend(_validate_cli_lazy_imports(cli_files))
        self.assertEqual(violations, [], "Rule 12 boundary violations detected:\n" + "\n".join(violations))

    def test_zero_suppression_comments_across_repo(self):
        """Rule 12b: Zero # noqa, # ruff: noqa, or C901 suppression comments across yaw/, scripts/, and tests/."""
        py_files = sorted(
            list(YAW_DIR.rglob("*.py"))
            + list((PROJECT_ROOT / "scripts").rglob("*.py"))
            + list((PROJECT_ROOT / "tests").rglob("*.py"))
        )
        self.assertGreater(len(py_files), 0)
        violations = [
            f"{py_file.relative_to(PROJECT_ROOT)}:{lineno}: forbidden suppression comment {comment!r}"
            for py_file in py_files
            for lineno, comment in find_suppression_comments(py_file.read_text(encoding="utf-8"))
        ]
        self.assertEqual(violations, [], "Suppression comments detected:\n" + "\n".join(violations))

    def test_synthetic_dynamic_imports_and_suppression_comment_detection(self):
        """Verify static/dynamic importlib & __import__ detection and tokenize suppression comment scanner."""
        noqa_tok = "noqa"
        c901_tok = "C901"
        sample_src = "\n".join(
            [
                f"x = 1  # {noqa_tok}",
                f"y = 2  # {noqa_tok}: {c901_tok}",
                f"# ruff: {noqa_tok}",
                f'literal_ok = "# {noqa_tok}: {c901_tok}\\n# ruff: {noqa_tok}"',
            ]
        )
        hits = find_suppression_comments(sample_src)
        self.assertEqual([ln for ln, _ in hits], [1, 2, 3])

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            static_mod = tmp_path / "static_dyn.py"
            static_mod.write_text(
                "\n".join(
                    [
                        "import importlib",
                        "from importlib import import_module",
                        'm1 = importlib.import_module("yaw.pipeline")',
                        'm2 = import_module("dspy")',
                        'm3 = __import__("sqlite3")',
                    ]
                ),
                encoding="utf-8",
            )
            parsed = parse_module_imports(static_mod)
            imported_names = {mod for _, mod in parsed}
            self.assertTrue({"yaw.pipeline", "dspy", "sqlite3"}.issubset(imported_names))
            self.assertEqual(find_unresolvable_dynamic_imports(static_mod), [])

            unresolvable_mod = tmp_path / "dyn_var.py"
            unresolvable_mod.write_text(
                "\n".join(
                    [
                        "import importlib",
                        "def load(name: str):",
                        "    return importlib.import_module(name)",
                        "def load2(name: str):",
                        "    return __import__(name)",
                    ]
                ),
                encoding="utf-8",
            )
            unresolvable = find_unresolvable_dynamic_imports(unresolvable_mod)
            self.assertEqual(len(unresolvable), 2)
            self.assertEqual([ln for ln, _ in unresolvable], [3, 5])

    def test_rule12_cocoindex_fingerprint_and_pipeline_boundaries(self):
        """Verify narrow L1 cocoindex.connectorkits.fingerprint match and public CocoIndex pipeline boundaries."""
        yaw_rules, _ = _build_rule12_specs(set(sys.stdlib_module_names))
        retrieval_spec = yaw_rules["retrieval"]
        pipeline_spec = yaw_rules["pipeline"]
        self.assertEqual(retrieval_spec.allowed_exact, frozenset({"cocoindex.connectorkits.fingerprint"}))
        self.assertEqual(pipeline_spec.allowed_exact, frozenset())

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            ok_retrieval = tmp_path / "retrieval_ok.py"
            ok_retrieval.write_text(
                "from cocoindex.connectorkits.fingerprint import fingerprint_str\n",
                encoding="utf-8",
            )
            self.assertEqual(
                _validate_import_boundary(
                    ok_retrieval,
                    retrieval_spec.allowed_top,
                    retrieval_spec.allowed_yaw,
                    retrieval_spec.forbidden,
                    allowed_exact=retrieval_spec.allowed_exact,
                ),
                [],
            )

            bad_retrieval_imports = [
                "import cocoindex\n",
                "from cocoindex import Environment, App\n",
                "from cocoindex.connectors import sqlite\n",
                "from cocoindex.ops.code import CodeSource\n",
                "from cocoindex._internal.core import render_ranges\n",
                "from cocoindex.connectorkits import fingerprint\n",
                "from cocoindex.connectorkits.fingerprint.extra import something\n",
            ]
            for idx, snippet in enumerate(bad_retrieval_imports):
                bad_mod = tmp_path / f"retrieval_bad_{idx}.py"
                bad_mod.write_text(snippet, encoding="utf-8")
                bad_hits = _validate_import_boundary(
                    bad_mod,
                    retrieval_spec.allowed_top,
                    retrieval_spec.allowed_yaw,
                    retrieval_spec.forbidden,
                    allowed_exact=retrieval_spec.allowed_exact,
                )
                self.assertGreater(len(bad_hits), 0, f"Expected Rule 12 rejection in retrieval for {snippet!r}")

            ok_pipeline = tmp_path / "pipeline_ok.py"
            ok_pipeline.write_text(
                "\n".join(
                    [
                        "from cocoindex.ops.code import CodeMatch, CodeSource, render_match",
                        "from cocoindex.ops.text import RecursiveSplitter, detect_code_language",
                        "from cocoindex.resources.chunk import Chunk, TextPosition",
                    ]
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                _validate_import_boundary(
                    ok_pipeline,
                    pipeline_spec.allowed_top,
                    pipeline_spec.allowed_yaw,
                    pipeline_spec.forbidden,
                    allowed_exact=pipeline_spec.allowed_exact,
                    forbidden_prefixes=pipeline_spec.forbidden_prefixes,
                ),
                [],
            )
            bad_pipeline_imports = [
                "from cocoindex._internal.core import render_ranges\n",
                "from cocoindex._internal.core import CodeSource\n",
                "from cocoindex._internal.other import x\n",
                "import cocoindex._internal\n",
                "from cocoindex._internal import memo_fingerprint\n",
                "from cocoindex._internal.core.sub import y\n",
            ]
            for idx, snippet in enumerate(bad_pipeline_imports):
                bad_pipe = tmp_path / f"pipeline_bad_{idx}.py"
                bad_pipe.write_text(snippet, encoding="utf-8")
                bad_pipe_hits = _validate_import_boundary(
                    bad_pipe,
                    pipeline_spec.allowed_top,
                    pipeline_spec.allowed_yaw,
                    pipeline_spec.forbidden,
                    allowed_exact=pipeline_spec.allowed_exact,
                    forbidden_prefixes=pipeline_spec.forbidden_prefixes,
                )
                self.assertGreater(len(bad_pipe_hits), 0, f"Expected Rule 12 rejection in pipeline for {snippet!r}")
            attr_violations, provider_violations = _find_private_attr_violations([ok_pipeline])
            self.assertEqual(attr_violations, [])
            self.assertEqual(provider_violations, [])

            bad_attr_pipeline = tmp_path / "pipeline_bad_attr.py"
            bad_attr_pipeline.write_text(
                "import cocoindex\n"
                "x = cocoindex._internal.core.render_ranges\n"
                "y = getattr(cocoindex, '_secret', None)\n",
                encoding="utf-8",
            )
            bad_attr_hits, _ = _find_private_attr_violations([bad_attr_pipeline])
            self.assertEqual(len(bad_attr_hits), 2)

    def test_rule12_wiki_and_yaml_markdown_boundaries(self):
        """Verify yaw.wiki boundaries and L1/L2 yaml/markdown_it rules (yaml allowed in retrieval/wiki)."""
        yaw_rules, _ = _build_rule12_specs(set(sys.stdlib_module_names))
        wiki_spec = yaw_rules["wiki"]
        retrieval_spec = yaw_rules["retrieval"]
        pipeline_spec = yaw_rules["pipeline"]

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            ok_wiki = tmp_path / "wiki_ok.py"
            ok_wiki.write_text(
                "\n".join(
                    [
                        "import yaml",
                        "import dspy",
                        "from yaw.retrieval import verify_source_fingerprint",
                    ]
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                _validate_import_boundary(
                    ok_wiki,
                    wiki_spec.allowed_top,
                    wiki_spec.allowed_yaw,
                    wiki_spec.forbidden,
                    allowed_exact=wiki_spec.allowed_exact,
                    forbidden_prefixes=wiki_spec.forbidden_prefixes,
                ),
                [],
            )

            for idx, snippet in enumerate(
                [
                    "import cocoindex\n",
                    "import yaw.runtime\n",
                    "from yaw.pipeline import start_pipeline\n",
                    "import markdown_it\n",
                ]
            ):
                bad_wiki = tmp_path / f"wiki_bad_{idx}.py"
                bad_wiki.write_text(snippet, encoding="utf-8")
                hits = _validate_import_boundary(
                    bad_wiki,
                    wiki_spec.allowed_top,
                    wiki_spec.allowed_yaw,
                    wiki_spec.forbidden,
                    allowed_exact=wiki_spec.allowed_exact,
                    forbidden_prefixes=wiki_spec.forbidden_prefixes,
                )
                self.assertGreater(len(hits), 0, f"Expected Rule 12 rejection in wiki for {snippet!r}")

            ok_retrieval_yaml = tmp_path / "retrieval_yaml_ok.py"
            ok_retrieval_yaml.write_text("import yaml\n", encoding="utf-8")
            self.assertEqual(
                _validate_import_boundary(
                    ok_retrieval_yaml,
                    retrieval_spec.allowed_top,
                    retrieval_spec.allowed_yaw,
                    retrieval_spec.forbidden,
                    allowed_exact=retrieval_spec.allowed_exact,
                    forbidden_prefixes=retrieval_spec.forbidden_prefixes,
                ),
                [],
            )

            for name, spec, bad_snippets in (
                ("retrieval", retrieval_spec, ("import markdown_it\n",)),
                ("pipeline", pipeline_spec, ("import yaml\n", "import markdown_it\n")),
            ):
                for mod_idx, snippet in enumerate(bad_snippets):
                    bad_mod = tmp_path / f"{name}_bad_{mod_idx}.py"
                    bad_mod.write_text(snippet, encoding="utf-8")
                    hits = _validate_import_boundary(
                        bad_mod,
                        spec.allowed_top,
                        spec.allowed_yaw,
                        spec.forbidden,
                        allowed_exact=spec.allowed_exact,
                        forbidden_prefixes=spec.forbidden_prefixes,
                    )
                    self.assertGreater(len(hits), 0, f"Expected Rule 12 rejection in {name} for {snippet!r}")

    def test_purged_dependencies_banned_across_yaw(self):
        """Rule 13: Purged dependencies (sqlite_vec, spacy, en_core_web_sm, optuna) are absent across all yaw/**."""
        banned_pkgs = {"sqlite_vec", "spacy", "en_core_web_sm", "optuna"}
        banned_re = re.compile(r"(sqlite_vec|sqlite-vec|spacy|en_core_web_sm|en-core-web-sm|optuna)", re.IGNORECASE)
        source_files = sorted(
            p
            for p in YAW_DIR.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and "outputs" not in p.parts and p.suffix != ".pyc"
        )
        self.assertGreater(len(source_files), 0)

        violations: list[str] = []
        for file_path in source_files:
            rel = file_path.relative_to(PROJECT_ROOT)
            text = file_path.read_text(encoding="utf-8")
            for lineno, line in enumerate(text.splitlines(), start=1):
                if m := banned_re.search(line):
                    violations.append(f"{rel}:{lineno}: banned dependency reference {m.group(0)!r}")
            if file_path.suffix == ".py":
                for lineno, mod in parse_module_imports(file_path):
                    top = mod.split(".")[0]
                    if top in banned_pkgs:
                        violations.append(f"{rel}:{lineno}: banned import '{mod}'")

        self.assertEqual(
            violations,
            [],
            "Purged dependency references found under yaw/:\n" + "\n".join(violations),
        )

    def test_public_release_hygiene_zero_personal_paths(self):
        """Rule 15: Public source, docs, CI, tests, and agent files contain zero personal paths or vendor tokens."""
        forbidden_re = re.compile(
            r"(C:\\Users\\|/home/|file://"
            + r"/(?:[A-Za-z]:|Users/|home/)|UNSLOTH_"
            + r"STUDIO|AppData\\Local\\GitHubDesktop"
            + r"|\.gemini|antigravity|unsloth)",
            re.IGNORECASE,
        )
        scan_files = (
            sorted(YAW_DIR.rglob("*.py"))
            + sorted((PROJECT_ROOT / "scripts").rglob("*.py"))
            + [p for p in sorted((PROJECT_ROOT / "tests").rglob("*.py")) if p.name != "test_architecture.py"]
            + sorted(DOCS_DIR.rglob("*.md"))
            + [
                p
                for p in sorted((PROJECT_ROOT / ".github").rglob("*"))
                if p.is_file() and p.suffix in {".yml", ".yaml", ".md"}
            ]
            + sorted(RULES_DIR.glob("*.md"))
            + sorted(AGENTS_DIR.rglob("*.md"))
            + [p for p in sorted(SKILLS_DIR.rglob("*")) if p.is_file() and p.suffix in {".md", ".py"}]
            + [
                PROJECT_ROOT / "AGENTS.md",
                PROJECT_ROOT / "FOUNDATIONAL.md",
                PROJECT_ROOT / "README.md",
                PROJECT_ROOT / "CHANGELOG.md",
                PROJECT_ROOT / "CONTRIBUTING.md",
                PROJECT_ROOT / "SECURITY.md",
                PROJECT_ROOT / "yaw.toml",
                PROJECT_ROOT / "pyproject.toml",
            ]
        )
        leaks: list[str] = []
        for path in scan_files:
            if not path.is_file():
                continue
            rel = path.relative_to(PROJECT_ROOT).as_posix()
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                if m := forbidden_re.search(line):
                    leaks.append(f"{rel}:{lineno}: matched {m.group(0)!r}")
        self.assertEqual(leaks, [], "Personal paths or vendor tokens leaked:\n" + "\n".join(leaks))


_SENTRUX_MIN_REPO_QUALITY = 7018
_SENTRUX_MIN_YAW_QUALITY = 7216


def _sentrux_mcp_health(sentrux_bin: str, target_path: str) -> dict[str, Any]:
    reqs = [
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "yaw-arch-test", "version": "1.0"},
                },
            }
        ),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "scan", "arguments": {"path": target_path}},
            }
        ),
        json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "health", "arguments": {}}}),
    ]
    proc = subprocess.run(
        [sentrux_bin, "mcp"],
        cwd=PROJECT_ROOT,
        input="\n".join(reqs) + "\n",
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"sentrux mcp failed ({proc.returncode}): {proc.stderr}"
    by_id: dict[int, dict[str, Any]] = {}
    for line in proc.stdout.splitlines():
        if stripped := line.strip():
            msg = json.loads(stripped)
            if isinstance(msg, dict) and isinstance(msg.get("id"), int):
                by_id[msg["id"]] = msg
    health_resp = by_id[3]
    assert "error" not in health_resp, health_resp
    return json.loads(health_resp["result"]["content"][0]["text"])


def test_sentrux_quality_ratchet() -> None:
    """Enforce monotonic Sentrux structural quality ratchet and zero-cycle/god-file gate."""
    sentrux_bin = shutil.which("sentrux")
    if sentrux_bin is None:
        pytest.skip("sentrux binary not on PATH")

    repo_health = _sentrux_mcp_health(sentrux_bin, ".")
    yaw_health = _sentrux_mcp_health(sentrux_bin, "yaw")
    assert int(repo_health["quality_signal"]) >= _SENTRUX_MIN_REPO_QUALITY, repo_health
    assert int(yaw_health["quality_signal"]) >= _SENTRUX_MIN_YAW_QUALITY, yaw_health
    assert repo_health["root_causes"]["acyclicity"]["raw"] == 0, repo_health
    assert yaw_health["root_causes"]["acyclicity"]["raw"] == 0, yaw_health

    if (PROJECT_ROOT / ".sentrux" / "baseline.json").is_file():
        gate = subprocess.run(
            [sentrux_bin, "gate", "."],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
            check=False,
        )
        assert gate.returncode == 0, gate.stdout + gate.stderr
        assert "No degradation detected" in gate.stdout, gate.stdout
        assert "Cycles:       0" in gate.stdout, gate.stdout
        assert "God files:    0" in gate.stdout, gate.stdout


if __name__ == "__main__":
    unittest.main()
