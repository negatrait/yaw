"""Repository docs, agent rules, skills, and wheel packaging architecture tests."""

import re
import unittest
from pathlib import Path

from tests.core.arch_checks import (
    _BACKTICKED_LINK_RE,
    _CANONICAL_DOCS_INVENTORY,
    _LINE_FRAG_RE,
    _MD_LINK_RE,
    _VALID_SUBAGENT_TOOLS,
    _WIKI_LINK_RE,
    AGENTS_DIR,
    DOCS_DIR,
    PROJECT_ROOT,
    RULES_DIR,
    SKILLS_DIR,
    YAW_DIR,
    _collect_anchors_and_line_count,
    _parse_opening_relation_table,
    _parse_yaml_frontmatter,
    _posix_full_match,
    _strip_fenced_code_blocks,
    _strip_fenced_lines,
)


class ArchitectureDocsTests(unittest.TestCase):
    def test_agent_rules_yaml_frontmatter_and_size_caps(self):
        """Rule 7: All .agents/rules/*.md files (when present) have valid YAML frontmatter, <4 KB, and 0 @[] links."""
        if not RULES_DIR.is_dir():
            return
        rule_files = sorted(RULES_DIR.glob("*.md"))
        self.assertEqual(
            {f.name for f in rule_files},
            {
                "core-and-architecture.md",
                "retrieval.md",
                "pipeline-and-wiki.md",
                "runtime-mcp-cli.md",
                "tests-docs-agents.md",
            },
        )

        for rule_file in rule_files:
            rel = rule_file.relative_to(PROJECT_ROOT)
            size_bytes = len(rule_file.read_bytes())
            self.assertLess(size_bytes, 4096, f"Rule {rel} exceeds 4 KB cap ({size_bytes} bytes)")

            meta, body = _parse_yaml_frontmatter(rule_file)
            self.assertEqual(meta.get("trigger"), "glob", f"Rule {rel} must set trigger: glob")
            globs_val = meta.get("globs")
            self.assertIsInstance(globs_val, str, f"Rule {rel} globs must be a YAML string")
            assert isinstance(globs_val, str)
            patterns = [p.strip() for p in globs_val.split(",") if p.strip()]
            self.assertGreater(len(patterns), 0, f"Rule {rel} must declare at least one glob pattern")

            desc = meta.get("description")
            self.assertIsInstance(desc, str, f"Rule {rel} must declare a description string")
            assert isinstance(desc, str)
            word_count = len(desc.split())
            self.assertTrue(1 <= word_count <= 60, f"Rule {rel} description must be 1..60 words (got {word_count})")
            self.assertNotIn("@[", body, f"Rule {rel} must use pointer links [label](path), never @[label](path)")

    def test_custom_subagents_yaml_frontmatter_and_tool_validity(self):
        """Rule 8: Local subagents and skills mount cleanly when present with valid YAML and tools."""
        if not (AGENTS_DIR.is_dir() or SKILLS_DIR.is_dir()):
            return
        expected_agents = {"critic", "implementer"}
        agent_files = {p.parent.name: p for p in AGENTS_DIR.glob("*/agent.md")}
        self.assertEqual(set(agent_files.keys()), expected_agents)

        retired_markers = (
            "sample-llm-wiki",
            "pyshacl.validate",
            "lean-ctx",
            "audit_report.md",
            "vec0",
            "DatabaseSink",
            "ppr.py",
            "hmm.py",
            "spacy",
            "sqlite-vec",
            "sqlite_vec",
            "optuna",
            "dspy.RLM",
            "dspy-rlm-module",
        )
        for agent_name, agent_path in sorted(agent_files.items()):
            rel = agent_path.relative_to(PROJECT_ROOT)
            meta, body = _parse_yaml_frontmatter(agent_path)
            self.assertEqual(meta.get("name"), agent_name, f"Subagent {rel} name mismatch")
            self.assertIs(meta.get("hidden"), False, f"Subagent {rel} must set hidden: false to mount in <subagents>")
            self.assertIs(
                meta.get("inheritCustomizations"),
                True,
                f"Subagent {rel} must set inheritCustomizations: true",
            )

            desc = meta.get("description")
            self.assertIsInstance(desc, str, f"Subagent {rel} must declare a description string")
            assert isinstance(desc, str)
            word_count = len(desc.split())
            self.assertTrue(1 <= word_count <= 60, f"Subagent {rel} description must be 1..60 words (got {word_count})")

            tools = meta.get("tools")
            self.assertIsInstance(tools, list, f"Subagent {rel} tools must be a YAML list")
            assert isinstance(tools, list)
            unknown_tools = set(tools) - _VALID_SUBAGENT_TOOLS
            self.assertEqual(unknown_tools, set(), f"Subagent {rel} declares invalid tools: {sorted(unknown_tools)}")
            if agent_name == "critic":
                self.assertTrue(
                    {"write_file", "edit_file"}.isdisjoint(tools),
                    "Critic subagent must remain read-only (no write_file or edit_file)",
                )

            body_cf = body.casefold()
            for marker in retired_markers:
                self.assertNotIn(marker.casefold(), body_cf, f"Subagent {rel} contains retired reference '{marker}'")

        # Validate active .agents/skills/*/SKILL.md frontmatter and enforce retired-marker ban across skills and rules.
        self.assertFalse((SKILLS_DIR / "dspy-rlm-module").exists(), "Retired dspy-rlm-module skill must not exist")
        self.assertFalse((SKILLS_DIR / "spacy").exists(), "Retired spacy skill must not exist")

        skill_dirs = sorted(p for p in SKILLS_DIR.iterdir() if p.is_dir())
        self.assertGreater(len(skill_dirs), 0, "No skill directories found in .agents/skills/")
        for skill_dir in skill_dirs:
            skill_md = skill_dir / "SKILL.md"
            self.assertTrue(skill_md.is_file(), f"Skill directory {skill_dir.name} missing SKILL.md")
            rel = skill_md.relative_to(PROJECT_ROOT)
            meta, _ = _parse_yaml_frontmatter(skill_md)
            self.assertEqual(meta.get("name"), skill_dir.name, f"Skill {rel} name must match directory")
            desc = meta.get("description")
            self.assertIsInstance(desc, str, f"Skill {rel} must declare a description string")
            assert isinstance(desc, str)
            word_count = len(desc.split())
            self.assertTrue(1 <= word_count <= 60, f"Skill {rel} description must be 1..60 words (got {word_count})")

        extended_markers = retired_markers + ("vec_distance_cosine", "temperature=0.0")
        for skill_file in sorted(p for p in SKILLS_DIR.rglob("*") if p.is_file() and p.suffix in {".md", ".py"}):
            rel = skill_file.relative_to(PROJECT_ROOT)
            text_cf = skill_file.read_text(encoding="utf-8").casefold()
            for marker in extended_markers:
                self.assertNotIn(marker.casefold(), text_cf, f"Skill {rel} contains retired marker '{marker}'")

        for rule_file in sorted(RULES_DIR.glob("*.md")):
            rel = rule_file.relative_to(PROJECT_ROOT)
            for lineno, line in enumerate(rule_file.read_text(encoding="utf-8").splitlines(), start=1):
                line_cf = line.casefold()
                for marker in extended_markers:
                    self.assertNotIn(
                        marker.casefold(),
                        line_cf,
                        f"Rule {rel}:{lineno} contains retired marker '{marker}'",
                    )

    def test_every_repo_target_file_matches_at_least_one_rule_glob(self):
        """Rule 9: Every repo target file matches its owning .agents/rules glob when .agents/rules/ is present."""
        if not RULES_DIR.is_dir():
            return
        rule_globs_by_name: dict[str, list[str]] = {}
        for rule_file in sorted(RULES_DIR.glob("*.md")):
            meta, _ = _parse_yaml_frontmatter(rule_file)
            globs_val = meta.get("globs")
            assert isinstance(globs_val, str)
            rule_globs_by_name[rule_file.name] = [p.strip() for p in globs_val.split(",") if p.strip()]

        target_files = (
            list(YAW_DIR.rglob("*.py"))
            + list((PROJECT_ROOT / "tests").rglob("*.py"))
            + list((PROJECT_ROOT / "scripts").rglob("*.py"))
            + list(DOCS_DIR.rglob("*.md"))
            + list(RULES_DIR.glob("*.md"))
            + list(AGENTS_DIR.rglob("*.md"))
            + list(SKILLS_DIR.rglob("*.md"))
            + [
                PROJECT_ROOT / "AGENTS.md",
                PROJECT_ROOT / "FOUNDATIONAL.md",
                PROJECT_ROOT / "README.md",
                PROJECT_ROOT / "CHANGELOG.md",
                PROJECT_ROOT / "CONTRIBUTING.md",
                PROJECT_ROOT / "SECURITY.md",
            ]
        )
        self.assertGreater(len(target_files), 0)

        unmatched: list[str] = []
        overlapping: list[str] = []
        for file_path in target_files:
            rel_posix = file_path.relative_to(PROJECT_ROOT).as_posix()
            matched_rules = [
                rule_name
                for rule_name, patterns in rule_globs_by_name.items()
                if any(_posix_full_match(rel_posix, pattern) for pattern in patterns)
            ]
            if not matched_rules:
                unmatched.append(rel_posix)
            elif len(matched_rules) > 1 and rel_posix != "tests/core/test_architecture.py":
                overlapping.append(f"{rel_posix}: matched multiple rules {matched_rules}")

        self.assertEqual(
            unmatched,
            [],
            "Repository files not covered by any .agents/rules/*.md glob:\n" + "\n".join(unmatched),
        )
        self.assertEqual(
            overlapping,
            [],
            "Repository files matched overlapping .agents/rules/*.md globs:\n" + "\n".join(overlapping),
        )

    def test_zero_broken_markdown_links_and_zero_wiki_links(self):
        """Rule 10: Zero [[wiki-links]] or broken relative Markdown links across rules, agents, skills, and docs."""
        doc_files = sorted(DOCS_DIR.rglob("*.md"))
        checked_files = (
            [
                PROJECT_ROOT / "AGENTS.md",
                PROJECT_ROOT / "FOUNDATIONAL.md",
                PROJECT_ROOT / "README.md",
                PROJECT_ROOT / "CHANGELOG.md",
                PROJECT_ROOT / "CONTRIBUTING.md",
                PROJECT_ROOT / "SECURITY.md",
            ]
            + sorted(RULES_DIR.glob("*.md"))
            + sorted(AGENTS_DIR.glob("*/agent.md"))
            + sorted(SKILLS_DIR.rglob("*.md"))
            + doc_files
        )

        wiki_violations: list[str] = []
        backticked_links: list[str] = []
        broken_links: list[str] = []
        target_cache: dict[Path, tuple[set[str], int]] = {}
        for md_file in checked_files:
            rel_source = md_file.relative_to(PROJECT_ROOT)
            raw_text = md_file.read_text(encoding="utf-8")
            for line in _strip_fenced_lines(raw_text):
                backticked_links.extend(
                    f"{rel_source}: backticked doc link {match.group(0)}"
                    for match in _BACKTICKED_LINK_RE.finditer(line)
                )
            prose = _strip_fenced_code_blocks(raw_text)
            wiki_violations.extend(
                f"{rel_source}: forbidden wiki-link {match.group(0)}" for match in _WIKI_LINK_RE.finditer(prose)
            )

            for match in _MD_LINK_RE.finditer(prose):
                raw_target = match.group(1).strip()
                if not raw_target or raw_target.startswith(
                    ("http://", "https://", "mailto:", "file://", "conversation://")
                ):
                    continue
                path_part, _, raw_frag = raw_target.partition("#")
                path_part = path_part.strip()
                frag = raw_frag.strip()
                resolved = md_file.resolve() if not path_part else (md_file.parent / path_part).resolve()
                if not resolved.exists():
                    broken_links.append(f"{rel_source}: broken relative link '{raw_target}' -> {resolved}")
                    continue
                if not frag:
                    continue
                if not resolved.is_file():
                    broken_links.append(f"{rel_source}: fragment '#{frag}' on non-file target '{raw_target}'")
                    continue
                if resolved not in target_cache:
                    target_cache[resolved] = _collect_anchors_and_line_count(resolved)
                anchors, total_lines = target_cache[resolved]
                if line_match := _LINE_FRAG_RE.match(frag):
                    start = int(line_match.group(1))
                    end = int(line_match.group(2)) if line_match.group(2) else start
                    if not (1 <= start <= end <= total_lines):
                        broken_links.append(
                            f"{rel_source}: out-of-range line fragment '{raw_target}' (lines=1..{total_lines})"
                        )
                elif frag.lower() not in anchors:
                    broken_links.append(f"{rel_source}: broken heading/anchor fragment '{raw_target}'")

        self.assertEqual(wiki_violations, [], "Forbidden [[wiki-links]] found:\n" + "\n".join(wiki_violations))
        self.assertEqual(backticked_links, [], "Backticked doc links found:\n" + "\n".join(backticked_links))
        self.assertEqual(broken_links, [], "Broken relative Markdown links found:\n" + "\n".join(broken_links))

    def _tier2_specs(self) -> tuple[str, ...]:
        return (
            "architecture.md",
            "retrieval-math.md",
            "mcp-and-wiki.md",
            "benchmarks.md",
            "roadmap.md",
            "review-backlog.md",
        )

    def _read_tier2_rows(self, spec_name: str) -> dict[str, str]:
        rows = _parse_opening_relation_table(DOCS_DIR / spec_name)
        self.assertTrue(rows, f"docs/{spec_name} must open with a '| Relation | Links |' navigation table")
        for required_rel in ("Owns code", "Rules", "Peers"):
            self.assertIn(
                required_rel,
                rows,
                f"docs/{spec_name} opening navigation table is missing required row {required_rel!r}",
            )
        return rows

    def test_every_doc_is_reachable_from_rules_and_canonical_inventory(self):
        """Rule 11a: docs/ matches the 6-file canonical inventory and every doc is reachable from domain rules."""
        actual_docs = {p.name for p in DOCS_DIR.glob("*.md")}
        self.assertEqual(
            actual_docs,
            _CANONICAL_DOCS_INVENTORY,
            f"docs/ inventory drift. Extra: {sorted(actual_docs - _CANONICAL_DOCS_INVENTORY)}, "
            f"Missing: {sorted(_CANONICAL_DOCS_INVENTORY - actual_docs)}",
        )
        if not RULES_DIR.is_dir():
            return
        domain_rules = (
            "core-and-architecture.md",
            "retrieval.md",
            "pipeline-and-wiki.md",
            "runtime-mcp-cli.md",
            "tests-docs-agents.md",
        )
        linked_docs: set[str] = set()
        for rule_name in domain_rules:
            rule_file = RULES_DIR / rule_name
            _, body = _parse_yaml_frontmatter(rule_file)
            for match in _MD_LINK_RE.finditer(body):
                raw_target = match.group(1).split("#", 1)[0].strip()
                if not raw_target or raw_target.startswith(("http://", "https://", "file://", "conversation://")):
                    continue
                resolved = (rule_file.parent / raw_target).resolve()
                if resolved.parent == DOCS_DIR.resolve() and resolved.suffix == ".md":
                    linked_docs.add(resolved.name)
        unreachable = sorted(_CANONICAL_DOCS_INVENTORY - linked_docs)
        self.assertEqual(
            unreachable,
            [],
            f"docs/*.md files not reachable from domain rules {domain_rules}: {unreachable}",
        )

    def test_canonical_docs_have_no_retired_daemon_navigation_paths(self):
        """Rule 11b: Canonical docs navigation rows contain zero retired yaw/daemon paths."""
        stale_nav: list[str] = []
        for doc_name in sorted(_CANONICAL_DOCS_INVENTORY):
            doc_file = DOCS_DIR / doc_name
            for lineno, line in enumerate(doc_file.read_text(encoding="utf-8").splitlines(), start=1):
                stripped = line.lstrip()
                if re.match(r"^\|\s*(?:Owns code|Rules)\s*\|", stripped) and re.search(
                    r"\byaw/daemon(?:/|\b)", stripped
                ):
                    stale_nav.append(f"docs/{doc_name}:{lineno}: retired yaw/daemon path in navigation row")
        self.assertEqual(
            stale_nav,
            [],
            "Retired yaw/daemon/ paths found in canonical docs navigation tables:\n" + "\n".join(stale_nav),
        )

    def test_every_yaw_module_has_single_tier2_spec_owner(self):
        """Rule 11c: Every yaw/ Python module has exactly one Tier-2 spec owner via explicit Owns code tokens."""
        yaw_files = sorted(p.relative_to(PROJECT_ROOT).as_posix() for p in YAW_DIR.rglob("*.py"))
        self.assertGreater(len(yaw_files), 0, "No Python files found in yaw/")
        owners_by_yaw_file: dict[str, list[str]] = {rel: [] for rel in yaw_files}
        for spec_name in self._tier2_specs():
            owns_cell = self._read_tier2_rows(spec_name)["Owns code"]
            self.assertFalse(
                "{" in owns_cell or "}" in owns_cell,
                f"docs/{spec_name} Owns code row must list explicit paths or '*' globs without brace expansion",
            )
            for token in re.findall(r"\byaw/[A-Za-z0-9_./*-]+", owns_cell):
                matched = [rel for rel in yaw_files if _posix_full_match(rel, token)]
                self.assertTrue(matched, f"docs/{spec_name} Owns code token {token!r} matched 0 files under yaw/")
                for rel in matched:
                    owners_by_yaw_file[rel].append(spec_name)
        unowned = [rel for rel, owners in owners_by_yaw_file.items() if not owners]
        multi_owned = [f"{rel}: {owners}" for rel, owners in owners_by_yaw_file.items() if len(owners) > 1]
        self.assertEqual(unowned, [], f"yaw/ modules with no Owns code spec owner: {unowned}")
        self.assertEqual(multi_owned, [], f"yaw/ modules with multiple Owns code spec owners: {multi_owned}")

    def test_tier2_specs_have_symmetric_peer_links(self):
        """Rule 11d: Tier-2 spec Peers rows link only to active peer specs without self-links and are symmetric."""
        tier2_specs = self._tier2_specs()
        peers_by_spec: dict[str, set[str]] = {}
        for spec_name in tier2_specs:
            rows = self._read_tier2_rows(spec_name)
            peer_targets: set[str] = set()
            for match in _MD_LINK_RE.finditer(rows["Peers"]):
                raw_target = match.group(1).split("#", 1)[0].strip()
                resolved = (DOCS_DIR / raw_target).resolve()
                self.assertEqual(
                    resolved.parent,
                    DOCS_DIR.resolve(),
                    f"docs/{spec_name} Peers link {raw_target!r} must target an active Tier-2 spec in docs/",
                )
                self.assertIn(
                    resolved.name,
                    tier2_specs,
                    f"docs/{spec_name} Peers link {raw_target!r} is not an active Tier-2 spec",
                )
                self.assertNotEqual(resolved.name, spec_name, f"docs/{spec_name} Peers row must not self-link")
                peer_targets.add(resolved.name)
            peers_by_spec[spec_name] = peer_targets
        asymmetric_peers = [
            f"docs/{a} lists {b} in Peers, but docs/{b} omits {a}"
            for a in tier2_specs
            for b in sorted(peers_by_spec[a])
            if a not in peers_by_spec[b]
        ]
        self.assertEqual(asymmetric_peers, [], "Asymmetric Tier-2 Peers rows:\n" + "\n".join(asymmetric_peers))

    def test_wheel_packaging_hygiene_and_bundled_catalog(self):
        """Rule 14: Wheel ships only yaw/ + yaw.core/ with py.typed & baselines.json and lean runtime deps."""
        import json
        import tomllib
        from importlib import resources

        import yaw.datasets as yaw_datasets

        data = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        project = data["project"]
        self.assertEqual(set(project["scripts"].keys()), {"yaw"})

        setuptools_cfg = data["tool"]["setuptools"]
        expected_packages = sorted(
            ".".join(p.parent.relative_to(PROJECT_ROOT).parts) for p in YAW_DIR.rglob("__init__.py")
        )
        self.assertEqual(sorted(setuptools_cfg["packages"]), expected_packages)
        self.assertNotIn("py-modules", setuptools_cfg)
        self.assertNotIn("find", setuptools_cfg)
        package_data_yaw = set(setuptools_cfg["package-data"]["yaw"])
        self.assertLessEqual({"py.typed", "baselines.json"}, package_data_yaw)
        for rel in sorted(package_data_yaw):
            self.assertTrue((YAW_DIR / rel).is_file(), f"Declared package-data missing on disk: yaw/{rel}")

        def _req_names(reqs: list[str]) -> set[str]:
            names: set[str] = set()
            for req in reqs:
                match = re.match(r"^\s*([A-Za-z0-9._-]+)", req)
                if match:
                    names.add(match.group(1).lower().replace("_", "-"))
            return names

        runtime_deps = list(project["dependencies"])
        dev_deps = list(data["dependency-groups"]["dev"])
        runtime_names = _req_names(runtime_deps)
        dev_names = _req_names(dev_deps)
        self.assertIn("pyyaml", runtime_names)
        self.assertNotIn("matplotlib", runtime_names)
        self.assertNotIn("psutil", runtime_names)
        self.assertIn("matplotlib", dev_names)
        self.assertIn("psutil", dev_names)

        ruff_lint = data["tool"]["ruff"]["lint"]
        complexity_code = "C" + "901"
        self.assertIn(complexity_code, ruff_lint["select"])
        self.assertNotIn(complexity_code, ruff_lint.get("ignore", []))
        self.assertNotIn(complexity_code, ruff_lint.get("extend-ignore", []))
        for ignored_codes in ruff_lint.get("per-file-ignores", {}).values():
            self.assertNotIn(complexity_code, ignored_codes)
        self.assertEqual(ruff_lint["mccabe"]["max-complexity"], 15)
        coco_deps = [d for d in runtime_deps if d.lower().startswith("cocoindex")]
        self.assertTrue(
            any(d.startswith("cocoindex>=1.2.0") for d in coco_deps),
            f"Expected cocoindex>=1.2.0 in project.dependencies, got {coco_deps}",
        )

        catalog_res = resources.files("yaw").joinpath("baselines.json")
        self.assertTrue(catalog_res.is_file())
        catalog = json.loads(catalog_res.read_text(encoding="utf-8"))
        self.assertEqual(tuple(catalog["datasets"].keys()), yaw_datasets.DATASETS)
        self.assertEqual(dict(catalog["baselines"]), yaw_datasets.BASELINES)

        self.assertFalse((PROJECT_ROOT / "benchmark.py").exists())
        self.assertTrue((PROJECT_ROOT / "scripts" / "benchmark.py").is_file())
        self.assertTrue((PROJECT_ROOT / "scripts" / "download_datasets.py").is_file())
        self.assertFalse((PROJECT_ROOT / "scripts" / "preflight.py").exists())
        self.assertFalse((PROJECT_ROOT / "referencces").exists())


if __name__ == "__main__":
    unittest.main()
