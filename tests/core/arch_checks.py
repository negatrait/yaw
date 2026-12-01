"""AST-enforced architecture containment and zero-cross-domain import boundary tests."""

import ast
import fnmatch
import io
import re
import tokenize
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
YAW_DIR = PROJECT_ROOT / "yaw"
DOCS_DIR = PROJECT_ROOT / "docs"
RULES_DIR = PROJECT_ROOT / ".agents" / "rules"
AGENTS_DIR = PROJECT_ROOT / ".agents" / "agents"
SKILLS_DIR = PROJECT_ROOT / ".agents" / "skills"

_VALID_SUBAGENT_TOOLS = frozenset(
    {
        "send_message",
        "read_file",
        "search_web",
        "schedule",
        "run_command",
        "manage_task",
        "write_file",
        "edit_file",
    }
)
_CANONICAL_DOCS_INVENTORY = frozenset(
    {
        "architecture.md",
        "benchmarks.md",
        "mcp-and-wiki.md",
        "retrieval-math.md",
        "roadmap.md",
    }
)
_MD_LINK_RE = re.compile(r"(?<!!)\[[^\]]+\]\(([^)]+)\)")
_BACKTICKED_LINK_RE = re.compile(r"`\[[^\]]+\]\(([^)]+)\)`")
_WIKI_LINK_RE = re.compile(r"\[\[[^\]]+\]\]")
_HEADING_RE = re.compile(r"^#{1,6}\s+(.+?)\s*#*\s*$")
_HTML_ANCHOR_RE = re.compile(r"<a\s+(?:id|name)=[\"']([^\"']+)[\"']", re.IGNORECASE)
_LINE_FRAG_RE = re.compile(r"^L(\d+)(?:-L(\d+))?$")
_SUPPRESSION_COMMENT_RE = re.compile(r"#\s*(?:(?:ruff|flake8):\s*)?noqa\b|\bC901\b", re.IGNORECASE)

_ALLOWED_DOMAIN_IMPORTS: dict[str, frozenset[str]] = {
    "yaw.core": frozenset({"yaw.core"}),
    "yaw.datasets": frozenset({"yaw.datasets", "yaw.core"}),
    "yaw.retrieval": frozenset({"yaw.retrieval", "yaw.core"}),
    "yaw.pipeline": frozenset({"yaw.pipeline", "yaw.core", "yaw.retrieval"}),
    "yaw.wiki": frozenset({"yaw.wiki", "yaw.core", "yaw.retrieval"}),
    "yaw.runtime": frozenset({"yaw.runtime", "yaw.core", "yaw.retrieval", "yaw.pipeline", "yaw.wiki"}),
    "yaw.qa": frozenset({"yaw.qa", "yaw.core", "yaw.retrieval", "yaw.wiki", "yaw.runtime"}),
    "yaw.mcp_server": frozenset({"yaw.mcp_server", "yaw.core", "yaw.qa", "yaw.runtime"}),
    "yaw.optimize": frozenset(
        {"yaw.optimize", "yaw.core", "yaw.datasets", "yaw.qa", "yaw.retrieval", "yaw.runtime", "yaw.wiki"}
    ),
    "yaw.cli": frozenset({"yaw.cli", "yaw.core", "yaw.mcp_server", "yaw.optimize", "yaw.runtime", "yaw.wiki"}),
    "yaw.__main__": frozenset({"yaw.__main__", "yaw.cli"}),
}


def _parse_yaml_frontmatter(md_path: Path) -> tuple[dict[str, object], str]:
    """Parse YAML frontmatter delimited by --- at the top of a Markdown file."""
    text = md_path.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        raise AssertionError(f"{md_path.relative_to(PROJECT_ROOT)} is missing opening YAML frontmatter '---'")
    end_idx = text.find("\n---\n", 4)
    if end_idx == -1:
        raise AssertionError(f"{md_path.relative_to(PROJECT_ROOT)} is missing closing YAML frontmatter '---'")
    raw_yaml = text[4:end_idx]
    body = text[end_idx + 5 :]
    loaded: object = yaml.safe_load(raw_yaml)
    if not isinstance(loaded, dict):
        raise AssertionError(f"{md_path.relative_to(PROJECT_ROOT)} frontmatter did not parse to a mapping")
    meta: dict[str, object] = {}
    for key, value in loaded.items():
        if not isinstance(key, str):
            raise AssertionError(f"{md_path.relative_to(PROJECT_ROOT)} frontmatter key {key!r} is not a string")
        meta[key] = value
    return meta, body


def _strip_fenced_lines(markdown_text: str) -> list[str]:
    """Return lines outside fenced code blocks."""
    lines: list[str] = []
    in_fence = False
    for line in markdown_text.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
            continue
        if not in_fence:
            lines.append(line)
    return lines


def _strip_fenced_code_blocks(markdown_text: str) -> str:
    """Remove fenced code blocks and mask inline code spans before scanning prose links."""
    return "\n".join(re.sub(r"`[^`]*`", "CODE", line) for line in _strip_fenced_lines(markdown_text))


def _collect_anchors_and_line_count(target: Path) -> tuple[set[str], int]:
    """Collect GitHub-style heading slugs, HTML anchor IDs, and line count for a local target file."""
    raw_text = target.read_text(encoding="utf-8")
    total_lines = len(raw_text.splitlines())
    if target.suffix.lower() != ".md":
        return set(), total_lines

    anchors: set[str] = set()
    heading_counts: dict[str, int] = {}
    for line in _strip_fenced_lines(raw_text):
        for anchor_match in _HTML_ANCHOR_RE.finditer(line):
            anchors.add(anchor_match.group(1).lower())
        heading_match = _HEADING_RE.match(line)
        if not heading_match:
            continue
        heading = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", heading_match.group(1))
        heading = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", heading).replace("`", "")
        base = "".join(ch for ch in heading.lower() if ch.isalnum() or ch in (" ", "-", "_")).replace(" ", "-")
        idx = heading_counts.get(base, 0)
        heading_counts[base] = idx + 1
        anchors.add(base if idx == 0 else f"{base}-{idx}")
    return anchors, total_lines


def _parse_opening_relation_table(doc_file: Path) -> dict[str, str]:
    """Parse the opening '| Relation | Links |' navigation table before any '##' section."""
    lines = doc_file.read_text(encoding="utf-8").splitlines()
    table_start: int | None = None
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("## "):
            break
        if re.match(r"^\|\s*Relation\s*\|\s*Links\s*\|$", stripped):
            table_start = idx
            break
    if table_start is None:
        return {}

    rows: dict[str, str] = {}
    for line in lines[table_start + 1 :]:
        stripped = line.strip()
        if not stripped.startswith("|"):
            break
        if re.match(r"^\|\s*:?-{3,}:?\s*\|\s*:?-{3,}:?\s*\|$", stripped):
            continue
        parts = [part.strip() for part in stripped.strip("|").split("|")]
        if len(parts) >= 2:
            rows[parts[0]] = " | ".join(parts[1:])
    return rows


def _resolve_relative_module(pkg_parts: list[str], level: int, module: str | None) -> str:
    drop = level - 1
    base_parts = [] if drop > len(pkg_parts) else pkg_parts[: len(pkg_parts) - drop]
    mod = ".".join(base_parts)
    if module is None:
        return mod
    return f"{mod}.{module}" if mod else module


def _extract_public_api_dict(tree: ast.Module) -> ast.Dict | None:
    for stmt in tree.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.target.id == "_PUBLIC_API":
            if isinstance(stmt.value, ast.Dict):
                return stmt.value
        elif (
            isinstance(stmt, ast.Assign)
            and isinstance(stmt.value, ast.Dict)
            and any(isinstance(t, ast.Name) and t.id == "_PUBLIC_API" for t in stmt.targets)
        ):
            return stmt.value
    return None


def _collect_import_call_names(tree: ast.AST) -> tuple[set[str], set[str], set[str], set[str]]:
    importlib_mods = {"importlib"}
    import_module_fns: set[str] = set()
    builtin_import_fns = {"__import__"}
    builtins_mods = {"builtins"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                if alias.name == "importlib":
                    importlib_mods.add(bound)
                elif alias.name == "builtins":
                    builtins_mods.add(bound)
        elif isinstance(node, ast.ImportFrom) and node.module in {"importlib", "builtins"}:
            target_set = import_module_fns if node.module == "importlib" else builtin_import_fns
            expected_name = "import_module" if node.module == "importlib" else "__import__"
            for alias in node.names:
                if alias.name == expected_name:
                    target_set.add(alias.asname or alias.name)
    return importlib_mods, import_module_fns, builtin_import_fns, builtins_mods


def _is_dynamic_import_call(
    node: ast.Call,
    importlib_mods: set[str],
    import_module_fns: set[str],
    builtin_import_fns: set[str],
    builtins_mods: set[str],
) -> bool:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id in import_module_fns or func.id in builtin_import_fns
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        is_importlib = func.attr == "import_module" and func.value.id in importlib_mods
        is_builtin = func.attr == "__import__" and func.value.id in builtins_mods
        return is_importlib or is_builtin
    return False


def _call_arg_or_kw(call: ast.Call, pos: int, kw_name: str) -> ast.expr | None:
    if len(call.args) > pos:
        return call.args[pos]
    return next((kw.value for kw in call.keywords if kw.arg == kw_name), None)


def _resolve_abs_dynamic_targets(raw_mod: str, call: ast.Call) -> list[str]:
    targets = [raw_mod]
    fromlist_arg = _call_arg_or_kw(call, 3, "fromlist")
    if isinstance(fromlist_arg, ast.List | ast.Tuple):
        targets.extend(
            f"{raw_mod}.{item.value}"
            for item in fromlist_arg.elts
            if isinstance(item, ast.Constant) and isinstance(item.value, str) and item.value != "*"
        )
    return targets


def _resolve_dynamic_package_parts(
    pkg_arg: ast.expr | None,
    mod_parts: list[str],
    pkg_parts: list[str],
    is_init: bool,
) -> list[str] | None:
    if isinstance(pkg_arg, ast.Constant) and isinstance(pkg_arg.value, str):
        return pkg_arg.value.split(".")
    if isinstance(pkg_arg, ast.Name) and pkg_arg.id == "__package__":
        return pkg_parts
    if isinstance(pkg_arg, ast.Name) and pkg_arg.id == "__name__":
        return pkg_parts if is_init else mod_parts
    return None


def _resolve_dynamic_call_targets(
    call: ast.Call,
    mod_parts: list[str],
    pkg_parts: list[str],
    is_init: bool,
) -> list[str] | None:
    arg0 = _call_arg_or_kw(call, 0, "name")
    if not isinstance(arg0, ast.Constant) or not isinstance(arg0.value, str):
        return None
    raw_mod = arg0.value
    if not raw_mod.startswith("."):
        return _resolve_abs_dynamic_targets(raw_mod, call)
    pkg_arg = _call_arg_or_kw(call, 1, "package")
    base_parts = _resolve_dynamic_package_parts(pkg_arg, mod_parts, pkg_parts, is_init)
    if base_parts is None:
        return None
    level = len(raw_mod) - len(raw_mod.lstrip("."))
    suffix = raw_mod.lstrip(".") or None
    return [_resolve_relative_module(base_parts, level, suffix)]


def _public_api_getattr_call_ids(tree: ast.Module) -> set[int]:
    if _extract_public_api_dict(tree) is None:
        return set()
    allowed_ids: set[int] = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == "__getattr__":
            for node in ast.walk(stmt):
                if isinstance(node, ast.Call):
                    allowed_ids.add(id(node))
    return allowed_ids


def _file_module_context(file_path: Path) -> tuple[list[str], list[str], bool]:
    is_init = file_path.name == "__init__.py"
    if not file_path.is_relative_to(PROJECT_ROOT):
        return [], [], is_init
    rel_parts = list(file_path.relative_to(PROJECT_ROOT).with_suffix("").parts)
    pkg_parts = rel_parts[:-1]
    mod_parts = pkg_parts if is_init else rel_parts
    return mod_parts, pkg_parts, is_init


def _parse_static_node_imports(
    node: ast.AST,
    mod_parts: list[str],
    pkg_parts: list[str],
    is_init: bool,
    call_names: tuple[set[str], set[str], set[str], set[str]],
) -> list[tuple[int, str]]:
    if isinstance(node, ast.Import):
        return [(node.lineno, alias.name) for alias in node.names]
    if isinstance(node, ast.ImportFrom):
        if node.level > 0:
            return [(node.lineno, _resolve_relative_module(pkg_parts, node.level, node.module))]
        return [(node.lineno, node.module)] if node.module is not None else []
    if isinstance(node, ast.Call) and _is_dynamic_import_call(node, *call_names):
        targets = _resolve_dynamic_call_targets(node, mod_parts, pkg_parts, is_init)
        if targets is not None:
            return [(node.lineno, target) for target in targets]
    return []


def parse_module_imports(file_path: Path) -> list[tuple[int, str]]:
    """Parse static and string-literal dynamic imports in a Python file as (lineno, imported_module)."""
    source = file_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(file_path))
    mod_parts, pkg_parts, is_init = _file_module_context(file_path)
    call_names = _collect_import_call_names(tree)
    imports: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        imports.extend(_parse_static_node_imports(node, mod_parts, pkg_parts, is_init, call_names))

    if is_init and (public_api := _extract_public_api_dict(tree)) is not None:
        for val in public_api.values:
            if isinstance(val, ast.Constant) and isinstance(val.value, str):
                raw_mod = val.value
                if raw_mod.startswith("."):
                    level = len(raw_mod) - len(raw_mod.lstrip("."))
                    resolved = _resolve_relative_module(pkg_parts, level, raw_mod.lstrip(".") or None)
                    imports.append((val.lineno, resolved))
                else:
                    imports.append((val.lineno, raw_mod))
    return imports


def find_unresolvable_dynamic_imports(
    file_path: Path, *, allow_public_api_getattr: bool = False
) -> list[tuple[int, str]]:
    """Detect dynamic importlib.import_module/import_module/__import__ calls that cannot be resolved statically."""
    source = file_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(file_path))
    mod_parts, pkg_parts, is_init = _file_module_context(file_path)
    call_names = _collect_import_call_names(tree)
    allowed_getattr_ids = _public_api_getattr_call_ids(tree) if allow_public_api_getattr and is_init else set()
    violations: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _is_dynamic_import_call(node, *call_names):
            if id(node) in allowed_getattr_ids:
                continue
            if _resolve_dynamic_call_targets(node, mod_parts, pkg_parts, is_init) is None:
                violations.append((node.lineno, ast.unparse(node)))
    return violations


def find_suppression_comments(source: str) -> list[tuple[int, str]]:
    """Return (lineno, comment) for # noqa, # ruff: noqa, or C901 suppression comments outside string literals."""
    return [
        (tok.start[0], tok.string)
        for tok in tokenize.generate_tokens(io.StringIO(source).readline)
        if tok.type == tokenize.COMMENT and _SUPPRESSION_COMMENT_RE.search(tok.string)
    ]


def get_canonical_package(module_path: Path) -> str:
    """Return the dotted canonical domain/package name for a Python file inside yaw/."""
    rel = module_path.relative_to(PROJECT_ROOT)
    parts = list(rel.with_suffix("").parts)
    if parts == ["yaw", "__init__"]:
        return "yaw"
    if len(parts) == 2:
        return ".".join(parts)
    return ".".join(parts[:-1])


def _yaw_domain(dotted_name: str) -> str:
    parts = dotted_name.split(".")
    return ".".join(parts[:2]) if len(parts) >= 2 else dotted_name


def is_allowed_internal_import(importer_pkg: str, imported_mod: str) -> bool:
    """Validate monotonic L0-L7 layer DAG containment and downward intra-package imports."""
    if imported_mod != "yaw" and not imported_mod.startswith("yaw."):
        return True
    if imported_mod == "yaw":
        return importer_pkg == "yaw"

    importer_domain = _yaw_domain(importer_pkg)
    imported_domain = _yaw_domain(imported_mod)
    allowed_domains = _ALLOWED_DOMAIN_IMPORTS.get(importer_domain)
    if allowed_domains is None:
        if imported_domain == "yaw.core":
            return True
        return imported_domain == importer_domain and (
            imported_mod == importer_pkg or imported_mod.startswith(f"{importer_pkg}.")
        )

    if imported_domain not in allowed_domains:
        return False
    if imported_domain == "yaw.retrieval" and importer_domain != "yaw.retrieval":
        return imported_mod == "yaw.retrieval"
    if imported_domain == importer_domain:
        return imported_mod == importer_pkg or imported_mod.startswith(f"{importer_pkg}.")
    return True


def is_leaf_package(package_dir: Path) -> bool:
    """Return True if package_dir contains no subdirectories with an __init__.py file."""
    return all(not (child.is_dir() and (child / "__init__.py").exists()) for child in package_dir.iterdir())


def _resolve_graph_target(name: str, module_map: dict[str, Path]) -> str | None:
    cand: str | None = name
    while cand is not None and cand not in module_map:
        cand = cand.rsplit(".", 1)[0] if "." in cand else None
    return cand


def _module_internal_edges(mod: str, file_path: Path, module_map: dict[str, Path]) -> set[str]:
    edges: set[str] = set()
    for _, imported_mod in parse_module_imports(file_path):
        if imported_mod == "yaw" or imported_mod.startswith("yaw."):
            cand = _resolve_graph_target(imported_mod, module_map)
            if cand is not None and cand != mod:
                edges.add(cand)

    _, pkg_parts, _ = _file_module_context(file_path)
    tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            full = (
                _resolve_relative_module(pkg_parts, node.level, node.module) if node.level > 0 else (node.module or "")
            )
            if full == "yaw" or full.startswith("yaw."):
                for alias in node.names:
                    alias_full = f"{full}.{alias.name}"
                    if alias_full in module_map and alias_full != mod:
                        edges.add(alias_full)
    return edges


def build_internal_import_graph() -> dict[str, set[str]]:
    """Build the directed module-level import graph for all Python modules in yaw/."""
    module_map: dict[str, Path] = {}
    for p in YAW_DIR.rglob("*.py"):
        rel = p.relative_to(PROJECT_ROOT).with_suffix("")
        parts = list(rel.parts)
        mod_name = ".".join(parts[:-1]) if parts[-1] == "__init__" else ".".join(parts)
        module_map[mod_name] = p
    return {mod: _module_internal_edges(mod, file_path, module_map) for mod, file_path in module_map.items()}


def find_import_cycles(graph: dict[str, set[str]]) -> list[list[str]]:
    """Detect cycles in a directed graph using DFS back-edge detection. Returns all detected cycle paths."""
    visited: dict[str, int] = {}  # 0: unvisited, 1: visiting (recursion stack), 2: visited
    cycles: list[list[str]] = []

    def dfs(node: str, path: list[str]) -> None:
        visited[node] = 1
        path.append(node)
        for neighbor in sorted(graph.get(node, set())):
            if visited.get(neighbor, 0) == 1:
                idx = path.index(neighbor)
                cycles.append(path[idx:] + [neighbor])
            elif visited.get(neighbor, 0) == 0:
                dfs(neighbor, path)
        path.pop()
        visited[node] = 2

    for node in sorted(graph):
        if visited.get(node, 0) == 0:
            dfs(node, [])

    return cycles


def _validate_yaw_vocabulary_and_bases(py_files: list[Path]) -> list[str]:
    legacy_terms_re = re.compile(
        r"manifold|hmm|hipporag|DatabaseSink|ReflectionLM|YawQA|"
        r"DSPyEmbeddingAdapter|RLMInstructionProposer|YawProgram|YawGBNFAdapter",
        re.IGNORECASE,
    )
    forbidden_bases = {"Module", "BaseLM", "Adapter", "dspy.Module", "dspy.BaseLM", "dspy.Adapter"}
    violations: list[str] = []
    for py_file in py_files:
        rel = py_file.relative_to(PROJECT_ROOT)
        text = py_file.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if m := legacy_terms_re.search(line):
                violations.append(f"{rel}:{lineno} contains forbidden legacy symbol/term {m.group(0)!r}")
        tree = ast.parse(text, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for base in node.bases:
                    base_txt = ast.unparse(base)
                    if base_txt in forbidden_bases or base_txt.endswith((".Module", ".BaseLM", ".Adapter")):
                        violations.append(f"{rel}:{node.lineno}: class {node.name} must not subclass {base_txt}")
    return violations


@dataclass(frozen=True, slots=True)
class _Rule12Spec:
    allowed_top: set[str]
    allowed_yaw: set[str]
    forbidden: set[str]
    allowed_exact: frozenset[str] = frozenset()
    forbidden_prefixes: tuple[str, ...] = ()


def _validate_import_boundary(
    mod_path: Path,
    allowed_top: set[str],
    allowed_yaw: set[str],
    forbidden: set[str],
    *,
    allowed_exact: frozenset[str] = frozenset(),
    forbidden_prefixes: tuple[str, ...] = (),
    allow_public_api_getattr: bool = False,
) -> list[str]:
    rel = mod_path.relative_to(PROJECT_ROOT).as_posix() if mod_path.is_relative_to(PROJECT_ROOT) else mod_path.name
    violations = [
        f"{rel}:{lineno}: unresolvable dynamic import '{call_txt}'"
        for lineno, call_txt in find_unresolvable_dynamic_imports(
            mod_path, allow_public_api_getattr=allow_public_api_getattr
        )
    ]
    for lineno, mod in parse_module_imports(mod_path):
        top = mod.split(".")[0]
        if mod in allowed_exact and top != "yaw":
            continue
        if any(mod == pfx or mod.startswith(f"{pfx}.") for pfx in forbidden_prefixes):
            violations.append(f"{rel}:{lineno} explicitly forbidden import '{mod}'")
        if top not in allowed_top:
            violations.append(f"{rel}:{lineno} imports forbidden package '{mod}'")
        if top in forbidden:
            violations.append(f"{rel}:{lineno} explicitly forbidden import '{mod}'")
        if top == "yaw" and not any(mod == a or mod.startswith(f"{a}.") for a in allowed_yaw):
            violations.append(f"{rel}:{lineno} violates DAG by importing '{mod}' (allowed: {sorted(allowed_yaw)})")
    return violations


def _validate_cli_lazy_imports(cli_files: list[Path]) -> list[str]:
    violations: list[str] = []
    lazy_prefixes = ("yaw.optimize", "yaw.datasets")
    for cli_file in cli_files:
        rel = cli_file.relative_to(PROJECT_ROOT)
        mod_parts, pkg_parts, is_init = _file_module_context(cli_file)
        tree = ast.parse(cli_file.read_text(encoding="utf-8"), filename=str(cli_file))
        call_names = _collect_import_call_names(tree)
        for stmt in tree.body:
            if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                continue
            for node in ast.walk(stmt):
                for lineno, mod in _parse_static_node_imports(node, mod_parts, pkg_parts, is_init, call_names):
                    if mod.startswith(lazy_prefixes):
                        violations.append(f"{rel}:{lineno} must lazy-import {mod}")
    return violations


def _build_rule12_specs(
    stdlib: set[str],
) -> tuple[dict[str, _Rule12Spec], dict[str, _Rule12Spec]]:
    http_mods = {"httpx", "httpx2", "openai", "urllib", "http", "socket", "requests"}
    yaw_rules: dict[str, _Rule12Spec] = {
        "core": _Rule12Spec(stdlib | {"yaw"}, {"yaw.core"}, {"scripts"}),
        "datasets": _Rule12Spec(
            stdlib | {"filelock", "numpy", "yaw"},
            {"yaw.core", "yaw.datasets"},
            {"dspy", "cocoindex", "sqlite3", "scripts"} | http_mods,
        ),
        "retrieval": _Rule12Spec(
            stdlib | {"numpy", "rabitqlib", "scipy", "sqlite3", "yaw"},
            {"yaw.core", "yaw.retrieval"},
            {"dspy", "cocoindex", "yaml", "markdown_it", "scripts"} | http_mods,
            # Narrow L1 carve-out: pure Rust BLAKE2b string hashing with zero Tokio/Env/App state.
            allowed_exact=frozenset({"cocoindex.connectorkits.fingerprint"}),
        ),
        "pipeline": _Rule12Spec(
            stdlib | {"cocoindex", "dspy", "numpy", "openai", "sqlite3", "yaw"},
            {"yaw.core", "yaw.retrieval", "yaw.pipeline"},
            {"yaml", "markdown_it", "scripts"},
            forbidden_prefixes=("cocoindex._internal",),
        ),
        "wiki": _Rule12Spec(
            stdlib | {"dspy", "numpy", "sqlite3", "yaml", "yaw"},
            {"yaw.core", "yaw.retrieval", "yaw.wiki"},
            {"cocoindex", "fastmcp", "starlette", "uvicorn", "markdown_it", "scripts"} | http_mods,
        ),
        "runtime": _Rule12Spec(
            stdlib | {"dspy", "filelock", "numpy", "sqlite3", "yaw"},
            {"yaw.core", "yaw.pipeline", "yaw.retrieval", "yaw.wiki", "yaw.runtime"},
            {"cocoindex", "fastmcp", "starlette", "uvicorn", "scripts"},
        ),
        "qa": _Rule12Spec(
            stdlib | {"dspy", "yaw"},
            {"yaw.core", "yaw.retrieval", "yaw.wiki", "yaw.runtime", "yaw.qa"},
            {"cocoindex", "numpy", "sqlite3", "scripts"} | http_mods,
        ),
        "mcp_server": _Rule12Spec(
            stdlib | {"fastmcp", "pydantic", "starlette", "uvicorn", "yaw"},
            {"yaw.core", "yaw.qa", "yaw.runtime", "yaw.mcp_server"},
            {"cocoindex", "dspy", "numpy", "sqlite3", "scripts"},
        ),
        "optimize": _Rule12Spec(
            stdlib | {"dspy", "filelock", "numpy", "sqlite3", "yaw"},
            {"yaw.core", "yaw.datasets", "yaw.qa", "yaw.retrieval", "yaw.runtime", "yaw.wiki", "yaw.optimize"},
            {"scripts"},
        ),
        "cli": _Rule12Spec(
            stdlib | {"filelock", "yaw"},
            {"yaw.core", "yaw.wiki", "yaw.runtime", "yaw.mcp_server", "yaw.optimize", "yaw.cli"},
            {"dspy", "sqlite3", "cocoindex", "fastmcp", "starlette", "uvicorn", "numpy", "scripts"},
        ),
        "__main__": _Rule12Spec(stdlib | {"yaw"}, {"yaw.cli"}, {"scripts"}),
    }
    script_rules: dict[str, _Rule12Spec] = {
        "watchdog.py": _Rule12Spec(
            stdlib | {"filelock", "matplotlib", "psutil", "sqlite3", "yaw"},
            {"yaw.core", "yaw.retrieval"},
            {"cocoindex", "fastmcp", "dspy"},
        ),
        "evaluation.py": _Rule12Spec(stdlib | {"numpy", "yaw"}, {"yaw"}, {"cocoindex", "fastmcp"}),
        "download_datasets.py": _Rule12Spec(stdlib | {"yaw"}, {"yaw"}, {"cocoindex", "fastmcp"}),
        "benchmark.py": _Rule12Spec(stdlib | {"dspy", "numpy", "scripts", "yaw"}, {"yaw"}, {"cocoindex", "fastmcp"}),
    }
    return yaw_rules, script_rules


def _is_self_cls_super(val_node: ast.AST) -> bool:
    if isinstance(val_node, ast.Name) and val_node.id in {"self", "cls"}:
        return True
    return bool(isinstance(val_node, ast.Call) and isinstance(val_node.func, ast.Name) and val_node.func.id == "super")


_DYNAMIC_ATTR_BUILTINS = frozenset({"getattr", "setattr", "hasattr", "delattr"})


def _dynamic_private_attr(node: ast.Call) -> tuple[ast.expr, str] | None:
    if not (isinstance(node.func, ast.Name) and node.func.id in _DYNAMIC_ATTR_BUILTINS and len(node.args) >= 2):
        return None
    name_arg = node.args[1]
    if isinstance(name_arg, ast.Constant) and isinstance(name_arg.value, str):
        return node.args[0], name_arg.value
    return None


def _find_private_attr_violations(py_files: Sequence[Path]) -> tuple[list[str], list[str]]:
    violations: list[str] = []
    provider_violations: list[str] = []
    for py_file in py_files:
        rel = py_file.relative_to(PROJECT_ROOT) if py_file.is_relative_to(PROJECT_ROOT) else py_file.name
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                target_obj, attr_name = node.value, node.attr
            elif isinstance(node, ast.Call) and (dyn := _dynamic_private_attr(node)) is not None:
                target_obj, attr_name = dyn
            else:
                continue
            if attr_name.startswith("_") and not attr_name.startswith("__") and not _is_self_cls_super(target_obj):
                if isinstance(target_obj, ast.Name) and target_obj.id == "os" and attr_name == "_exit":
                    continue
                violations.append(f"{rel}:{node.lineno}: cross-object access of private attribute '{attr_name}'")
            if attr_name == "_provider":
                provider_violations.append(f"{rel}:{node.lineno}: access of ._provider attribute is forbidden")
    return violations, provider_violations


def _posix_full_match(path_str: str, pattern: str) -> bool:
    p_parts = path_str.split("/")
    g_parts = pattern.split("/")

    def _match(pi: int, gi: int) -> bool:
        if gi == len(g_parts):
            return pi == len(p_parts)
        g = g_parts[gi]
        if g == "**":
            return _match(pi, gi + 1) or (pi < len(p_parts) and _match(pi + 1, gi))
        return pi < len(p_parts) and fnmatch.fnmatchcase(p_parts[pi], g) and _match(pi + 1, gi + 1)

    return _match(0, 0)
