"""Dataset registry, content-addressed v2 Markdown bundles, and manifest validation."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from yaw.core import render_document_text, write_text_atomic

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CATALOG: dict[str, Any] = json.loads((Path(__file__).resolve().parent.parent / "baselines.json").read_bytes())
_DATASET_SPECS: dict[str, dict[str, Any]] = _CATALOG["datasets"]

BASELINES: dict[str, dict[str, Any]] = _CATALOG["baselines"]
PINNED_COMMIT: str = str(_CATALOG["pinned_commit"])
HF_BASE_URL: str = str(_CATALOG["hf_base_url"])
UPSTREAM_DATASET_BASE_URL: str = str(_CATALOG["upstream_dataset_base_url"])
DATASETS: tuple[str, ...] = tuple(_DATASET_SPECS)
DEFAULT_PARITY_DATASETS: tuple[str, ...] = tuple(k for k, v in _DATASET_SPECS.items() if v.get("default_parity"))
TIER2_CORPORA: frozenset[str] = frozenset(k for k, v in _DATASET_SPECS.items() if v.get("tier2"))
QA_ONLY_DATASETS: frozenset[str] = frozenset(k for k, v in _DATASET_SPECS.items() if v.get("qa_only"))
DATASET_REGISTRY: dict[str, tuple[str, str]] = {
    k: (v["questions_file"], v["corpus_file"]) for k, v in _DATASET_SPECS.items()
}
DATASET_SOURCE_FIELDS: dict[str, dict[str, Any]] = {k: v["source_fields"] for k, v in _DATASET_SPECS.items()}

_CATEGORY_KEY_MAP: dict[str, str] = {
    re.sub(r"[^a-z0-9]+", " ", key.lower()).strip(): key
    for spec in _DATASET_SPECS.values()
    for key in spec.get("category_quotas", {})
}
_WIN_RESERVED_NAMES: frozenset[str] = frozenset({"CON", "PRN", "AUX", "NUL"})
_SAFE_DOC_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _bundle_lock(root: Path) -> Any:
    from filelock import FileLock

    return FileLock(str(root / "bundle.lock"))


def dataset_spec(name: str | Path | None) -> dict[str, Any]:
    """Return the catalog specification mapping for a dataset name or file path."""
    if name is None or not bool(name):
        return {}
    raw = str(name).strip()
    if not raw:
        return {}
    lowered, stem, file_name = raw.lower(), Path(raw).stem.strip().lower(), Path(raw).name.strip().lower()
    if lowered in _DATASET_SPECS or stem in _DATASET_SPECS:
        return _DATASET_SPECS.get(lowered) or _DATASET_SPECS[stem]
    for key, spec in _DATASET_SPECS.items():
        if file_name in (
            str(spec.get("questions_file", "")).lower(),
            str(spec.get("corpus_file", "")).lower(),
        ) or stem.startswith(key):
            return spec
    return {}


def normalize_category_key(raw: str) -> str:
    """Normalize a raw question_type/category string to canonical Title Case quota keys."""
    cleaned = re.sub(r"[^a-z0-9]+", " ", raw.strip().lower()).strip()
    return _CATEGORY_KEY_MAP.get(cleaned) or cleaned.title()


def allow_upstream_github_fallback(name: str | Path | None) -> bool:
    """Return whether raw dataset downloads may fall back to upstream GitHub URLs."""
    return bool(dataset_spec(name).get("allow_upstream_github_fallback", True))


def document_filename(doc_id: str) -> str:
    """Return a safe `.md` filename inside `documents/` for `doc_id`."""
    stem = doc_id.split(".", 1)[0].upper()
    is_reserved = stem in _WIN_RESERVED_NAMES or (
        len(stem) == 4 and stem[:3] in ("COM", "LPT") and "1" <= stem[3] <= "9"
    )
    if _SAFE_DOC_ID_RE.match(doc_id) and doc_id not in (".", "..") and len(doc_id) <= 128 and not is_reserved:
        return f"{doc_id}.md"
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", doc_id).strip("._") or "doc"
    return f"{sanitized[:80]}_{hashlib.sha256(doc_id.encode('utf-8')).hexdigest()[:12]}.md"


def document_shard_path(doc_id: str, *, sharded: bool = False) -> str:
    """Return relative bundle path inside `documents/`, optionally 2-char SHA-256 sharded."""
    filename = document_filename(doc_id)
    if not sharded:
        return f"documents/{filename}"
    shard = hashlib.sha256(doc_id.encode("utf-8")).hexdigest()[:2]
    return f"documents/{shard}/{filename}"


def render_document_markdown(title: str, body: str) -> str:
    """Render `(title, body)` as UTF-8 Markdown with an H1 heading when distinct."""
    clean_title = title.replace("\r\n", "\n").replace("\r", "\n").strip()
    norm_body = body.replace("\r\n", "\n").replace("\r", "\n")
    if "\n" not in norm_body and norm_body.count("\\n") >= 2:
        norm_body = norm_body.replace("\\r\\n", "\n").replace("\\n", "\n")
    if clean_title and norm_body != clean_title and not norm_body.startswith((f"{clean_title}\n", "# ")):
        rendered = f"# {clean_title}\n\n{norm_body}"
    else:
        rendered = norm_body
    return f"{rendered}\n" if rendered and not rendered.endswith("\n") else rendered


def _strip_markdown_h1(md_text: str, title: str) -> str:
    """Strip at most one trailing newline and synthetic `# {title}` H1 prefix."""
    text = md_text[:-1] if md_text.endswith("\n") else md_text
    clean_title = title.strip()
    if clean_title:
        prefix = f"# {clean_title}\n\n"
        if text.startswith(prefix):
            return text[len(prefix) :]
    return text


@dataclass(frozen=True, slots=True)
class DatasetDocument:
    """One immutable dataset corpus document entry recorded in manifest.json."""

    document_id: str
    path: str
    content_hash: str
    title: str = ""


@dataclass(frozen=True, slots=True)
class DatasetBundle:
    """Validated content-addressed dataset bundle anchored at `root`."""

    dataset: str
    root: Path
    documents: tuple[DatasetDocument, ...]
    title_key: str = "title"
    body_key: str = "text"
    id_key: str | None = "idx"

    @property
    def documents_root(self) -> Path:
        return self.root / "documents"

    @property
    def evaluation_path(self) -> Path:
        return self.root / "evaluation" / "questions.json"

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.json"

    def _doc_row(self, doc: DatasetDocument) -> dict[str, Any]:
        md = (self.root / doc.path).read_text(encoding="utf-8")
        row = {self.title_key: doc.title, self.body_key: _strip_markdown_h1(md, doc.title), "idx": doc.document_id}
        if self.id_key is not None and bool(self.id_key) and self.id_key != "idx":
            row[self.id_key] = doc.document_id
        return row

    def read_documents(self) -> list[dict[str, Any]]:
        """Return all prepared corpus document dicts."""
        with _bundle_lock(self.root):
            return [self._doc_row(doc) for doc in self.documents]

    def read_questions(self) -> list[dict[str, Any]]:
        """Read evaluation questions directly without scanning corpus `.md` files."""
        with _bundle_lock(self.root):
            return json.loads(self.evaluation_path.read_bytes())

    def read_docs_by_ids(self, doc_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        """Read only the requested document rows directly from their manifest paths."""
        if not doc_ids:
            return {}
        by_id = {doc.document_id: doc for doc in self.documents}
        with _bundle_lock(self.root):
            return {did: self._doc_row(by_id[did]) for did in dict.fromkeys(map(str, doc_ids)) if did in by_id}

    def corpus_texts_by_ids(self, doc_ids: Sequence[str]) -> dict[str, str]:
        """Return `{doc_id: document_text(row, title_key, body_key)}` for requested IDs."""
        return {d: document_text(r, self.title_key, self.body_key) for d, r in self.read_docs_by_ids(doc_ids).items()}

    def read_inputs(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Return `(evaluation_questions, corpus_documents)`."""
        with _bundle_lock(self.root):
            return json.loads(self.evaluation_path.read_bytes()), [self._doc_row(doc) for doc in self.documents]

    def corpus_by_id(self) -> dict[str, str]:
        """Return `{document_id: markdown_text}` across the bundle."""
        with _bundle_lock(self.root):
            return {d.document_id: (self.root / d.path).read_text("utf-8").rstrip("\n") for d in self.documents}


def document_text(row: Mapping[str, Any], title_key: str = "title", body_key: str = "text") -> str:
    """Render `(title, body)` text from one corpus row using strict string validation."""
    title, body = row[title_key], row[body_key]
    if not isinstance(title, str) or not isinstance(body, str):
        raise ValueError(f"Document fields {title_key!r}/{body_key!r} must be strings")
    return render_document_text(title, body)


def document_identity(
    row: Mapping[str, Any],
    *,
    id_key: str | None = "idx",
    title_key: str = "title",
    body_key: str = "text",
) -> str:
    """Return deterministic document identity from `id_key` or SHA-256[:16] of Markdown."""
    if id_key is not None and bool(id_key) and row.get(id_key) is not None:
        return str(row[id_key])
    if row.get("idx") is not None:
        return str(row["idx"])
    md = render_document_markdown(str(row.get(title_key, "")), str(row.get(body_key, "")))
    return hashlib.sha256(md.encode("utf-8")).hexdigest()[:16]


def _write_if_changed(path: Path, text: str, data: bytes) -> None:
    try:
        if path.read_bytes() == data:
            return
    except FileNotFoundError:
        pass
    write_text_atomic(path, text, newline="")


def _stream_bundle_documents(
    root: Path,
    documents: Iterable[Mapping[str, Any]],
    source_label: str,
    id_key: str | None,
    title_key: str,
    body_key: str,
    sharded: bool,
) -> tuple[list[DatasetDocument], str]:
    seen_docs: dict[str, DatasetDocument] = {}
    seen_lower_paths: dict[str, str] = {}
    created_dirs: set[Path] = set()
    stream_hash = hashlib.sha256()
    for index, row in enumerate(documents):
        if not isinstance(row, Mapping):
            raise ValueError(f"Corpus record {index} must be an object")
        missing = {title_key, body_key} - row.keys()
        if missing:
            raise ValueError(f"{source_label}: record {index} missing document fields {sorted(missing)}")
        title_val, body_val = row[title_key], row[body_key]
        if not isinstance(title_val, str) or not isinstance(body_val, str):
            raise ValueError(f"Document fields {title_key!r}/{body_key!r} must be strings")
        rendered = render_document_markdown(title_val, body_val)
        rendered_bytes = rendered.encode("utf-8")
        digest = hashlib.sha256(rendered_bytes).hexdigest()
        raw_id = row.get(id_key) if id_key is not None and bool(id_key) else None
        doc_id = str(raw_id) if raw_id is not None else digest[:16]
        if not doc_id:
            raise ValueError(f"Empty document ID in corpus record {index}")
        doc = DatasetDocument(doc_id, document_shard_path(doc_id, sharded=sharded), digest, title_val)
        owner = seen_lower_paths.get(doc.path.lower())
        if owner is not None and owner != doc_id:
            raise ValueError(f"Case-insensitive filename collision between {owner!r} and {doc_id!r}: {doc.path}")
        seen_lower_paths[doc.path.lower()] = doc_id
        previous = seen_docs.get(doc_id)
        if previous is not None:
            if previous.content_hash != digest:
                raise ValueError(f"Conflicting duplicate document ID {doc_id!r}")
            continue
        seen_docs[doc_id] = doc
        stream_hash.update(f"{doc_id}:{digest}\n".encode())
        target = root / doc.path
        if target.parent not in created_dirs:
            target.parent.mkdir(parents=True, exist_ok=True)
            created_dirs.add(target.parent)
        _write_if_changed(target, rendered, rendered_bytes)
    return list(seen_docs.values()), stream_hash.hexdigest()


def _prune_stale_bundle_files(root: Path, docs_root: Path, stale_rels: set[str]) -> None:
    for stale_rel in stale_rels:
        (root / stale_rel).unlink()
    for d_dir in sorted((d for d in docs_root.rglob("*") if d.is_dir()), key=lambda p: len(p.parts), reverse=True):
        if not any(d_dir.iterdir()):
            d_dir.rmdir()


def _sync_bundle_files(
    dataset: str,
    documents: Iterable[Mapping[str, Any]],
    question_bytes: bytes,
    output_root: Path,
    *,
    source_label: str,
    id_key: str | None = "idx",
    title_key: str = "title",
    body_key: str = "text",
    sharded: bool = False,
    source_corpus_sha256: str | None = None,
) -> DatasetBundle:
    if not dataset or Path(dataset).name != dataset or dataset in (".", ".."):
        raise ValueError("Dataset identity must be a single directory name")
    root = output_root.resolve() / dataset
    docs_root, eval_path, manifest_path = (
        root / "documents",
        root / "evaluation" / "questions.json",
        root / "manifest.json",
    )
    docs_root.mkdir(parents=True, exist_ok=True)
    with _bundle_lock(root):
        if docs_root.is_symlink() or eval_path.parent.is_symlink():
            raise ValueError("Bundle directories must not be symlinks")
        try:
            previous_paths = {str(d["path"]) for d in json.loads(manifest_path.read_bytes())["documents"]}
        except FileNotFoundError:
            previous_paths = set()
        actual_paths = {p.relative_to(root).as_posix() for p in docs_root.rglob("*") if p.is_file()}
        doc_entries, stream_sha = _stream_bundle_documents(
            root, documents, source_label, id_key, title_key, body_key, sharded
        )
        live_rels = {d.path for d in doc_entries}
        if actual_paths - previous_paths - live_rels:
            raise ValueError("Unmanaged files in prepared documents directory; choose a fresh destination")
        _write_if_changed(eval_path, question_bytes.decode("utf-8"), question_bytes)
        _prune_stale_bundle_files(root, docs_root, actual_paths - live_rels)
        bundle = DatasetBundle(dataset, root, tuple(doc_entries), title_key, body_key, id_key)
        manifest = {
            "version": 2,
            "dataset": dataset,
            "title_key": title_key,
            "body_key": body_key,
            "id_key": id_key,
            "source_corpus_sha256": source_corpus_sha256 if source_corpus_sha256 is not None else stream_sha,
            "documents": [asdict(d) for d in bundle.documents],
            "evaluation_sha256": hashlib.sha256(question_bytes).hexdigest(),
        }
        write_text_atomic(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", newline="")
        validate_dataset_bundle(bundle, _manifest=manifest)
        return bundle


def prepare_dataset_bundle(
    dataset: str,
    corpus_path: Path,
    questions_path: Path,
    output_root: Path,
    *,
    id_key: str | None = "idx",
    title_key: str = "title",
    body_key: str = "text",
    sharded: bool = False,
) -> DatasetBundle:
    """Write an atomic content-verified v2 Markdown dataset bundle under `output_root / dataset`."""
    corpus_bytes, question_bytes = corpus_path.read_bytes(), questions_path.read_bytes()
    corpus, questions = json.loads(corpus_bytes), json.loads(question_bytes)
    if not (isinstance(corpus, list) and isinstance(questions, list) and all(isinstance(q, dict) for q in questions)):
        raise ValueError("Corpus and evaluation inputs must be JSON arrays of objects")
    sha = hashlib.sha256(corpus_bytes).hexdigest()
    return _sync_bundle_files(
        dataset,
        corpus,
        question_bytes,
        output_root,
        source_label=str(corpus_path),
        id_key=id_key,
        title_key=title_key,
        body_key=body_key,
        sharded=sharded,
        source_corpus_sha256=sha,
    )


def prepare_sharded_dataset_bundle(
    dataset: str,
    documents: Iterable[Mapping[str, Any]],
    questions: Sequence[Mapping[str, Any]],
    output_root: Path,
    *,
    id_key: str | None = "idx",
    title_key: str = "title",
    body_key: str = "text",
    sharded: bool = True,
) -> DatasetBundle:
    """Stream document rows directly into 2-char hash-sharded `.md` files + evaluation + manifest."""
    if not isinstance(questions, Sequence) or isinstance(questions, (str, bytes)):
        raise ValueError("Evaluation questions must be a sequence of objects")
    if not all(isinstance(q, Mapping) for q in questions):
        raise ValueError("Evaluation questions must be objects")
    q_bytes = (json.dumps([dict(q) for q in questions], ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    return _sync_bundle_files(
        dataset,
        documents,
        q_bytes,
        output_root,
        source_label=dataset,
        id_key=id_key,
        title_key=title_key,
        body_key=body_key,
        sharded=sharded,
    )


def _validate_bundle_structure(bundle: DatasetBundle) -> None:
    if not bundle.evaluation_path.is_file():
        raise ValueError(f"Incomplete or corrupt evaluation export: {bundle.evaluation_path}")
    seen_ids: set[str] = set()
    for doc in bundle.documents:
        if "\\" in doc.path or not doc.path.startswith("documents/") or not doc.path.endswith(".md"):
            raise ValueError(f"Invalid document path: {doc.path}")
        parts = doc.path.split("/")
        if len(parts) < 2 or any(p in ("", ".", "..") for p in parts):
            raise ValueError(f"Invalid document path: {doc.path}")
        if doc.document_id in seen_ids:
            raise ValueError(f"Duplicate document ID: {doc.document_id}")
        seen_ids.add(doc.document_id)


def load_dataset_bundle(root: Path | str, *, verify: bool = False) -> DatasetBundle:
    """Load and structurally validate a DatasetBundle (pass `verify=True` for full SHA-256 audit)."""
    resolved = Path(root).resolve()
    manifest_file = resolved / "manifest.json"
    if not manifest_file.is_file():
        raise FileNotFoundError(f"Dataset manifest missing: {manifest_file}")
    with _bundle_lock(resolved):
        data = json.loads(manifest_file.read_bytes())
        if data.get("version") != 2:
            raise ValueError("Unsupported dataset manifest version; prepare a fresh bundle")
        docs = tuple(DatasetDocument(**doc) for doc in data["documents"])
        bundle = DatasetBundle(data["dataset"], resolved, docs, data["title_key"], data["body_key"], data["id_key"])
        if verify:
            validate_dataset_bundle(bundle, _manifest=data)
        else:
            _validate_bundle_structure(bundle)
        return bundle


def validate_dataset_bundle(bundle: DatasetBundle, *, _manifest: Mapping[str, Any] | None = None) -> None:
    """Verify manifest metadata, evaluation checksum, per-document hashes, and file inventory."""
    if _manifest is None:
        try:
            manifest = json.loads(bundle.manifest_path.read_bytes())
        except FileNotFoundError as exc:
            raise ValueError(f"Dataset manifest missing: {bundle.manifest_path}") from exc
        if manifest.get("version") != 2:
            raise ValueError("Unsupported dataset manifest version")
        current = (manifest["dataset"], manifest["title_key"], manifest["body_key"], manifest["id_key"])
        docs = tuple(DatasetDocument(**doc) for doc in manifest["documents"])
        if current != (bundle.dataset, bundle.title_key, bundle.body_key, bundle.id_key) or docs != bundle.documents:
            raise ValueError("Dataset bundle changed; resolve the current manifest before reading")
    else:
        manifest = _manifest
    if hashlib.sha256(bundle.evaluation_path.read_bytes()).hexdigest() != manifest["evaluation_sha256"]:
        raise ValueError(f"Incomplete or corrupt evaluation export: {bundle.evaluation_path}")
    seen_ids: set[str] = set()
    resolved_docs: set[Path] = set()
    docs_root = bundle.documents_root.resolve()
    for doc in bundle.documents:
        path = (bundle.root / doc.path).resolve()
        if not path.is_relative_to(docs_root) or path == docs_root or path.suffix != ".md":
            raise ValueError(f"Invalid document path: {doc.path}")
        if doc.document_id in seen_ids:
            raise ValueError(f"Duplicate document ID: {doc.document_id}")
        seen_ids.add(doc.document_id)
        resolved_docs.add(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != doc.content_hash:
            raise ValueError(f"Corrupt or incomplete document export: {path}")
    if {p.resolve() for p in bundle.documents_root.rglob("*") if p.is_file()} != resolved_docs:
        raise ValueError("Dataset document inventory does not match manifest")


def resolve_dataset_name(name: str) -> str:
    """Validate and normalize a registered dataset identifier."""
    cleaned = name.strip().lower()
    if cleaned not in DATASET_REGISTRY:
        raise ValueError(f"Unknown dataset '{name}'. Valid datasets: {', '.join(DATASETS)}")
    return cleaned


def resolve_dataset_bundle(dataset: Path | str, *, workspace_root: Path | None = None) -> DatasetBundle:
    """Resolve a bundle from directory path, manifest.json path, or canonical dataset name."""
    path = Path(dataset)
    if path.is_dir():
        return load_dataset_bundle(path)
    if path.name == "manifest.json" and path.is_file():
        return load_dataset_bundle(path.parent)
    if path.suffix or len(path.parts) > 1:
        raise ValueError(f"Expected a prepared bundle directory or manifest, got {dataset}")
    canonical = resolve_dataset_name(str(dataset))
    root = (workspace_root or _REPO_ROOT) / "outputs" / "datasets" / canonical
    if not (root / "manifest.json").is_file():
        raise FileNotFoundError(f"Prepared dataset missing: {root}")
    return load_dataset_bundle(root)


def load_dataset_files(
    dataset_name: str,
    dataset_dir: Path | None = None,
    *,
    max_queries: int | None = None,
    include_corpus: bool = True,
    project_root: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load `(samples, corpus)` from prepared v2 Markdown dataset bundles."""
    if max_queries is not None and max_queries < 1:
        raise ValueError("max_queries must be positive")
    canonical = resolve_dataset_name(dataset_name)
    bundle = (
        load_dataset_bundle(dataset_dir / canonical)
        if dataset_dir is not None
        else resolve_dataset_bundle(canonical, workspace_root=project_root)
    )
    samples, corpus_rows = bundle.read_inputs() if include_corpus else (bundle.read_questions(), [])
    return (samples[:max_queries] if max_queries is not None else samples), corpus_rows
