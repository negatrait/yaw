"""Dataset registry, manifest bundles, benchmark slicing, and pure evaluation metrics."""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import string
import unicodedata
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from yaw.core import render_document_text, write_text_atomic

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CATALOG: dict[str, Any] = json.loads(Path(__file__).with_name("baselines.json").read_bytes())
_DATASET_SPECS: dict[str, dict[str, Any]] = _CATALOG["datasets"]

BASELINES: dict[str, dict[str, Any]] = _CATALOG["baselines"]
PINNED_COMMIT: str = str(_CATALOG["pinned_commit"])
HF_BASE_URL: str = str(_CATALOG["hf_base_url"])
UPSTREAM_DATASET_BASE_URL: str = str(_CATALOG["upstream_dataset_base_url"])
DATASETS: tuple[str, ...] = tuple(_DATASET_SPECS)
DEFAULT_PARITY_DATASETS: tuple[str, ...] = tuple(k for k, v in _DATASET_SPECS.items() if v.get("default_parity"))
DEFAULT_GEPA_DATASETS: tuple[str, ...] = (
    "enterprise_rag_bench_dev",
    "musique",
    "nq",
    "popqa",
    "hotpotqa",
    "2wikimultihopqa",
    "narrativeqa",
)
TIER2_CORPORA: frozenset[str] = frozenset(k for k, v in _DATASET_SPECS.items() if v.get("tier2"))
QA_ONLY_DATASETS: frozenset[str] = frozenset(k for k, v in _DATASET_SPECS.items() if v.get("qa_only"))
HELD_OUT_DATASETS: frozenset[str] = frozenset(k for k, v in _DATASET_SPECS.items() if v.get("held_out"))
DATASET_REGISTRY: dict[str, tuple[str, str]] = {
    k: (v["questions_file"], v["corpus_file"]) for k, v in _DATASET_SPECS.items()
}
DATASET_SOURCE_FIELDS: dict[str, dict[str, Any]] = {k: v["source_fields"] for k, v in _DATASET_SPECS.items()}

_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_ARTICLE_RE = re.compile(r"\b(?:a|an|the)\b")
_OMITTED_LINES_RE = re.compile(r"\n?\[\.\.\.\s*lines\s+\d+-\d+\s+omitted\s*\.\.\.\]\n?")
_CATEGORY_KEY_MAP: dict[str, str] = {
    re.sub(r"[^a-z0-9]+", " ", key.lower()).strip(): key
    for spec in _DATASET_SPECS.values()
    for key in spec.get("category_quotas", {})
}


def _bundle_lock(root: Path) -> Any:
    from filelock import FileLock

    return FileLock(str(root / "bundle.lock"))


def dataset_spec(name: str | Path | None) -> dict[str, Any]:
    """Return the catalog specification mapping for a dataset name or file path."""
    if name is None or not bool(name) or not (raw := str(name).strip()):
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


_WIN_RESERVED_NAMES: frozenset[str] = frozenset({"CON", "PRN", "AUX", "NUL"})
_SAFE_DOC_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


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
    return (
        f"documents/{hashlib.sha256(doc_id.encode('utf-8')).hexdigest()[:2]}/{filename}"
        if sharded
        else f"documents/{filename}"
    )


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
    if (clean_title := title.strip()) and text.startswith(prefix := f"# {clean_title}\n\n"):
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
        if missing := ({title_key, body_key} - row.keys()):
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
        if (owner := seen_lower_paths.get(doc.path.lower())) is not None and owner != doc_id:
            raise ValueError(f"Case-insensitive filename collision between {owner!r} and {doc_id!r}: {doc.path}")
        seen_lower_paths[doc.path.lower()] = doc_id
        if (previous := seen_docs.get(doc_id)) is not None:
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
    docs_root, eval_path = root / "documents", root / "evaluation" / "questions.json"
    manifest_path = root / "manifest.json"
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
        for stale_rel in actual_paths - live_rels:
            (root / stale_rel).unlink()
        for d_dir in sorted((d for d in docs_root.rglob("*") if d.is_dir()), key=lambda p: len(p.parts), reverse=True):
            if not any(d_dir.iterdir()):
                d_dir.rmdir()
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
        validate_dataset_bundle(bundle)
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


def load_dataset_bundle(root: Path | str) -> DatasetBundle:
    """Load and validate a prepared DatasetBundle from `root`."""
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
        validate_dataset_bundle(bundle)
        return bundle


def validate_dataset_bundle(bundle: DatasetBundle) -> None:
    """Verify manifest metadata, evaluation checksum, per-document hashes, and file inventory."""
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


def _parse_slice_int(tok: str, raw: str) -> int:
    if not tok or not tok.isascii() or not tok.isdigit():
        raise ValueError(f"Expected non-negative integer in dataset slice spec: {raw!r}")
    return int(tok)


def parse_dataset_slice_spec(raw: str) -> tuple[str, str | None, int | None, int | None]:
    """Parse `<dataset|path>[@disjoint:<train>:<val> | :disjoint:<train>:<val> | :<offset>:<count>]`.

    Preserves existing filesystem paths and Windows drive prefixes (`C:\\...`) before splitting on `:`.
    """
    s = raw.strip()
    if not s or "\x00" in s:
        raise ValueError(f"Invalid dataset slice spec: {raw!r}")
    if Path(s).exists():
        return s, None, None, None
    has_drive = len(s) >= 2 and s[0].isascii() and s[0].isalpha() and s[1] == ":"
    prefix, rest = (s[:2], s[2:]) if has_drive else ("", s)
    for marker in ("@disjoint:", ":disjoint:"):
        if marker in rest:
            target_tail, counts = rest.split(marker, 1)
            parts = counts.split(":")
            if not target_tail.strip() or len(parts) != 2:
                raise ValueError(f"Malformed dataset slice spec: {raw!r}")
            return (
                f"{prefix}{target_tail.strip()}",
                "disjoint",
                _parse_slice_int(parts[0], raw),
                _parse_slice_int(parts[1], raw),
            )
    if "@" in rest:
        raise ValueError(f"Malformed dataset slice spec: {raw!r}")
    if ":" not in rest:
        return s, None, None, None
    parts = rest.split(":")
    if not (target_tail := parts[0].strip()) or len(parts) != 3:
        raise ValueError(f"Malformed dataset slice spec: {raw!r}")
    offset, count = _parse_slice_int(parts[1], raw), _parse_slice_int(parts[2], raw)
    if count < 1:
        raise ValueError(f"Slice count must be positive in dataset slice spec: {raw!r}")
    return f"{prefix}{target_tail}", "slice", offset, count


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


def extract_gold_answers(sample: Mapping[str, Any]) -> list[str]:
    """Extract deduplicated gold answers and aliases from a single QA sample."""
    gold_answer: Any = None
    if sample.get("answers") is not None:
        gold_answer = sample["answers"]
    elif "answer" in sample or "gold_ans" in sample or "gold_answer" in sample:
        for k in ("answer", "gold_ans", "gold_answer"):
            if k in sample:
                gold_answer = sample[k]
                break
    elif sample.get("gold_answers") is not None:
        gold_answer = sample["gold_answers"]
    elif "reference" in sample:
        gold_answer = sample["reference"]
    elif "obj" in sample:
        gold_answer = [sample["obj"]] + ([sample["o_wiki_title"]] if sample.get("o_wiki_title") else [])
        for field in ("possible_answers", "o_aliases"):
            value = sample.get(field, [])
            if isinstance(value, str) and value.lstrip().startswith(("[", "{")):
                parsed = json.loads(value)
                gold_answer.extend(parsed if isinstance(parsed, list) else ([parsed] if parsed else []))
            elif isinstance(value, list):
                gold_answer.extend(value)
            elif value:
                gold_answer.append(value)
    else:
        raise ValueError("Each query sample must contain an answer field")
    if gold_answer is None:
        raise ValueError("Answer fields must not be null")
    answers = ([gold_answer] if isinstance(gold_answer, str) else list(gold_answer)) + list(
        sample.get("answer_aliases", [])
    )
    return list(dict.fromkeys(str(ans) for ans in answers))


def get_gold_answers(samples: Sequence[Mapping[str, Any]]) -> list[list[str]]:
    """Extract gold answer lists across a sequence of dataset samples."""
    return [extract_gold_answers(sample) for sample in samples]


def _rendered_row_text(row: Mapping[str, Any]) -> str:
    title = str(row.get("title", "")).strip()
    body = str(row.get("text") if "text" in row else row.get("content", "")).strip()
    return render_document_text(title, body)


def _corpus_lookup(corpus: Sequence[Mapping[str, Any]] | None) -> dict[str, str]:
    return {
        cid: _rendered_row_text(row)
        for row in (corpus or ())
        if (cid := str(row.get("idx") or row.get("id") or row.get("doc_id") or ""))
    }


def _extract_sample_passages(
    sample: Mapping[str, Any],
    *,
    separator: str = " ",
    supporting_only: bool = False,
    corpus_by_id: Mapping[str, str] | None = None,
) -> list[str]:
    r = render_document_text
    if sample.get("gold_docs"):
        return [
            r(str(it.get("title", "")).strip(), str(it.get("text", "")).strip()) if isinstance(it, Mapping) else str(it)
            for it in sample["gold_docs"]
        ]
    if supporting_only and "supporting_facts" in sample:
        titles = {item[0] for item in sample["supporting_facts"]}
        return [r(str(it[0]).strip(), separator.join(it[1]).strip()) for it in sample["context"] if it[0] in titles]
    for key, fb_key, def_sup in (("contexts", "", False), ("paragraphs", "paragraph_text", True)):
        if key in sample:
            return [
                r(
                    str(it.get("title", "")).strip(),
                    str(it["text"] if "text" in it else (it.get(fb_key, "") if fb_key else "")).strip(),
                )
                for it in sample[key]
                if not supporting_only or it.get("is_supporting", def_sup)
            ]
    if isinstance(sample.get("context"), list):
        return [r(str(it[0]).strip(), separator.join(it[1]).strip()) for it in sample["context"]]
    if "expected_doc_ids" in sample:
        lookup = corpus_by_id or {}
        return [lookup[str(did)] for did in sample.get("expected_doc_ids", []) if supporting_only or str(did) in lookup]
    if supporting_only:
        raise ValueError("Sample needs supporting_facts, contexts, paragraphs, context, or expected_doc_ids")
    return []


def get_gold_docs(
    samples: Sequence[Mapping[str, Any]],
    dataset_name: str | Path | None = None,
    corpus: Sequence[Mapping[str, Any]] | None = None,
    *,
    corpus_by_id: Mapping[str, str] | None = None,
) -> list[list[str]] | None:
    """Extract deduplicated supporting gold passages, or `None` for QA-only datasets."""
    if (spec := dataset_spec(dataset_name)).get("qa_only"):
        return None
    separator = str(spec.get("sentence_separator", " "))
    id_map = dict(corpus_by_id) if corpus_by_id is not None and bool(corpus_by_id) else _corpus_lookup(corpus)
    return [
        list(dict.fromkeys(_extract_sample_passages(s, separator=separator, supporting_only=True, corpus_by_id=id_map)))
        for s in samples
    ]


def _weighted_largest_remainder(weights: Sequence[float], caps: Sequence[int], target: int) -> list[int]:
    if target <= 0 or not weights:
        return [0] * len(weights)
    alloc = [0] * len(weights)
    active = [i for i, (w, cap) in enumerate(zip(weights, caps, strict=True)) if w > 0 and cap > 0]
    remaining = min(target, sum(caps[i] for i in active))
    while remaining > 0 and active:
        total_w = sum(weights[i] for i in active)
        remainders: list[tuple[float, int]] = []
        added = 0
        for i in active:
            exact = weights[i] * remaining / total_w
            give = min(caps[i] - alloc[i], int(exact))
            alloc[i] += give
            added += give
            if alloc[i] < caps[i]:
                remainders.append((exact - int(exact), i))
        leftover = remaining - added
        if added == 0:
            remainders.sort(key=lambda pair: (-pair[0], pair[1]))
            for _, i in remainders[:leftover]:
                alloc[i] += 1
            break
        remaining = leftover
        active = [i for i in active if alloc[i] < caps[i]]
    return alloc


def _select_slice_samples(
    samples: Sequence[Mapping[str, Any]],
    spec: Mapping[str, Any],
    *,
    max_queries: int | None,
    query_offset: int,
) -> list[Mapping[str, Any]]:
    quotas = spec.get("category_quotas")
    if (
        not isinstance(quotas, Mapping)
        or not quotas
        or query_offset != 0
        or max_queries is None
        or max_queries >= len(samples)
    ):
        return list(samples[query_offset : None if max_queries is None else query_offset + max_queries])

    by_cat: dict[str, list[int]] = {}
    for idx, sample in enumerate(samples):
        raw_cat = sample.get("question_type") if sample.get("question_type") is not None else sample.get("category")
        if raw_cat is not None:
            by_cat.setdefault(normalize_category_key(str(raw_cat)), []).append(idx)
    matched_cats = [cat for cat in quotas if cat in by_cat]
    if not matched_cats:
        return list(samples[:max_queries])

    rng = random.Random(int(spec.get("seed", 42)))
    weights = [float(sum(int(x) for x in quotas[cat])) for cat in matched_cats]
    counts = _weighted_largest_remainder(weights, [len(by_cat[cat]) for cat in matched_cats], max_queries)
    picked = [
        idx for cat, cnt in zip(matched_cats, counts, strict=True) if cnt > 0 for idx in rng.sample(by_cat[cat], cnt)
    ]
    if len(picked) < max_queries:
        picked_set = set(picked)
        remaining = [i for i in range(len(samples)) if i not in picked_set]
        picked.extend(rng.sample(remaining, min(max_queries - len(picked), len(remaining))))
    return [samples[i] for i in sorted(picked)]


def _normalize_erb_question(q: Mapping[str, Any]) -> dict[str, Any]:
    raw_id = q.get("id") if "id" in q else q.get("question_id")
    raw_ans = q["answer"] if "answer" in q else q["gold_answer"]
    if (raw_type := q.get("question_type") if q.get("question_type") is not None else q.get("category")) is None:
        raise ValueError("EnterpriseRAG-Bench question missing question_type")
    return {
        "id": "" if raw_id is None else str(raw_id),
        "question": str(q["question"]),
        "answer": raw_ans if isinstance(raw_ans, list) else str(raw_ans),
        "question_type": normalize_category_key(str(raw_type)),
        "expected_doc_ids": [str(d) for d in (q.get("expected_doc_ids") or ())],
        "answer_facts": list(q["answer_facts"]) if q.get("answer_facts") is not None else [],
        "source_types": list(q["source_types"]) if q.get("source_types") is not None else [],
    }


def _dedup_erb_documents(documents: Iterable[Mapping[str, Any]]) -> tuple[list[str], dict[str, dict[str, Any]]]:
    doc_order: list[str] = []
    docs_by_id: dict[str, dict[str, Any]] = {}
    for row in documents:
        if not (doc_id := str(row.get("doc_id") or row.get("idx") or row.get("id") or "")):
            raise ValueError("EnterpriseRAG-Bench document missing doc_id")
        if doc_id not in docs_by_id:
            body = row["text"] if "text" in row else row.get("content", "")
            doc_order.append(doc_id)
            docs_by_id[doc_id] = {
                "idx": doc_id,
                "title": str(row.get("title") or ""),
                "text": str(body or ""),
                "source_type": str(row.get("source_type") or ""),
            }
    return doc_order, docs_by_id


def _bipartite_question_components(questions: Sequence[Mapping[str, Any]]) -> list[list[int]]:
    doc_to_qs: dict[str, list[int]] = {}
    for q_idx, q in enumerate(questions):
        for did in q["expected_doc_ids"]:
            doc_to_qs.setdefault(str(did), []).append(q_idx)
    visited = [False] * len(questions)
    components: list[list[int]] = []
    for start in range(len(questions)):
        if visited[start]:
            continue
        visited[start], stack, comp = True, [start], []
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for did in questions[cur]["expected_doc_ids"]:
                for nbr in doc_to_qs.get(str(did), ()):
                    if not visited[nbr]:
                        visited[nbr] = True
                        stack.append(nbr)
        components.append(sorted(comp))
    return components


def _assign_erb_components(
    components: list[list[int]], questions: Sequence[Mapping[str, Any]], quotas: Mapping[str, Sequence[int]], seed: int
) -> tuple[list[int], list[int], list[int]]:
    train_rem = {k: int(v[0]) for k, v in quotas.items()}
    val_rem = {k: int(v[1]) for k, v in quotas.items()}
    ordered = list(components)
    random.Random(seed).shuffle(ordered)
    ordered.sort(key=lambda comp: -len(comp))
    train_idx: list[int] = []
    val_idx: list[int] = []
    bench_idx: list[int] = []
    for comp in ordered:
        cats = Counter(questions[i]["question_type"] for i in comp)
        for rem, bucket in ((train_rem, train_idx), (val_rem, val_idx)):
            if all(rem.get(c, 0) >= n for c, n in cats.items()):
                for c, n in cats.items():
                    rem[c] -= n
                bucket.extend(comp)
                break
        else:
            bench_idx.extend(comp)
    if any(v != 0 for v in (*train_rem.values(), *val_rem.values())):
        raise ValueError("Questions cannot satisfy category_quotas across connected components")
    return sorted(train_idx), sorted(val_idx), sorted(bench_idx)


def _split_non_gold_doc_ids(
    non_gold_meta: Sequence[tuple[str, str]], dev_ratio: float, seed: int, max_distractors: int | None
) -> tuple[set[str], set[str]]:
    if max_distractors is not None and max_distractors < 0:
        raise ValueError("max_distractors must be non-negative")
    by_source: dict[str, list[str]] = {}
    for did, stype in non_gold_meta:
        by_source.setdefault(stype, []).append(did)
    rng = random.Random(seed)
    strata = [by_source[key] for key in sorted(by_source)]
    for group in strata:
        rng.shuffle(group)
    if max_distractors is not None:
        caps = [len(g) for g in strata]
        d_counts = _weighted_largest_remainder([float(c) for c in caps], caps, max_distractors)
        strata = [g[:k] for g, k in zip(strata, d_counts, strict=True)]
    caps = [len(g) for g in strata]
    dev_counts = _weighted_largest_remainder([float(c) for c in caps], caps, round(sum(caps) * dev_ratio))
    dev_ids: set[str] = set()
    bench_ids: set[str] = set()
    for group, k in zip(strata, dev_counts, strict=True):
        dev_ids.update(group[:k])
        bench_ids.update(group[k:])
    return dev_ids, bench_ids


def partition_enterprise_rag_bench(
    documents: Iterable[Mapping[str, Any]],
    questions: Sequence[Mapping[str, Any]],
    category_quotas: Mapping[str, Sequence[int]] | None = None,
    seed: int = 42,
    max_distractors: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition EnterpriseRAG-Bench into disjoint `(dev_docs, dev_questions, bench_docs, bench_questions)`."""
    if not questions:
        raise ValueError("questions must not be empty")
    quotas = (
        category_quotas
        if category_quotas is not None
        else dataset_spec("enterprise_rag_bench_dev").get("category_quotas", {})
    )
    norm_qs = [_normalize_erb_question(q) for q in questions]
    doc_order, docs_by_id = _dedup_erb_documents(documents)
    train_idx, val_idx, bench_idx = _assign_erb_components(
        _bipartite_question_components(norm_qs), norm_qs, quotas, seed
    )
    dev_questions = [
        {**norm_qs[i], "split": split} for split, idxs in (("train", train_idx), ("val", val_idx)) for i in idxs
    ]
    bench_questions = [{**norm_qs[i], "split": "bench"} for i in bench_idx]

    gold_dev_ids = {did for q in dev_questions for did in q["expected_doc_ids"]}
    gold_bench_ids = {did for q in bench_questions for did in q["expected_doc_ids"]}
    if not gold_dev_ids.isdisjoint(gold_bench_ids):
        raise ValueError("Connected-component invariant violated: shared gold document between dev and bench")
    all_gold_ids = gold_dev_ids | gold_bench_ids
    if missing_gold := all_gold_ids - docs_by_id.keys():
        raise ValueError(f"Questions reference missing document IDs: {sorted(missing_gold)[:5]}")

    non_gold_meta = [(did, str(docs_by_id[did]["source_type"])) for did in doc_order if did not in all_gold_ids]
    dev_non_gold, bench_non_gold = _split_non_gold_doc_ids(
        non_gold_meta, len(dev_questions) / len(norm_qs), seed, max_distractors
    )
    dev_id_set, bench_id_set = gold_dev_ids | dev_non_gold, gold_bench_ids | bench_non_gold
    dev_docs = [docs_by_id[did] for did in doc_order if did in dev_id_set]
    bench_docs = [docs_by_id[did] for did in doc_order if did in bench_id_set]
    return dev_docs, dev_questions, bench_docs, bench_questions


def _collect_slice_texts(
    samples: Sequence[Mapping[str, Any]],
    corpus: Sequence[Mapping[str, Any]],
    spec: Mapping[str, Any],
    id_map: Mapping[str, str],
    *,
    start: int,
    max_queries: int | None,
    full_corpus: bool,
    index_queries: int | None,
) -> tuple[list[str], int]:
    if full_corpus or max_queries is None or bool(spec.get("full_corpus_slice")):
        return [_rendered_row_text(doc) for doc in corpus], 0

    eff_iq = int(max_queries * 1.4) if index_queries is None else index_queries
    pooled_end = start + eff_iq
    sep = str(spec.get("sentence_separator", " "))
    docs = [
        p for s in samples[start:pooled_end] for p in _extract_sample_passages(s, separator=sep, corpus_by_id=id_map)
    ]
    min_per_q = int(spec.get("min_docs_per_query", 0))
    if min_per_q <= 0:
        return docs, 0
    minimum_docs = eff_iq * min_per_q
    docs = list(dict.fromkeys(docs))
    seen_docs = set(docs)
    for s in samples[pooled_end:]:
        for cand in _extract_sample_passages(s, separator=sep, corpus_by_id=id_map):
            if len(docs) >= minimum_docs:
                return docs, minimum_docs
            if cand not in seen_docs:
                docs.append(cand)
                seen_docs.add(cand)
    return docs, minimum_docs


def _select_slice_doc_ids(
    corpus: Sequence[Mapping[str, Any]], selected_text: set[str], minimum_docs: int, spec: Mapping[str, Any]
) -> list[str]:
    sf = spec.get("source_fields", {})
    id_k, t_k, b_k = sf.get("id_key", "idx"), str(sf.get("title_key", "title")), str(sf.get("body_key", "text"))
    doc_ids: list[str] = []
    extra_ids: list[str] = []
    seen_ids: set[str] = set()
    for r in corpus:
        did = document_identity(r, id_key=id_k, title_key=t_k, body_key=b_k)
        if _rendered_row_text(r) in selected_text:
            doc_ids.append(did)
            seen_ids.add(did)
        elif len(extra_ids) < minimum_docs and did not in seen_ids:
            extra_ids.append(did)
            seen_ids.add(did)
    if len(doc_ids) < minimum_docs:
        doc_ids.extend(extra_ids[: minimum_docs - len(doc_ids)])
    return doc_ids


def _validate_slice_bounds(max_queries: int | None, query_offset: int, index_queries: int | None) -> None:
    if (max_queries is not None and max_queries < 1) or (index_queries is not None and index_queries < 1):
        raise ValueError("max_queries and index_queries must be positive integers when specified.")
    if query_offset < 0:
        raise ValueError("query_offset must be non-negative.")


def build_benchmark_slice(
    dataset_name: str,
    samples: Sequence[Mapping[str, Any]],
    corpus: Sequence[Mapping[str, Any]],
    max_queries: int | None = None,
    query_offset: int = 0,
    full_corpus: bool = False,
    index_queries: int | None = None,
) -> tuple[list[str], list[str], list[list[str]] | None, list[list[str]]]:
    """Select slice document IDs, queries, gold passages, and gold answers."""
    _validate_slice_bounds(max_queries, query_offset, index_queries)
    start = max(0, query_offset)
    spec = dataset_spec(dataset_name)
    selected = _select_slice_samples(samples, spec, max_queries=max_queries, query_offset=start)
    id_map = _corpus_lookup(corpus)
    gold_docs = get_gold_docs(selected, dataset_name, corpus=corpus, corpus_by_id=id_map)
    docs, minimum_docs = _collect_slice_texts(
        samples,
        corpus,
        spec,
        id_map,
        start=start,
        max_queries=max_queries,
        full_corpus=full_corpus,
        index_queries=index_queries,
    )
    if gold_docs is not None:
        docs.extend(g for glist in gold_docs for g in glist)
    return (
        _select_slice_doc_ids(corpus, set(docs), minimum_docs, spec),
        [str(s["question"]) for s in selected],
        gold_docs,
        get_gold_answers(selected),
    )


def _select_narrativeqa_dev_indices(
    samples: Sequence[Mapping[str, Any]], train_count: int, val_count: int
) -> tuple[list[int], list[int]]:
    story_groups: dict[str, list[int]] = {}
    for idx, q in enumerate(samples):
        if not isinstance(dm := q.get("document"), Mapping) or not dm.get("id"):
            raise ValueError(f"narrativeqa question {idx} missing document.id")
        story_groups.setdefault(str(dm["id"]), []).append(idx)
    stories = list(story_groups.values())
    if len(stories) < 2:
        raise ValueError(f"narrativeqa requires at least 2 distinct stories, found {len(stories)}")
    if len(stories[0]) < train_count or len(stories[1]) < val_count:
        raise ValueError(
            f"narrativeqa insufficient questions in first two stories: "
            f"story0={len(stories[0])} (need {train_count}), story1={len(stories[1])} (need {val_count})"
        )
    return stories[0][:train_count], stories[1][:val_count]


_INLINE_PASSAGE_KEYS: frozenset[str] = frozenset(("gold_docs", "supporting_facts", "contexts", "paragraphs", "context"))


def select_disjoint_dev_indices(
    bundle: DatasetBundle, train_count: int = 5, val_count: int = 1
) -> tuple[list[int], list[int]]:
    """Select `(train_indices, val_indices)` with zero shared gold documents or stories across splits."""
    for name, val in (("train_count", train_count), ("val_count", val_count)):
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(f"{name} must be a non-negative integer, got {val!r}")
    canonical, samples = bundle.dataset.strip().lower(), bundle.read_questions()
    if canonical == "enterprise_rag_bench_dev":
        train_idx = [i for i, q in enumerate(samples) if q.get("split") == "train"]
        val_idx = [i for i, q in enumerate(samples) if q.get("split") == "val"]
        if not train_idx or not val_idx:
            raise ValueError("enterprise_rag_bench_dev questions must include both 'train' and 'val' splits")
        return train_idx, val_idx
    if canonical == "narrativeqa":
        return _select_narrativeqa_dev_indices(samples, train_count, val_count)
    if dataset_spec(bundle.dataset).get("qa_only"):
        raise ValueError(f"Cannot select disjoint indices for qa_only dataset {bundle.dataset!r}")
    if samples and all("expected_doc_ids" in q and _INLINE_PASSAGE_KEYS.isdisjoint(q) for q in samples):
        by_hash = {d.document_id: d.content_hash for d in bundle.documents}
        doc_sets: list[Collection[str]] = [
            frozenset(by_hash[str(did)] for did in q["expected_doc_ids"]) for q in samples
        ]
    else:
        needed_ids = list(dict.fromkeys(str(did) for q in samples for did in q.get("expected_doc_ids", ())))
        gold_docs = get_gold_docs(
            samples, bundle.dataset, corpus_by_id=bundle.corpus_texts_by_ids(needed_ids) if needed_ids else None
        )
        assert gold_docs is not None
        doc_sets = [set(row) for row in gold_docs]
    doc_cnt = Counter(doc for row in doc_sets for doc in row)
    singletons = [i for i, row in enumerate(doc_sets) if row and all(doc_cnt[doc] == 1 for doc in row)]
    needed = train_count + val_count
    if len(singletons) < needed:
        raise ValueError(f"Dataset {bundle.dataset!r} has only {len(singletons)} singleton questions; need {needed}")
    return singletons[:train_count], singletons[train_count:needed]


def _validate_index_selection(
    num_samples: int,
    selected_indices: Sequence[int] | None,
    exclude_indices: Collection[int] | None,
    *,
    max_queries: int | None,
    query_offset: int,
) -> tuple[list[int] | None, set[int] | None]:
    if selected_indices is not None and exclude_indices is not None:
        raise ValueError("selected_indices and exclude_indices are mutually exclusive.")
    if selected_indices is None and exclude_indices is None:
        return None, None
    is_sel = selected_indices is not None
    if is_sel and (max_queries is not None or query_offset != 0):
        raise ValueError("selected_indices cannot be combined with max_queries or query_offset.")
    label = "selected_indices" if is_sel else "exclude_indices"
    raw_idx = selected_indices if selected_indices is not None else exclude_indices
    assert raw_idx is not None
    checked: list[int] = []
    seen: set[int] = set()
    for idx in raw_idx:
        if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0 or idx >= num_samples:
            raise ValueError(f"{label} index {idx!r} out of range for {num_samples} samples.")
        if is_sel and idx in seen:
            raise ValueError(f"selected_indices contains duplicate index {idx}.")
        seen.add(idx)
        checked.append(idx)
    return (checked, None) if is_sel else (None, seen)


def build_bundle_benchmark_slice(
    bundle: DatasetBundle,
    *,
    max_queries: int | None = None,
    query_offset: int = 0,
    full_corpus: bool = False,
    index_queries: int | None = None,
    selected_indices: Sequence[int] | None = None,
    exclude_indices: Collection[int] | None = None,
) -> tuple[list[str], list[str], list[list[str]] | None, list[list[str]], list[str]]:
    """Select slice document IDs, queries, gold passages, gold answers, and probe docs directly from a bundle."""
    _validate_slice_bounds(max_queries, query_offset, index_queries)
    samples = bundle.read_questions()
    sel_idx, excl_set = _validate_index_selection(
        len(samples), selected_indices, exclude_indices, max_queries=max_queries, query_offset=query_offset
    )
    active = (
        [samples[i] for i in sel_idx]
        if sel_idx is not None
        else [q for i, q in enumerate(samples) if excl_set is None or i not in excl_set]
    )
    spec = dataset_spec(bundle.dataset)
    if full_corpus or bool(spec.get("full_corpus_slice")):
        selected = (
            active
            if sel_idx is not None
            else _select_slice_samples(active, spec, max_queries=max_queries, query_offset=query_offset)
        )
        is_nqa = (
            bundle.dataset.strip().lower() == "narrativeqa"
            and not full_corpus
            and (sel_idx is not None or excl_set is not None or max_queries is not None or query_offset != 0)
        )
        if is_nqa:
            pfxs = tuple(
                {
                    f"{dm['id']}_": None
                    for s in selected
                    if isinstance(dm := s.get("document"), Mapping) and dm.get("id")
                }
            )
            document_ids = [d.document_id for d in bundle.documents if d.document_id.startswith(pfxs)]
        else:
            document_ids = [d.document_id for d in bundle.documents]
        probe_ids = document_ids[:3]
        id_map = bundle.corpus_texts_by_ids(
            [str(did) for s in selected for did in s.get("expected_doc_ids", ())] + probe_ids
        )
        queries = [str(s["question"]) for s in selected]
        gold_docs = get_gold_docs(selected, bundle.dataset, corpus_by_id=id_map)
        gold_answers = get_gold_answers(selected)
    elif not active:
        return [], [], (None if spec.get("qa_only") else []), [], []
    else:
        eff_max = (
            len(active) if (sel_idx is not None or (excl_set is not None and max_queries is None)) else max_queries
        )
        document_ids, queries, gold_docs, gold_answers = build_benchmark_slice(
            bundle.dataset,
            active,
            bundle.read_documents(),
            max_queries=eff_max,
            query_offset=query_offset,
            full_corpus=full_corpus,
            index_queries=index_queries,
        )
        probe_ids = document_ids[:3]
        id_map = bundle.corpus_texts_by_ids(probe_ids)
    return document_ids, queries, gold_docs, gold_answers, [id_map[did] for did in probe_ids if did in id_map]


def resolve_slice_corpus_scope(
    bundle_slices: Sequence[tuple[DatasetBundle, Sequence[str]]],
) -> tuple[Path, tuple[str, ...]]:
    """Return `(corpus_root, included_patterns)` indexing prepared `.md` files directly."""
    if not bundle_slices:
        raise ValueError("At least one bundle slice is required.")
    selected: list[tuple[DatasetBundle, list[DatasetDocument]]] = []
    for bundle, doc_ids in bundle_slices:
        by_id = {doc.document_id: doc for doc in bundle.documents}
        selected.append((bundle, [by_id[str(did)] for did in dict.fromkeys(doc_ids) if str(did) in by_id]))
    if len(selected) == 1:
        bundle, matched = selected[0]
        if not matched:
            raise ValueError(f"Dataset slice {bundle.dataset!r} matched zero bundle documents.")
        pats = (
            ("**/*.md",)
            if len(matched) == len(bundle.documents)
            else tuple(Path(d.path).relative_to("documents").as_posix() for d in matched)
        )
        return bundle.documents_root.resolve(), pats
    common_root = Path(os.path.commonpath([str(b.documents_root.resolve()) for b, _ in selected])).resolve()
    patterns = tuple(
        dict.fromkeys((b.root / d.path).resolve().relative_to(common_root).as_posix() for b, m in selected for d in m)
    )
    if not patterns:
        raise ValueError("Selected bundle slices matched zero documents.")
    return common_root, patterns


def normalize_answer(text: str) -> str:
    """Apply canonical SQuAD NFD normalization (lowercase, drop punctuation and articles)."""
    cleaned = unicodedata.normalize("NFD", text).lower().translate(_PUNCT_TABLE)
    return " ".join(_ARTICLE_RE.sub(" ", cleaned).split())


def compute_qa_em_f1(pred_str: str, gold_answers: Sequence[str]) -> tuple[float, float]:
    """Compute best-reference normalized Exact Match and token F1 across `gold_answers`."""
    if not gold_answers:
        return 0.0, 0.0
    norm_pred = normalize_answer(pred_str)
    pred_toks = norm_pred.split()
    n_pred = len(pred_toks)
    pred_counts = Counter(pred_toks) if n_pred else None
    best_em = best_f1 = 0.0
    for gold in gold_answers:
        norm_gold = normalize_answer(gold)
        if norm_pred == norm_gold:
            return (1.0, 1.0) if n_pred else (1.0, 0.0)
        if pred_counts is not None and (gold_toks := norm_gold.split()):
            gold_counts = Counter(gold_toks)
            num_same = sum(min(cnt, gold_counts[tok]) for tok, cnt in pred_counts.items() if tok in gold_counts)
            if num_same and (f1 := (2.0 * num_same) / (n_pred + len(gold_toks))) > best_f1:
                best_f1 = f1
    return best_em, best_f1


def _segments_match_gold(segments: list[str], ws_gold: str) -> bool:
    ws_segs = [ws for seg in segments if (ws := " ".join(seg.split()))]
    if ws_segs and sum(len(s) for s in ws_segs) >= 20 and all(s in ws_gold for s in ws_segs):
        return True
    if "\n" not in segments[0]:
        return False
    seg0_body = " ".join(segments[0].split("\n", 1)[1].split())
    body_segs = [seg0_body, *ws_segs[1:]] if seg0_body else ws_segs[1:]
    return bool(body_segs and sum(len(s) for s in body_segs) >= 20 and all(s in ws_gold for s in body_segs))


def _body_matches_gold(clean_ret: str, clean_gold: str, ws_ret: str, ws_gold: str) -> bool:
    if len(ws_ret) >= 20 and (ws_ret in ws_gold or ws_gold in ws_ret):
        return True
    if (
        "\n" in clean_ret
        and len(body := " ".join(clean_ret.split("\n", 1)[1].split())) >= 20
        and (body in ws_gold or ws_gold in body)
    ):
        return True
    if "\n" in clean_gold and len(gold_body := " ".join(clean_gold.split("\n", 1)[1].split())) >= 20:
        return gold_body in ws_ret
    return False


def doc_matches_gold(retrieved_doc: str, gold_doc: str) -> bool:
    """Match retrieved passages to gold passages across crops, title prefixes, and omitted spans."""
    if retrieved_doc == gold_doc:
        return True
    raw_ret = retrieved_doc.split("\n[... AST section cropped", 1)[0].strip()
    clean_gold = gold_doc.strip()
    if not raw_ret or not clean_gold:
        return False
    segments = [seg.strip() for seg in _OMITTED_LINES_RE.split(raw_ret) if seg.strip()]
    clean_ret = "\n".join(segments) if segments else ""
    if not clean_ret:
        return False
    if (
        clean_ret == clean_gold
        or (clean_ret.startswith("chunk-") and clean_ret == "chunk-" + hashlib.md5(clean_gold.encode()).hexdigest())
        or (clean_gold.startswith("chunk-") and clean_gold == "chunk-" + hashlib.md5(clean_ret.encode()).hexdigest())
    ):
        return True
    for pfx in ("Wikipedia Title: ", "Title: ", "# "):
        clean_ret, clean_gold = clean_ret.removeprefix(pfx).strip(), clean_gold.removeprefix(pfx).strip()
        if segments:
            segments[0] = segments[0].removeprefix(pfx).strip()
    ws_ret, ws_gold = " ".join(clean_ret.split()), " ".join(clean_gold.split())
    if clean_ret == clean_gold or ws_ret == ws_gold:
        return True
    if len(segments) > 1 and _segments_match_gold(segments, ws_gold):
        return True
    return _body_matches_gold(clean_ret, clean_gold, ws_ret, ws_gold)


def score_retrieval_recalls(
    gold_docs: Sequence[Sequence[str]],
    retrieved_docs: Sequence[Sequence[str]],
    k_list: Sequence[int] = (1, 2, 5, 10, 20),
) -> tuple[dict[str, float], list[dict[str, float]]]:
    """Compute proportional per-query and pooled `Recall@k` scores."""
    if len(gold_docs) != len(retrieved_docs):
        raise ValueError("gold_docs and retrieved_docs must have the same length.")
    sorted_k = sorted(set(k_list))
    if not sorted_k or any(k < 1 for k in sorted_k):
        raise ValueError("k_list must contain at least one positive integer.")
    per_ex: list[dict[str, float]] = []
    pooled: dict[str, float] = {f"Recall@{k}": 0.0 for k in sorted_k}
    max_k = sorted_k[-1]
    k_keys = [(k, f"Recall@{k}") for k in sorted_k]
    for golds, retrieved in zip(gold_docs, retrieved_docs, strict=True):
        ug = list(dict.fromkeys(golds))
        if not ug:
            ex = {key: 0.0 for _, key in k_keys}
        else:
            ret_slice = retrieved[:max_k]
            counts = dict.fromkeys(sorted_k, 0)
            for g in ug:
                for idx, r in enumerate(ret_slice, 1):
                    if doc_matches_gold(r, g):
                        for k in sorted_k:
                            if idx <= k:
                                counts[k] += 1
                        break
            n_ug = len(ug)
            ex = {key: counts[k] / n_ug for k, key in k_keys}
        for key, val in ex.items():
            pooled[key] += val
        per_ex.append(ex)
    return ({k: round(v / len(gold_docs), 4) for k, v in pooled.items()} if gold_docs else pooled), per_ex


def score_qa_em_f1(
    gold_answers: Sequence[Sequence[str]], predicted_answers: Sequence[str]
) -> tuple[dict[str, float], list[dict[str, float]]]:
    """Compute pooled and per-example best-reference `ExactMatch` and `F1`."""
    if len(gold_answers) != len(predicted_answers):
        raise ValueError("gold_answers and predicted_answers must have the same length.")
    per_ex: list[dict[str, float]] = []
    tot_em = 0.0
    tot_f1 = 0.0
    for g, p in zip(gold_answers, predicted_answers, strict=True):
        em, f1 = compute_qa_em_f1(p, g)
        tot_em += em
        tot_f1 += f1
        per_ex.append({"ExactMatch": em, "F1": f1})
    n = len(gold_answers)
    return ({"ExactMatch": tot_em / n, "F1": tot_f1 / n} if n else {"ExactMatch": 0.0, "F1": 0.0}), per_ex
