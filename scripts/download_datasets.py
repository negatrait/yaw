#!/usr/bin/env python
"""Download configured inputs and copy document records into native .md document files."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from yaw.datasets import (
    DATASET_REGISTRY,
    DATASET_SOURCE_FIELDS,
    HF_BASE_URL,
    UPSTREAM_DATASET_BASE_URL,
    allow_upstream_github_fallback,
    dataset_spec,
    load_dataset_bundle,
    partition_enterprise_rag_bench,
    prepare_dataset_bundle,
    prepare_sharded_dataset_bundle,
    resolve_dataset_name,
)

__all__ = [
    "DATASET_REGISTRY",
    "DATASET_SOURCE_FIELDS",
    "HF_BASE_URL",
    "UPSTREAM_DATASET_BASE_URL",
    "allow_upstream_github_fallback",
    "download_dataset_file",
    "load_dataset_bundle",
    "main",
    "prepare_dataset_bundle",
    "prepare_sharded_dataset_bundle",
    "resolve_dataset_name",
]

_ERB_SPLITS: tuple[str, str] = ("enterprise_rag_bench_dev", "enterprise_rag_bench_bench")
_PARQUET_STREAM_SCRIPT = """
import json
import sys
import pyarrow.parquet as pq

def stream_file(path, tag):
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=2048):
        for row in batch.to_pylist():
            line = json.dumps({"t": tag, "r": row}, ensure_ascii=False) + "\\n"
            sys.stdout.buffer.write(line.encode("utf-8"))
    sys.stdout.buffer.flush()

stream_file(sys.argv[1], "q")
stream_file(sys.argv[2], "d")
""".strip()


def _stream_http_to_path(url: str, target: Path, tmp_target: Path, *, verbose: bool = False) -> None:
    if verbose:
        print(f"  Downloading {target.name} from {url}...")
    t0 = time.perf_counter()
    req = urllib.request.Request(url, headers={"User-Agent": "YAW-DatasetDownloader/1.0"})
    with urllib.request.urlopen(req) as resp, tmp_target.open("wb") as out_f:
        while chunk := resp.read(1024 * 1024):
            out_f.write(chunk)
    tmp_target.replace(target)
    if verbose:
        dt = time.perf_counter() - t0
        size_mb = target.stat().st_size / (1024 * 1024)
        print(f"  -> Saved {target.name} ({size_mb:.2f} MB in {dt:.2f}s)")


def download_dataset_file(
    filename: str,
    dest_dir: Path,
    *,
    force: bool = False,
    hf_base_url: str | None = None,
    upstream_base_url: str | None = None,
    verbose: bool = False,
) -> Path:
    """Download a dataset file from Hugging Face (or GitHub fallback) to `dest_dir`."""
    if (
        not filename
        or "/" in filename
        or "\\" in filename
        or Path(filename).is_absolute()
        or Path(filename).name != filename
        or filename in {".", ".."}
    ):
        raise ValueError(f"Dataset filename must be a single file name: {filename}")
    target = dest_dir / filename
    if target.exists() and not force and target.stat().st_size > 0:
        if verbose:
            size_mb = target.stat().st_size / (1024 * 1024)
            print(f"  [cached] {filename} ({size_mb:.2f} MB)")
        return target

    urls = [f"{hf_base_url or HF_BASE_URL}/{filename}"]
    if allow_upstream_github_fallback(filename):
        urls.append(f"{upstream_base_url or UPSTREAM_DATASET_BASE_URL}/{filename}")

    dest_dir.mkdir(parents=True, exist_ok=True)
    tmp_target = dest_dir / f"{filename}.tmp"

    last_error: Exception | None = None
    for url in urls:
        try:
            _stream_http_to_path(url, target, tmp_target, verbose=verbose)
            return target
        except (urllib.error.URLError, OSError, RuntimeError) as exc:
            last_error = exc
            if tmp_target.exists():
                tmp_target.unlink(missing_ok=True)
            if verbose:
                print(f"  Failed from {url}: {exc}")

    raise RuntimeError(f"Could not download {filename} from any source: {last_error}") from last_error


def _raise_on_parquet_helper_failure(proc: subprocess.Popen[bytes]) -> None:
    if proc.stdout is not None and not proc.stdout.closed:
        proc.stdout.close()
    stderr_bytes = proc.stderr.read() if proc.stderr is not None and not proc.stderr.closed else b""
    if proc.stderr is not None and not proc.stderr.closed:
        proc.stderr.close()
    if (ret := proc.wait()) != 0:
        raise RuntimeError(f"Parquet streaming helper failed ({ret}): {stderr_bytes.decode('utf-8', 'replace')}")


def _stream_erb_parquet(
    hf_repo: str,
    tmp_dir: Path,
    *,
    hf_dataset_base_url: str | None = None,
) -> tuple[list[dict[str, Any]], Iterator[dict[str, Any]], subprocess.Popen[bytes]]:
    base = (hf_dataset_base_url or f"https://huggingface.co/datasets/{hf_repo}/resolve/main").rstrip("/")
    q_parquet = tmp_dir / "questions.parquet"
    d_parquet = tmp_dir / "documents.parquet"
    _stream_http_to_path(f"{base}/data/questions/test.parquet", q_parquet, tmp_dir / "questions.parquet.tmp")
    _stream_http_to_path(f"{base}/data/documents/test.parquet", d_parquet, tmp_dir / "documents.parquet.tmp")

    cmd = [
        "uv",
        "run",
        "--no-project",
        "--with",
        "pyarrow",
        "python",
        "-c",
        _PARQUET_STREAM_SCRIPT,
        str(q_parquet),
        str(d_parquet),
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    assert proc.stdout is not None
    questions: list[dict[str, Any]] = []
    first_doc: dict[str, Any] | None = None
    for raw_line in proc.stdout:
        obj = json.loads(raw_line.decode("utf-8"))
        if obj["t"] == "q":
            questions.append(obj["r"])
        else:
            first_doc = obj["r"]
            break

    if first_doc is None or (not questions and proc.poll() not in (None, 0)):
        _raise_on_parquet_helper_failure(proc)

    def _doc_iter() -> Iterator[dict[str, Any]]:
        if first_doc is not None:
            yield first_doc
        if proc.stdout is not None and not proc.stdout.closed:
            for raw_line in proc.stdout:
                obj = json.loads(raw_line.decode("utf-8"))
                if obj["t"] == "d":
                    yield obj["r"]
        _raise_on_parquet_helper_failure(proc)

    return questions, _doc_iter(), proc


def _prepare_erb_splits(
    erb_splits: list[str],
    dest: Path,
    *,
    max_distractors: int | None = None,
    hf_dataset_base_url: str | None = None,
) -> dict[str, int]:
    dev_spec = dataset_spec("enterprise_rag_bench_dev")
    hf_repo = str(dev_spec.get("hf_repo", "onyx-dot-app/EnterpriseRAG-Bench"))
    quotas = dev_spec.get("category_quotas")
    seed = int(dev_spec.get("seed", 42))

    with tempfile.TemporaryDirectory(prefix="yaw-erb-") as tmp_dir:
        questions, doc_iter, proc = _stream_erb_parquet(
            hf_repo,
            Path(tmp_dir),
            hf_dataset_base_url=hf_dataset_base_url,
        )
        try:
            dev_docs, dev_questions, bench_docs, bench_questions = partition_enterprise_rag_bench(
                doc_iter,
                questions,
                category_quotas=quotas,
                seed=seed,
                max_distractors=max_distractors,
            )
        finally:
            if proc.stdout is not None and not proc.stdout.closed:
                proc.stdout.close()
            stderr_bytes = proc.stderr.read() if proc.stderr is not None and not proc.stderr.closed else b""
            if proc.stderr is not None and not proc.stderr.closed:
                proc.stderr.close()
            ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"Parquet streaming helper failed ({ret}): {stderr_bytes.decode('utf-8', 'replace')}")

    counts: dict[str, int] = {}
    for split_name in erb_splits:
        if split_name == "enterprise_rag_bench_dev":
            docs, qs = dev_docs, dev_questions
        else:
            docs, qs = bench_docs, bench_questions
        bundle = prepare_sharded_dataset_bundle(
            split_name,
            docs,
            qs,
            dest,
            **DATASET_SOURCE_FIELDS[split_name],
        )
        counts[split_name] = len(bundle.documents)
        print(f"[OK] {split_name}: {len(bundle.documents)} documents, {bundle.evaluation_path}")
    return counts


def _prepare_standard_dataset(
    name: str,
    dest: Path,
    *,
    corpus_path: Path | None,
    questions_path: Path | None,
    force: bool,
    sharded: bool = False,
) -> None:
    q_name, c_name = DATASET_REGISTRY[name]
    with tempfile.TemporaryDirectory(prefix=f"yaw-dl-{name}-") as tmp_dir:
        tmp_path = Path(tmp_dir)
        corpus = corpus_path or download_dataset_file(c_name, tmp_path, force=force)
        questions = questions_path or download_dataset_file(q_name, tmp_path, force=force)
        bundle = prepare_dataset_bundle(
            name,
            corpus,
            questions,
            dest,
            **DATASET_SOURCE_FIELDS[name],
            sharded=sharded,
        )
    print(f"[OK] {name}: {len(bundle.documents)} documents, {bundle.evaluation_path}")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dataset", choices=["all", *DATASET_REGISTRY], default="all")
    parser.add_argument("--dest", type=Path, default=Path("outputs/datasets"))
    parser.add_argument("--corpus", type=Path, help="Configured corpus JSON for a single dataset")
    parser.add_argument("--questions", type=Path, help="Configured evaluation JSON for a single dataset")
    parser.add_argument("--force", action="store_true", help="Redownload sources; unchanged documents stay untouched")
    parser.add_argument("--check", action="store_true", help="Validate prepared bundles without changing files")
    parser.add_argument(
        "--max-distractors",
        type=int,
        default=None,
        help="Optional cap on non-gold distractor documents for EnterpriseRAG-Bench",
    )
    parser.add_argument(
        "--prune",
        action="store_true",
        help="Remove sibling EnterpriseRAG-Bench split directory when preparing a single ERB split",
    )
    args = parser.parse_args(argv)
    if args.dataset == "all" and (args.corpus or args.questions):
        parser.error("--corpus/--questions require a single --dataset")
    if args.max_distractors is not None and args.max_distractors < 0:
        parser.error("--max-distractors must be non-negative")
    if args.prune and args.dataset not in _ERB_SPLITS:
        parser.error("--prune requires --dataset enterprise_rag_bench_dev or enterprise_rag_bench_bench")
    if args.dataset in _ERB_SPLITS and bool(args.corpus) != bool(args.questions):
        parser.error("EnterpriseRAG-Bench local preparation requires both --corpus and --questions")
    return args


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    selected = list(DATASET_REGISTRY) if args.dataset == "all" else [args.dataset]
    if args.check:
        failed = False
        for name in selected:
            try:
                bundle = load_dataset_bundle(args.dest / name)
            except (OSError, ValueError, KeyError) as exc:
                print(f"[FAIL] {name}: {exc}")
                failed = True
                continue
            print(f"[OK] {name}: {len(bundle.documents)} documents, {bundle.evaluation_path}")
        if failed:
            raise SystemExit(1)
        return

    erb_selected = [name for name in selected if name in _ERB_SPLITS]
    for name in selected:
        if name not in _ERB_SPLITS:
            _prepare_standard_dataset(
                name,
                args.dest,
                corpus_path=args.corpus,
                questions_path=args.questions,
                force=args.force,
            )

    if erb_selected:
        if args.corpus and args.questions:
            _prepare_standard_dataset(
                erb_selected[0],
                args.dest,
                corpus_path=args.corpus,
                questions_path=args.questions,
                force=args.force,
                sharded=True,
            )
        else:
            _prepare_erb_splits(erb_selected, args.dest, max_distractors=args.max_distractors)
        if args.prune:
            sibling = _ERB_SPLITS[1] if args.dataset == _ERB_SPLITS[0] else _ERB_SPLITS[0]
            sibling_dir = args.dest / sibling
            if sibling_dir.exists():
                shutil.rmtree(sibling_dir)


if __name__ == "__main__":
    main()
