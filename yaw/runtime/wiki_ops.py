"""Wiki card validation, provenance writing, and live index synchronization barriers."""

from __future__ import annotations

import asyncio
import contextlib
import sqlite3
import time
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaw.retrieval as yr
import yaw.wiki as yw
from yaw.core import (
    YawRuntimeError,
    is_raw_rel_path,
    is_wiki_rel_path,
    make_raw_rel_path,
    make_wiki_rel_path,
    normalize_ast_heading,
    require_strict_int,
)
from yaw.runtime.state import (
    YawRuntime,
    get_retrieval_index,
    get_ro_conn,
    reload_retrieval_index,
    resolve_raw_root,
    resolve_rt_paths,
    resolve_wiki_root,
    validate_optional_timeout,
    validate_text_input,
)
from yaw.runtime.status import ensure_ready

if TYPE_CHECKING:
    from yaw.retrieval import RetrievalIndex
    from yaw.wiki import WikiCardRelation, WikiCardSource


def is_wiki_card_synced(
    conn: sqlite3.Connection | Path,
    index: RetrievalIndex,
    expected_rel: str,
    corpus_root: Path,
    wiki_root: Path | None = None,
    *,
    raw_root: Path | None = None,
) -> bool:
    """Return True when `expected_rel` is indexed in `index` and matches SQLite + disk fingerprints."""
    try:
        doc_i = index.distinct_paths.index(expected_rel)
    except ValueError:
        return False
    if (cg := index.citation_graph) is not None:
        positions = cg.dc_indices[int(cg.dc_indptr[doc_i]) : int(cg.dc_indptr[doc_i + 1])]
    else:
        positions = (index.path_idx == doc_i).nonzero()[0]
    if positions.size == 0:
        return False
    expected_cids = [int(index.chunk_ids[p]) for p in positions]
    ctx = (
        contextlib.nullcontext(conn)
        if isinstance(conn, sqlite3.Connection)
        else contextlib.closing(yr.open_readonly_db(conn))
    )
    with ctx as db_conn, yr.snapshot_tx(db_conn, require_fts=False):
        rows = db_conn.execute(
            "SELECT chunk_id, start_line, end_line, source_hash FROM chunks WHERE rel_path = ? ORDER BY chunk_id ASC",
            (expected_rel,),
        ).fetchall()
    if [int(r[0]) for r in rows] != expected_cids:
        return False
    for _, sl, el, sh in rows:
        if not yr.verify_source_fingerprint(
            corpus_root, expected_rel, int(sl), int(el), str(sh or ""), wiki_root=wiki_root, raw_root=raw_root
        )[0]:
            return False
    return True


def _resolve_wiki_card_sources(
    rt: YawRuntime,
    index: RetrievalIndex,
    validated_ids: Sequence[int],
    db_path: Path,
    corpus_root: Path,
    wiki_root: Path,
    raw_root: Path | None = None,
) -> tuple[WikiCardSource, ...]:
    if not validated_ids:
        return ()
    ranked: list[tuple[int, float]] = []
    for cid in dict.fromkeys(validated_ids):
        if index.pos_of(cid) is None:
            raise YawRuntimeError("INVALID_INPUT", f"Unknown source chunk_id={cid}.")
        ranked.append((cid, 1.0))
    raw = yr.hydrate_chunk_ids(
        index, ranked, corpus_root, conn=get_ro_conn(rt, db_path), strict=True, wiki_root=wiki_root, raw_root=raw_root
    )
    out: list[WikiCardSource] = []
    for hp in yw.verify_wiki_passages_freshness(raw, corpus_root, wiki_root, raw_root=raw_root):
        if hp.stale_on_disk:
            raise YawRuntimeError(
                "CONSISTENCY_ERROR", f"Source chunk_id={hp.pointer.chunk_id} failed disk fingerprint verification."
            )
        p = hp.pointer
        out.append(
            yw.WikiCardSource(
                rel_path=p.rel_posix_path, start_line=p.start_line, end_line=p.end_line, source_hash=p.source_hash
            )
        )
    return tuple(out)


def _validate_relation_specs(relations: Sequence[Mapping[str, Any]]) -> list[tuple[str, int]]:
    if isinstance(relations, (str, bytes)) or not isinstance(relations, Sequence):
        raise YawRuntimeError(
            "INVALID_INPUT",
            "write_wiki_and_sync(): relations must be a sequence of {'relation', 'chunk_id'} mappings.",
        )
    specs: list[tuple[str, int]] = []
    for entry in relations:
        if not isinstance(entry, Mapping):
            raise YawRuntimeError("INVALID_INPUT", "write_wiki_and_sync(): each relation entry must be a mapping.")
        if extra := set(entry) - {"relation", "chunk_id"}:
            raise YawRuntimeError("INVALID_INPUT", f"write_wiki_and_sync(): unexpected relation keys: {sorted(extra)}.")
        raw_type = entry.get("relation")
        if not isinstance(raw_type, str) or (clean_type := raw_type.strip()) not in yw.VALID_RELATION_TYPES:
            raise YawRuntimeError(
                "INVALID_INPUT",
                f"Invalid relation type {raw_type!r}; expected one of {sorted(yw.VALID_RELATION_TYPES)}.",
            )
        cid = require_strict_int(entry.get("chunk_id"), "relation chunk_id", min_value=1)
        specs.append((clean_type, cid))
    return list(dict.fromkeys(specs))


def _resolve_wiki_card_relations(
    rt: YawRuntime,
    index: RetrievalIndex,
    relation_specs: Sequence[tuple[str, int]],
    db_path: Path,
    corpus_root: Path,
    wiki_root: Path,
    raw_root: Path | None = None,
) -> tuple[WikiCardRelation, ...]:
    if not relation_specs:
        return ()
    pos_by_cid: dict[int, int] = {}
    for _, cid in relation_specs:
        if cid in pos_by_cid:
            continue
        if (pos := index.pos_of(cid)) is None:
            raise YawRuntimeError("INVALID_INPUT", f"Unknown relation chunk_id={cid}.")
        rel_path = index.rel_path_at(pos)
        if is_wiki_rel_path(rel_path) or is_raw_rel_path(rel_path):
            raise YawRuntimeError(
                "INVALID_INPUT", f"Relation chunk_id={cid} must target a primary corpus file, not {rel_path!r}."
            )
        pos_by_cid[cid] = pos
    conn = get_ro_conn(rt, db_path)
    with yr.snapshot_tx(conn, require_fts=False):
        ptrs_by_pos = yr.fetch_chunk_pointers(conn, index, list(pos_by_cid.values()), strict=True)
    verified_by_cid: dict[int, Any] = {}
    file_cache: dict[str, Any] = {}
    for cid, pos in pos_by_cid.items():
        ptr = ptrs_by_pos[pos]
        yr.hydrate_passage(
            ptr,
            corpus_root,
            strict=True,
            file_cache=file_cache,
            path_cache=index.resolved_path_cache,
            wiki_root=wiki_root,
            raw_root=raw_root,
        )
        if not ptr.source_hash:
            raise YawRuntimeError("CONSISTENCY_ERROR", f"Relation chunk_id={cid} is missing source_hash receipt.")
        verified_by_cid[cid] = ptr
    return tuple(
        yw.WikiCardRelation(
            relation=rel_type,
            rel_path=verified_by_cid[cid].rel_posix_path,
            start_line=verified_by_cid[cid].start_line,
            end_line=verified_by_cid[cid].end_line,
            source_hash=verified_by_cid[cid].source_hash,
        )
        for rel_type, cid in relation_specs
    )


def validate_wiki_slug_or_raise(slug: str) -> str:
    """Validate a wiki card slug and convert `ValueError` into typed `YawRuntimeError('INVALID_INPUT', ...)`."""
    try:
        return yw.validate_wiki_slug(slug)
    except ValueError as exc:
        raise YawRuntimeError("INVALID_INPUT", str(exc)) from exc


def validate_wiki_card_args(
    slug: str,
    title: str,
    body: str,
    source_chunk_ids: Sequence[int],
    relations: Sequence[Mapping[str, Any]],
    kind: str,
) -> tuple[str, str, str, str, list[int], list[tuple[str, int]]]:
    """Validate wiki card write inputs before disk or SQLite access."""
    clean_slug = validate_wiki_slug_or_raise(slug)
    clean_title = normalize_ast_heading(validate_text_input(title, "Wiki title"))
    if not clean_title:
        raise YawRuntimeError("INVALID_INPUT", "write_wiki_and_sync(): Wiki title must not be empty.")
    clean_body = validate_text_input(body, "Wiki body")
    clean_kind = validate_text_input(kind, "Wiki kind")
    if isinstance(source_chunk_ids, (str, bytes)) or not isinstance(source_chunk_ids, Sequence):
        raise YawRuntimeError(
            "INVALID_INPUT", "write_wiki_and_sync(): source_chunk_ids must be a sequence of positive integers."
        )
    validated_ids = [require_strict_int(c, "source_chunk_ids element", min_value=1) for c in source_chunk_ids]
    relation_specs = _validate_relation_specs(relations)
    return clean_slug, clean_title, clean_body, clean_kind, validated_ids, relation_specs


def resolve_and_write_wiki_card_sync(
    rt: YawRuntime,
    index: RetrievalIndex,
    *,
    clean_slug: str,
    clean_title: str,
    clean_body: str,
    clean_kind: str,
    validated_ids: Sequence[int],
    relation_specs: Sequence[tuple[str, int]],
    db_path: Path,
    corpus_root: Path,
    wiki_root: Path,
    raw_root: Path | None,
) -> tuple[Path, bool]:
    """Verify source/relation receipts on disk and atomically write a wiki card."""
    sources = _resolve_wiki_card_sources(rt, index, validated_ids, db_path, corpus_root, wiki_root, raw_root)
    resolved_relations = _resolve_wiki_card_relations(
        rt, index, relation_specs, db_path, corpus_root, wiki_root, raw_root
    )
    return yw.write_wiki_card(
        wiki_root,
        clean_slug,
        clean_title,
        clean_body,
        sources=sources,
        relations=resolved_relations,
        kind=clean_kind,
    )


async def write_validated_wiki_card(
    rt: YawRuntime,
    *,
    slug: str,
    title: str,
    body: str,
    source_chunk_ids: Sequence[int] = (),
    relations: Sequence[Mapping[str, Any]] = (),
    kind: str = "note",
) -> tuple[str, str, Path, bool]:
    """Validate inputs/sources and persist a Markdown wiki card under `wiki_root`."""
    clean_slug, clean_title, clean_body, clean_kind, validated_ids, relation_specs = validate_wiki_card_args(
        slug, title, body, source_chunk_ids, relations, kind
    )
    ensure_ready(rt)
    if rt.config.wiki_root is None:
        raise YawRuntimeError("INVALID_INPUT", "write_wiki_and_sync(): YawConfig.wiki_root must be configured.")
    db_path, corpus_root, wiki_root = resolve_rt_paths(rt)
    assert wiki_root is not None
    raw_root = resolve_raw_root(rt.config)
    idx = get_retrieval_index(rt)
    expected_rel = make_wiki_rel_path(f"{clean_slug}.md")
    card_path, changed = await asyncio.to_thread(
        resolve_and_write_wiki_card_sync,
        rt,
        idx,
        clean_slug=clean_slug,
        clean_title=clean_title,
        clean_body=clean_body,
        clean_kind=clean_kind,
        validated_ids=validated_ids,
        relation_specs=relation_specs,
        db_path=db_path,
        corpus_root=corpus_root,
        wiki_root=wiki_root,
        raw_root=raw_root,
    )
    return clean_slug, expected_rel, card_path, changed


def _check_wiki_sync_abort(
    rt: YawRuntime, pending: set[str], deadline: float | None, validated_tmo: float | None
) -> BaseException | None:
    if (err := rt.pipeline.error) is not None:
        return err
    if rt.stop_event.is_set() or rt.lifecycle in ("error", "stopping", "stopped"):
        return YawRuntimeError("SHUTTING_DOWN", "Runtime stopped while waiting for wiki scout sync.")
    if deadline is not None and deadline - time.monotonic() <= 0.0:
        return YawRuntimeError(
            "NOT_READY",
            f"Timed out waiting for wiki scout cards to sync after {validated_tmo:.1f}s: {sorted(pending)}",
        )
    return None


async def _wait_sync_event(evt: asyncio.Event, deadline: float | None) -> None:
    if deadline is None:
        await evt.wait()
        return
    remaining = deadline - time.monotonic()
    if remaining <= 0.0:
        return
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(evt.wait(), timeout=remaining)


async def await_wiki_paths_synced(
    rt: YawRuntime,
    expected_rels: Collection[str],
    timeout: float | None,
    wait_evt: asyncio.Event | None = None,
    *,
    raise_on_failure: bool = False,
) -> bool:
    """Await live RetrievalIndex and SQLite fingerprint synchronization for `expected_rels`."""
    pending = set(expected_rels)
    if not pending:
        return True
    db_path, corpus_root, wiki_root = resolve_rt_paths(rt)
    raw_root = resolve_raw_root(rt.config)
    if wiki_root is None and raw_root is None:
        return True
    validated_tmo = validate_optional_timeout(timeout, "timeout")
    deadline = None if validated_tmo is None else time.monotonic() + validated_tmo
    evt = wait_evt or asyncio.Event()
    if wait_evt is None:
        rt.reconcile_waiters.add(evt)

    def _check_batch(rels: tuple[str, ...], snap: RetrievalIndex) -> set[str]:
        conn = get_ro_conn(rt, db_path)
        return {rel for rel in rels if is_wiki_card_synced(conn, snap, rel, corpus_root, wiki_root, raw_root=raw_root)}

    try:
        while pending:
            evt.clear()
            synced_now = await asyncio.to_thread(_check_batch, tuple(pending), get_retrieval_index(rt))
            pending -= synced_now
            with rt.state_lock:
                rt.scout_written_rels -= synced_now
            if not pending:
                return True
            if (err := _check_wiki_sync_abort(rt, pending, deadline, validated_tmo)) is not None:
                if raise_on_failure:
                    raise err
                return False
            await _wait_sync_event(evt, deadline)
        return True
    finally:
        if wait_evt is None:
            rt.reconcile_waiters.discard(evt)


async def _wait_for_path_synced(
    rt: YawRuntime,
    *,
    expected_rel: str,
    changed: bool,
    wait_for_sync: bool,
    sync_timeout: float,
    wait_evt: asyncio.Event,
) -> bool:
    from yaw.pipeline import aupdate_pipeline_once

    if not rt.pipeline.live and changed:
        await aupdate_pipeline_once(rt.pipeline)
        await asyncio.to_thread(reload_retrieval_index, rt)
    if rt.pipeline.live and wait_for_sync:
        return await await_wiki_paths_synced(rt, (expected_rel,), float(sync_timeout), wait_evt)
    db_path, corpus_root, wiki_root = resolve_rt_paths(rt)
    raw_root = resolve_raw_root(rt.config)
    return await asyncio.to_thread(
        lambda: is_wiki_card_synced(
            get_ro_conn(rt, db_path),
            get_retrieval_index(rt),
            expected_rel,
            corpus_root,
            wiki_root,
            raw_root=raw_root,
        )
    )


async def write_wiki_and_sync(
    rt: YawRuntime,
    *,
    slug: str,
    title: str,
    body: str,
    source_chunk_ids: tuple[int, ...] | list[int] = (),
    relations: tuple[dict[str, Any], ...] | list[dict[str, Any]] = (),
    kind: str = "note",
    wait_for_sync: bool = True,
    sync_timeout: float = 30.0,
) -> dict[str, Any]:
    """Validate sources, persist a wiki card under `wiki_root`, and reactively sync `RetrievalIndex`."""
    if not isinstance(wait_for_sync, bool):
        raise YawRuntimeError("INVALID_INPUT", "write_wiki_and_sync(): wait_for_sync must be a bool.")
    validate_optional_timeout(sync_timeout, "write_wiki_and_sync(): sync_timeout", allow_none=False)
    wait_evt = asyncio.Event()
    rt.reconcile_waiters.add(wait_evt)
    try:
        clean_slug, expected_rel, card_path, changed = await write_validated_wiki_card(
            rt,
            slug=slug,
            title=title,
            body=body,
            source_chunk_ids=source_chunk_ids,
            relations=relations,
            kind=kind,
        )
        synced = await _wait_for_path_synced(
            rt,
            expected_rel=expected_rel,
            changed=changed,
            wait_for_sync=wait_for_sync,
            sync_timeout=float(sync_timeout),
            wait_evt=wait_evt,
        )
    finally:
        rt.reconcile_waiters.discard(wait_evt)
    return {
        "slug": clean_slug,
        "rel_path": expected_rel,
        "path": str(card_path),
        "changed": changed,
        "synced": synced,
        "card_queued": not synced,
    }


async def write_raw_and_sync(
    rt: YawRuntime,
    *,
    slug: str,
    title: str,
    body: str,
    kind: str = "note",
    wait_for_sync: bool = False,
    sync_timeout: float = 30.0,
) -> dict[str, Any]:
    """Persist a secret-redacted raw note under `raw_root` and optionally await `RetrievalIndex` sync."""
    if not isinstance(wait_for_sync, bool):
        raise YawRuntimeError("INVALID_INPUT", "write_raw_and_sync(): wait_for_sync must be a bool.")
    validate_optional_timeout(sync_timeout, "write_raw_and_sync(): sync_timeout", allow_none=False)
    clean_slug = validate_wiki_slug_or_raise(slug)
    clean_title = normalize_ast_heading(validate_text_input(title, "Raw title"))
    if not clean_title:
        raise YawRuntimeError("INVALID_INPUT", "write_raw_and_sync(): Raw title must not be empty.")
    clean_body = validate_text_input(body, "Raw body")
    clean_kind = validate_text_input(kind, "Raw kind")
    ensure_ready(rt)
    if (raw_root := resolve_raw_root(rt.config)) is None:
        raise YawRuntimeError("INVALID_INPUT", "write_raw_and_sync(): YawConfig.raw_root must be configured.")
    expected_rel = make_raw_rel_path(f"{clean_slug}.md")
    wait_evt = asyncio.Event()
    rt.reconcile_waiters.add(wait_evt)
    try:
        try:
            note_path, changed = await asyncio.to_thread(
                yw.write_raw_note, raw_root, clean_slug, clean_title, clean_body, kind=clean_kind
            )
        except ValueError as exc:
            raise YawRuntimeError("INVALID_INPUT", str(exc)) from exc
        synced = await _wait_for_path_synced(
            rt,
            expected_rel=expected_rel,
            changed=changed,
            wait_for_sync=wait_for_sync,
            sync_timeout=float(sync_timeout),
            wait_evt=wait_evt,
        )
    finally:
        rt.reconcile_waiters.discard(wait_evt)
    return {
        "slug": clean_slug,
        "rel_path": expected_rel,
        "path": str(note_path),
        "changed": changed,
        "synced": synced,
        "card_queued": not synced,
    }


def list_wiki_entries(rt: YawRuntime) -> list[dict[str, Any]]:
    """Return parsed metadata entries for all active wiki cards under `wiki_root`."""
    ensure_ready(rt)
    if (wiki_root := resolve_wiki_root(rt.config)) is None:
        return []
    return yw.list_wiki_cards(wiki_root)


def read_wiki_entry(rt: YawRuntime, slug: str) -> str:
    """Read LF-normalized Markdown content for a validated wiki card slug under `wiki_root`."""
    clean_slug = validate_wiki_slug_or_raise(slug)
    ensure_ready(rt)
    if (wiki_root := resolve_wiki_root(rt.config)) is None:
        raise YawRuntimeError("INVALID_INPUT", "read_wiki_entry(): YawConfig.wiki_root must be configured.")
    return yw.read_wiki_card(wiki_root, clean_slug)
