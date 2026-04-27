from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .schemas import BuildReport, Chunk, Node, TreeProfile, as_dict

try:
    import fcntl  # type: ignore
except Exception:  # pragma: no cover
    fcntl = None


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _write_json(path: Path, payload: Any) -> None:
    _write_json_atomic(path, payload)


@contextmanager
def _file_lock(lock_path: Path) -> Iterator[None]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock_file:
        if fcntl is not None:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def export_chunks_jsonl(path: Path, chunks: list[Chunk]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for chunk in sorted(chunks, key=lambda c: (c.doc_id, c.chunk_index)):
            f.write(json.dumps(as_dict(chunk), ensure_ascii=False) + "\n")


def export_leaf_nodes(path: Path, leaf_nodes: list[Node]) -> None:
    payload = [as_dict(n) for n in sorted(leaf_nodes, key=lambda n: (n.level, n.node_id))]
    _write_json(path, payload)


def export_tree_profile(path: Path, tree: TreeProfile) -> None:
    _write_json(path, as_dict(tree))


def export_build_report(path: Path, report: BuildReport) -> None:
    _write_json(path, as_dict(report))


def export_embeddings(path: Path, payload: list[dict[str, Any]]) -> None:
    _write_json(path, payload)


def export_cluster_points(path: Path, points: list[dict[str, Any]]) -> None:
    _write_json(path, points)


def export_vector_clusters(path: Path, points: list[dict[str, Any]]) -> None:
    _write_json(path, points)


def export_cluster_keyword_profiles(path: Path, profiles: list[dict[str, Any]]) -> None:
    _write_json(path, profiles)


def read_run_index(index_path: Path) -> list[dict[str, Any]]:
    if not index_path.exists():
        return []
    try:
        payload = json.loads(index_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if not isinstance(payload, list):
        return []
    return [item for item in payload if isinstance(item, dict)]


def append_run_index(index_path: Path, run_record: dict[str, Any]) -> list[dict[str, Any]]:
    lock_path = index_path.with_suffix(index_path.suffix + ".lock")
    with _file_lock(lock_path):
        records = read_run_index(index_path)
        records.append(run_record)
        _write_json_atomic(index_path, records)
        return records


def update_latest_pointer(pointer_path: Path, run_record: dict[str, Any]) -> None:
    _write_json_atomic(pointer_path, run_record)
