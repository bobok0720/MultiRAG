from __future__ import annotations

import json
import hashlib
from pathlib import Path

from .schemas import Document


def stable_doc_id(path: Path, root: Path) -> str:
    rel = path.relative_to(root).as_posix()
    digest = hashlib.sha1(rel.encode("utf-8")).hexdigest()[:12]
    return f"doc_{digest}"


def stable_external_doc_id(value: str) -> str:
    digest = hashlib.sha1(value.encode("utf-8")).hexdigest()[:12]
    return f"doc_{digest}"


def _ingest_jsonl_documents(
    jsonl_path: str,
    *,
    encoding: str,
    id_field: str,
    title_field: str,
    text_field: str,
) -> list[Document]:
    path = Path(jsonl_path).resolve()
    docs: list[Document] = []
    for line in path.read_text(encoding=encoding).splitlines():
        raw = line.strip()
        if not raw:
            continue
        row = json.loads(raw)
        if not isinstance(row, dict):
            continue
        external_id = str(row.get(id_field, "")).strip()
        if not external_id:
            continue
        title = str(row.get(title_field, "")).strip()
        text = str(row.get(text_field, "")).strip()
        if not text:
            continue
        payload = f"{title}\n\n{text}".strip() if title else text
        virtual_path = f"{path.as_posix()}::{external_id}.txt"
        docs.append(
            Document(
                doc_id=stable_external_doc_id(external_id),
                source_path=virtual_path,
                text=payload,
                metadata={
                    "suffix": ".txt",
                    "source_format": "jsonl",
                    "external_doc_id": external_id,
                    "doc_title": title or external_id,
                    "jsonl_path": path.as_posix(),
                },
            )
        )
    return docs


def ingest_documents(
    source_dir: str,
    glob_patterns: list[str],
    encoding: str = "utf-8",
    *,
    source_format: str = "files",
    jsonl_path: str = "",
    jsonl_id_field: str = "_id",
    jsonl_title_field: str = "title",
    jsonl_text_field: str = "text",
) -> list[Document]:
    normalized_format = source_format.strip().lower()
    if normalized_format in {"jsonl", "beir_jsonl", "scifact_jsonl"}:
        target_path = jsonl_path.strip() or source_dir
        return _ingest_jsonl_documents(
            target_path,
            encoding=encoding,
            id_field=jsonl_id_field,
            title_field=jsonl_title_field,
            text_field=jsonl_text_field,
        )

    root = Path(source_dir).resolve()
    files: list[Path] = []
    for pattern in glob_patterns:
        files.extend(root.glob(pattern))

    docs: list[Document] = []
    for path in sorted({p for p in files if p.is_file()}):
        suffix = path.suffix.lower()
        text = ""
        if suffix in {".md", ".txt"}:
            text = path.read_text(encoding=encoding)
        docs.append(
            Document(
                doc_id=stable_doc_id(path, root),
                source_path=str(path),
                text=text,
                metadata={"suffix": suffix},
            )
        )
    return docs
