from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class Document:
    doc_id: str
    source_path: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SectionSpan:
    doc_id: str
    source_path: str
    section_path: list[str]
    text: str
    order_index: int
    doc_title: str = "Document"
    major_section: str = "Document"
    subsection: str = "Document"
    chunk_type: str = "body_paragraph"
    is_appendix: bool = False
    is_reference: bool = False
    is_heading: bool = False


@dataclass(slots=True)
class Chunk:
    chunk_id: str
    doc_id: str
    doc_source_path: str
    section_path: list[str]
    chunk_index: int
    text: str
    token_count: int
    prev_chunk_id: str | None
    next_chunk_id: str | None
    doc_title: str = "Document"
    major_section: str = "Document"
    subsection: str = "Document"
    chunk_type: str = "body_paragraph"
    is_appendix: bool = False
    is_reference: bool = False
    is_heading: bool = False
    retrieval_priority: str = "normal"
    index_tier: str = "primary"


@dataclass(slots=True)
class Node:
    node_id: str
    level: int
    parent_id: str | None
    children_ids: list[str]
    summary: str
    keywords: list[str]
    centroid_vector: list[float]
    representative_chunk_ids: list[str]
    chunk_count: int
    doc_count: int
    cohesion_score: float
    prototype_label: str = ""
    prototype_summary: str = ""
    prototype_keywords: list[str] = field(default_factory=list)
    prototype_embedding: list[float] = field(default_factory=list)
    prototype_chunk_ids: list[str] = field(default_factory=list)
    medoid_chunk_id: str = ""
    medoid_vector: list[float] = field(default_factory=list)
    prototype_central_chunk_ids: list[str] = field(default_factory=list)
    prototype_diverse_chunk_ids: list[str] = field(default_factory=list)


@dataclass(slots=True)
class TreeProfile:
    root_node_id: str
    levels: int
    nodes: list[Node]
    stats: dict[str, Any]


@dataclass(slots=True)
class BuildReport:
    document_count: int
    chunk_count: int
    embedding_count: int
    embedding_dimensions: int
    leaf_count: int
    node_count: int
    tree_levels: int
    leaf_size_distribution: dict[str, int]
    embedding_cache_hits: int
    embedding_cache_misses: int
    bertopic_stats: dict[str, Any]
    timings: dict[str, float]
    integrity_checks: dict[str, bool]
    run_id: str = ""
    paper_slug: str = ""
    source_path: str = ""
    run_type: str = "document"
    embedding_model: str = ""
    created_at: str = ""
    warnings: list[str] = field(default_factory=list)


def as_dict(model: Any) -> dict[str, Any]:
    return asdict(model)
