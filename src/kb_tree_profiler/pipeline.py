from __future__ import annotations

import hashlib
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .chunker import build_chunks
from .cluster_keywords import build_all_cluster_keyword_profiles
from .config import Config
from .embedder import CachedEmbedder, make_embedding_backend, resolve_embedding_model_name
from .exporters import (
    append_run_index,
    export_build_report,
    export_cluster_keyword_profiles,
    export_cluster_points,
    export_chunks_jsonl,
    export_embeddings,
    export_leaf_nodes,
    export_tree_profile,
    export_vector_clusters,
    read_run_index,
    update_latest_pointer,
)
from .ingest import ingest_documents
from .leaf_builder import LeafBuildResult, build_leaf_nodes
from .parser import parse_documents
from .schemas import BuildReport, Chunk, Document, Node, TreeProfile
from .tree_builder import build_tree

LEGACY_DEFAULT_EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"


@dataclass(slots=True)
class PreparedDocumentRun:
    doc: Document
    chunks: list[Chunk]
    profile_chunks: list[Chunk]
    embeddings: list[list[float]]
    leaf_result: LeafBuildResult
    chunk_type_distribution: dict[str, int]
    profile_chunk_type_distribution: dict[str, int]
    profile_fallback_used: bool
    timings: dict[str, float]
    warnings: list[str]
    embedding_cache_hits: int
    embedding_cache_misses: int


def _is_virtual_jsonl_source_path(path: str) -> bool:
    lowered = path.strip().lower()
    return ".jsonl::" in lowered and lowered.endswith(".txt")


def _max_allowed_tokens(chunk: Chunk, chunk_cfg: dict[str, Any]) -> int:
    if _is_virtual_jsonl_source_path(chunk.doc_source_path):
        return max(int(chunk_cfg.get("max_tokens_per_chunk", 400)), chunk.token_count)
    if chunk.chunk_type == "tables":
        return int(chunk_cfg.get("table_max_tokens", chunk_cfg.get("max_tokens_per_chunk", 400)))
    if chunk.chunk_type == "figures_captions":
        return int(chunk_cfg.get("caption_max_tokens", 140))
    if chunk.chunk_type == "references":
        return int(chunk_cfg.get("reference_max_tokens", 160))
    if chunk.chunk_type == "code_pseudocode":
        return int(chunk_cfg.get("code_max_tokens", 260))
    if chunk.chunk_type == "heading":
        return int(chunk_cfg.get("heading_max_tokens", 80))
    return int(chunk_cfg.get("prose_target_max_tokens", chunk_cfg.get("max_tokens_per_chunk", 400)))


def _assert_chunk_integrity(chunks: list[Chunk], chunk_cfg: dict[str, Any]) -> bool:
    by_doc: dict[str, list[Chunk]] = defaultdict(list)
    for chunk in chunks:
        by_doc[chunk.doc_id].append(chunk)
        if chunk.token_count > _max_allowed_tokens(chunk, chunk_cfg):
            return False
        if not chunk.section_path:
            return False
        if not chunk.chunk_type:
            return False

    for _, seq in by_doc.items():
        seq = sorted(seq, key=lambda c: c.chunk_index)
        for i, chunk in enumerate(seq):
            if chunk.chunk_index != i:
                return False
            if i == 0 and chunk.prev_chunk_id is not None:
                return False
            if i > 0 and chunk.prev_chunk_id != seq[i - 1].chunk_id:
                return False
            if i == len(seq) - 1 and chunk.next_chunk_id is not None:
                return False
            if i < len(seq) - 1 and chunk.next_chunk_id != seq[i + 1].chunk_id:
                return False
    return True


def _assert_tree_integrity(nodes: list[Node]) -> bool:
    if not nodes:
        return False
    node_map = {n.node_id: n for n in nodes}
    roots = [n for n in nodes if n.parent_id is None]
    if len(roots) != 1:
        return False
    for node in nodes:
        if node.parent_id is not None and node.parent_id not in node_map:
            return False
        if node.chunk_count < 0 or node.doc_count < 0:
            return False
        required = [
            node.node_id,
            node.children_ids,
            node.summary,
            node.keywords,
            node.centroid_vector,
            node.representative_chunk_ids,
        ]
        if any(x is None for x in required):
            return False
    return True


def _section_matches(chunk: Chunk, section_keywords: list[str]) -> bool:
    haystack = f"{chunk.major_section} {chunk.subsection}".lower()
    return any(key in haystack for key in section_keywords)


def _select_profile_chunks(chunks: list[Chunk], chunk_cfg: dict[str, Any]) -> tuple[list[Chunk], bool]:
    include_types = set(
        chunk_cfg.get(
            "profile_chunk_types",
            ["body_paragraph", "tables", "figures_captions", "code_pseudocode", "heading"],
        )
    )
    include_appendix = bool(chunk_cfg.get("include_appendix_in_profile", False))
    exclude_references = bool(chunk_cfg.get("exclude_references_from_profile", True))
    section_keywords = [str(x).lower() for x in chunk_cfg.get("profile_sections", []) if str(x).strip()]

    selected: list[Chunk] = []
    for chunk in chunks:
        if chunk.chunk_type not in include_types:
            continue
        if chunk.index_tier == "low_priority":
            continue
        if exclude_references and (chunk.is_reference or chunk.chunk_type == "references"):
            continue
        if not include_appendix and chunk.is_appendix:
            continue
        if section_keywords and not chunk.is_heading and not _section_matches(chunk, section_keywords):
            continue
        selected.append(chunk)

    if selected:
        return selected, False

    fallback = [
        c
        for c in chunks
        if not (c.is_reference or c.chunk_type == "references") and c.index_tier in {"primary", "secondary"}
    ]
    return fallback if fallback else chunks, True


def _slugify(value: str) -> str:
    lowered = value.strip().lower()
    lowered = re.sub(r"[^a-z0-9]+", "-", lowered)
    lowered = re.sub(r"-+", "-", lowered).strip("-")
    return lowered or "paper"


def _make_run_id(
    paper_slug: str,
    created_at: datetime,
    runs_dir: Path,
    seen_run_ids: set[str],
    source_path: str,
) -> str:
    stamp = created_at.strftime("%Y%m%d-%H%M%S")
    base = f"{stamp}--{paper_slug}"
    run_id = base
    if run_id in seen_run_ids or (runs_dir / run_id).exists():
        suffix = hashlib.sha1(f"{source_path}|{created_at.isoformat()}".encode("utf-8")).hexdigest()[:8]
        run_id = f"{base}-{suffix}"
    seen_run_ids.add(run_id)
    return run_id


def _normalize_source_path(path: str) -> str:
    try:
        return str(Path(path).resolve())
    except Exception:
        return path


def _normalize_embedding_model(model_name: Any) -> str:
    if not isinstance(model_name, str):
        return ""
    return model_name.strip()


def _normalize_run_type(value: Any) -> str:
    if not isinstance(value, str):
        return "document"
    normalized = value.strip().lower()
    return normalized if normalized in {"document", "corpus"} else "document"


def _normalize_input_fingerprint(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip()


def _latest_success_by_scope_and_model(index_records: list[dict[str, Any]]) -> dict[tuple[str, str, str, str], dict[str, Any]]:
    out: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for record in index_records:
        if record.get("status") != "success":
            continue
        source = record.get("source_path")
        if not isinstance(source, str) or not source.strip():
            continue
        run_type = _normalize_run_type(record.get("run_type"))
        input_fingerprint = _normalize_input_fingerprint(record.get("input_fingerprint"))
        embedding_model = _normalize_embedding_model(record.get("embedding_model")) or "__unknown__"
        key = (run_type, _normalize_source_path(source), embedding_model, input_fingerprint)
        prev = out.get(key)
        if prev is None:
            out[key] = record
            continue
        prev_created = str(prev.get("created_at", ""))
        cur_created = str(record.get("created_at", ""))
        if cur_created >= prev_created:
            out[key] = record
    return out


def _project_embeddings_2d(vectors: list[list[float]]) -> np.ndarray:
    if not vectors:
        return np.zeros((0, 2), dtype=float)

    arr = np.asarray(vectors, dtype=float)
    if arr.ndim != 2:
        arr = np.reshape(arr, (arr.shape[0], -1))
    if arr.shape[1] == 0:
        return np.zeros((arr.shape[0], 2), dtype=float)

    centered = arr - arr.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    axis_count = int(min(2, vh.shape[0]))
    if axis_count == 0:
        return np.zeros((arr.shape[0], 2), dtype=float)

    projected = centered @ vh[:axis_count].T
    if axis_count < 2:
        projected = np.pad(projected, ((0, 0), (0, 2 - axis_count)), mode="constant")
    return projected[:, :2]


def _project_embeddings_umap_2d(vectors: list[list[float]], umap_cfg: dict[str, Any]) -> np.ndarray:
    arr = np.asarray(vectors, dtype=float)
    if arr.size == 0:
        return np.zeros((0, 2), dtype=float)
    if arr.ndim != 2:
        arr = np.reshape(arr, (arr.shape[0], -1))
    if arr.shape[0] < 3:
        return _project_embeddings_2d(vectors)

    try:
        from umap import UMAP

        n_neighbors = int(umap_cfg.get("n_neighbors", 15))
        n_neighbors = max(2, min(n_neighbors, arr.shape[0] - 1))
        umap_model = UMAP(
            n_neighbors=n_neighbors,
            n_components=2,
            min_dist=umap_cfg.get("min_dist", 0.0),
            metric=umap_cfg.get("metric", "cosine"),
            random_state=42,
        )
        projected = umap_model.fit_transform(arr)
        projected = np.asarray(projected, dtype=float)
        if projected.shape[1] < 2:
            projected = np.pad(projected, ((0, 0), (0, 2 - projected.shape[1])), mode="constant")
        return projected[:, :2]
    except Exception:
        return _project_embeddings_2d(vectors)


def _build_cluster_points(
    profile_chunks: list[Chunk],
    embeddings: list[list[float]],
    leaf_nodes: list[Node],
    clusters: list[list[int]],
    umap_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    projected = _project_embeddings_umap_2d(embeddings, umap_cfg=umap_cfg)
    points: list[dict[str, Any]] = []

    for cluster_index, (node, cluster_indices) in enumerate(zip(leaf_nodes, clusters, strict=True)):
        central_ids = set(node.prototype_central_chunk_ids)
        diverse_ids = set(node.prototype_diverse_chunk_ids)
        prototype_ids = set(node.prototype_chunk_ids)
        for chunk_idx in cluster_indices:
            if chunk_idx < 0 or chunk_idx >= len(profile_chunks):
                continue
            chunk = profile_chunks[chunk_idx]
            point = projected[chunk_idx]
            role = "member"
            if chunk.chunk_id in central_ids:
                role = "central"
            elif chunk.chunk_id in diverse_ids:
                role = "diverse"
            elif chunk.chunk_id in prototype_ids:
                role = "prototype"
            points.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "leaf_node_id": node.node_id,
                    "cluster_index": cluster_index,
                    "x": float(point[0]),
                    "y": float(point[1]),
                    "doc_id": chunk.doc_id,
                    "doc_title": chunk.doc_title,
                    "doc_source_path": chunk.doc_source_path,
                    "chunk_type": chunk.chunk_type,
                    "is_medoid": chunk.chunk_id == node.medoid_chunk_id,
                    "is_prototype_member": chunk.chunk_id in prototype_ids,
                    "prototype_role": role,
                }
            )

    points.sort(key=lambda item: (str(item["leaf_node_id"]), str(item["chunk_id"])))
    return points


def _leaf_node_ids_by_chunk_index(clusters: list[list[int]], leaf_nodes: list[Node], size: int) -> list[str]:
    out = [""] * size
    for node, cluster_indices in zip(leaf_nodes, clusters, strict=True):
        for chunk_idx in cluster_indices:
            if 0 <= chunk_idx < size:
                out[chunk_idx] = node.node_id
    return out


def _build_vector_clusters(
    profile_chunks: list[Chunk],
    embeddings: list[list[float]],
    topic_assignments: list[int],
    umap_cfg: dict[str, Any],
    leaf_nodes: list[Node] | None = None,
    clusters: list[list[int]] | None = None,
) -> list[dict[str, Any]]:
    projected = _project_embeddings_umap_2d(embeddings, umap_cfg=umap_cfg)
    points: list[dict[str, Any]] = []
    leaf_node_ids = [""] * len(profile_chunks)
    if leaf_nodes is not None and clusters is not None:
        leaf_node_ids = _leaf_node_ids_by_chunk_index(clusters, leaf_nodes, len(profile_chunks))

    max_len = min(len(profile_chunks), len(topic_assignments), projected.shape[0])
    for idx in range(max_len):
        point = projected[idx]
        chunk = profile_chunks[idx]
        points.append(
            {
                "vector_id": f"vec_{idx:06d}",
                "topic_id": int(topic_assignments[idx]),
                "x": float(point[0]),
                "y": float(point[1]),
                "embedding_index": idx,
                "source_chunk_id": chunk.chunk_id,
                "leaf_node_id": leaf_node_ids[idx] or None,
                "doc_id": chunk.doc_id,
                "doc_title": chunk.doc_title,
                "doc_source_path": chunk.doc_source_path,
            }
        )

    points.sort(key=lambda item: int(item["embedding_index"]))
    return points


def _build_embedding_rows(
    profile_chunks: list[Chunk],
    embeddings: list[list[float]],
    topic_assignments: list[int],
    leaf_nodes: list[Node] | None = None,
    clusters: list[list[int]] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    leaf_node_ids = [""] * len(profile_chunks)
    if leaf_nodes is not None and clusters is not None:
        leaf_node_ids = _leaf_node_ids_by_chunk_index(clusters, leaf_nodes, len(profile_chunks))

    max_len = min(len(profile_chunks), len(topic_assignments), len(embeddings))
    for idx in range(max_len):
        chunk = profile_chunks[idx]
        rows.append(
            {
                "embedding_index": idx,
                "chunk_id": chunk.chunk_id,
                "topic_id": int(topic_assignments[idx]),
                "leaf_node_id": leaf_node_ids[idx] or None,
                "doc_id": chunk.doc_id,
                "doc_title": chunk.doc_title,
                "doc_source_path": chunk.doc_source_path,
                "vector": [float(value) for value in embeddings[idx]],
            }
        )

    rows.sort(key=lambda item: int(item["embedding_index"]))
    return rows


def _copy_node(node: Node, *, parent_id: str | None = None) -> Node:
    return Node(
        node_id=node.node_id,
        level=node.level,
        parent_id=parent_id,
        children_ids=list(node.children_ids),
        summary=node.summary,
        keywords=list(node.keywords),
        centroid_vector=list(node.centroid_vector),
        representative_chunk_ids=list(node.representative_chunk_ids),
        chunk_count=node.chunk_count,
        doc_count=node.doc_count,
        cohesion_score=node.cohesion_score,
        prototype_label=node.prototype_label,
        prototype_summary=node.prototype_summary,
        prototype_keywords=list(node.prototype_keywords),
        prototype_embedding=list(node.prototype_embedding),
        prototype_chunk_ids=list(node.prototype_chunk_ids),
        medoid_chunk_id=node.medoid_chunk_id,
        medoid_vector=list(node.medoid_vector),
        prototype_central_chunk_ids=list(node.prototype_central_chunk_ids),
        prototype_diverse_chunk_ids=list(node.prototype_diverse_chunk_ids),
    )


def _copy_leaf_nodes(nodes: list[Node]) -> list[Node]:
    return [_copy_node(node, parent_id=None) for node in nodes]


def _collect_leaf_chunk_context(leaf_nodes: list[Node], chunk_by_id: dict[str, Chunk]) -> tuple[dict[str, str], dict[str, set[str]]]:
    child_text_map: dict[str, str] = {}
    node_doc_map: dict[str, set[str]] = {}
    for node in leaf_nodes:
        docs_for_node = {chunk_by_id[cid].doc_id for cid in node.children_ids if cid in chunk_by_id}
        text_parts = [chunk_by_id[cid].text for cid in node.children_ids if cid in chunk_by_id]
        node_doc_map[node.node_id] = docs_for_node
        child_text_map[node.node_id] = "\n".join(text_parts[:5])
    return child_text_map, node_doc_map


def _collect_leaf_summary_context(leaf_nodes: list[Node], chunk_by_id: dict[str, Chunk]) -> tuple[dict[str, str], dict[str, set[str]]]:
    child_text_map: dict[str, str] = {}
    node_doc_map: dict[str, set[str]] = {}
    for node in leaf_nodes:
        docs_for_node = {chunk_by_id[cid].doc_id for cid in node.children_ids if cid in chunk_by_id}
        node_doc_map[node.node_id] = docs_for_node
        child_text_map[node.node_id] = node.prototype_summary or node.summary
    return child_text_map, node_doc_map


def _node_descendant_chunk_ids(nodes: list[Node], chunk_by_id: dict[str, Chunk]) -> dict[str, list[str]]:
    node_by_id = {node.node_id: node for node in nodes}
    memo: dict[str, list[str]] = {}

    def collect(node_id: str) -> list[str]:
        if node_id in memo:
            return memo[node_id]
        node = node_by_id[node_id]
        out: list[str] = []
        for child_id in node.children_ids:
            if child_id in chunk_by_id:
                out.append(child_id)
            elif child_id in node_by_id:
                out.extend(collect(child_id))
        memo[node_id] = list(dict.fromkeys(out))
        return memo[node_id]

    return {node.node_id: collect(node.node_id) for node in nodes}


def _cluster_level_label(node: Node) -> str:
    return "child" if node.level <= 0 else "parent"


def _build_cluster_keyword_payloads(nodes: list[Node], chunk_by_id: dict[str, Chunk]) -> list[dict[str, Any]]:
    descendant_map = _node_descendant_chunk_ids(nodes, chunk_by_id)
    payloads: list[dict[str, Any]] = []
    for node in nodes:
        member_chunks = [chunk_by_id[chunk_id] for chunk_id in descendant_map.get(node.node_id, []) if chunk_id in chunk_by_id]
        centroid = node.centroid_vector or node.prototype_embedding or node.medoid_vector
        payloads.append(
            {
                "cluster_id": node.node_id,
                "level": _cluster_level_label(node),
                "centroid_embedding": list(centroid),
                "member_chunks": member_chunks,
            }
        )
    return payloads


def _apply_cluster_keyword_profiles(nodes: list[Node], profiles: list[dict[str, Any]]) -> None:
    profile_by_id = {
        str(profile.get("cluster_id")): profile
        for profile in profiles
        if isinstance(profile, dict) and isinstance(profile.get("cluster_id"), str)
    }
    for node in nodes:
        profile = profile_by_id.get(node.node_id)
        if profile is None:
            continue
        top_keyphrases = [str(value) for value in profile.get("top_keyphrases", []) if str(value).strip()]
        label = str(profile.get("label", "")).strip()
        if top_keyphrases:
            node.keywords = list(top_keyphrases)
            node.prototype_keywords = list(top_keyphrases)
        if label:
            node.prototype_label = label


def _build_tree_from_leaf_nodes(
    leaf_nodes: list[Node],
    child_text_map: dict[str, str],
    node_doc_map: dict[str, set[str]],
    node_chunk_map: dict[str, list[str]],
    chunk_by_id: dict[str, Chunk],
    chunk_vector_by_id: dict[str, np.ndarray],
    cfg: dict[str, Any],
    embed_texts: Any,
    summary_cfg: dict[str, Any] | None = None,
) -> tuple[list[Node], dict[str, Any]]:
    return build_tree(
        leaf_nodes,
        child_text_map=child_text_map,
        node_doc_map=node_doc_map,
        node_chunk_map=node_chunk_map,
        chunk_by_id=chunk_by_id,
        chunk_vector_by_id=chunk_vector_by_id,
        cfg=cfg,
        embed_texts=embed_texts,
        summary_cfg=summary_cfg,
    )


def _tree_levels(nodes: list[Node]) -> int:
    return max(n.level for n in nodes) + 1 if nodes else 0


def _build_tree_profile(nodes: list[Node], stats: dict[str, Any]) -> TreeProfile:
    root = next(n for n in nodes if n.parent_id is None)
    return TreeProfile(
        root_node_id=root.node_id,
        levels=_tree_levels(nodes),
        nodes=sorted(nodes, key=lambda n: (n.level, n.node_id)),
        stats=stats,
    )


def _chunk_type_pools(chunks: list[Chunk]) -> dict[str, list[str]]:
    pools: dict[str, list[str]] = defaultdict(list)
    for chunk in chunks:
        pools[chunk.chunk_type].append(chunk.chunk_id)
    return dict(pools)


def _chunk_embedding_text(chunk: Chunk) -> str:
    title = str(chunk.doc_title).strip()
    text = str(chunk.text).strip()
    if title and text:
        return f"{title}\n\n{text}"
    return title or text


def _make_embedder(config: Config, embedding_model: str) -> CachedEmbedder:
    return CachedEmbedder(
        make_embedding_backend(config.embedding, model_name=embedding_model),
        cache_path=config.embedding["cache_path"],
        batch_size=int(config.embedding.get("batch_size", 16)),
    )


def _prepare_document_run(
    doc: Document,
    config: Config,
    embedder: CachedEmbedder,
) -> PreparedDocumentRun:
    timings: dict[str, float] = {}
    warnings: list[str] = []

    t0 = time.perf_counter()
    spans = parse_documents([doc])
    timings["parse"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    chunks = build_chunks(
        spans,
        max_tokens_per_chunk=int(config.chunking.get("max_tokens_per_chunk", 400)),
        tokenizer=config.chunking.get("tokenizer", "cl100k_base"),
        min_tokens_per_chunk=int(config.chunking.get("min_tokens_per_chunk", 40)),
        tiny_fragment_tokens=int(config.chunking.get("tiny_fragment_tokens", 35)),
        prose_overlap_tokens=int(config.chunking.get("prose_overlap_tokens", 20)),
        prose_target_min_tokens=int(config.chunking.get("prose_target_min_tokens", 120)),
        prose_target_max_tokens=int(config.chunking.get("prose_target_max_tokens", 220)),
        table_max_tokens=int(config.chunking.get("table_max_tokens", 450)),
        caption_max_tokens=int(config.chunking.get("caption_max_tokens", 140)),
        reference_max_tokens=int(config.chunking.get("reference_max_tokens", 160)),
        code_max_tokens=int(config.chunking.get("code_max_tokens", 260)),
        heading_max_tokens=int(config.chunking.get("heading_max_tokens", 80)),
    )
    timings["chunk"] = time.perf_counter() - t0

    if not chunks:
        raise ValueError("Chunking produced zero chunks.")

    chunk_type_distribution = dict(Counter(c.chunk_type for c in chunks))

    profile_chunks, profile_fallback_used = _select_profile_chunks(chunks, config.chunking)
    if profile_fallback_used:
        warnings.append("Profile section filter matched no chunks; fallback routing used.")
    if not profile_chunks:
        raise ValueError("No chunks selected for tree profile construction.")

    before_hits = embedder.stats.hits
    before_misses = embedder.stats.misses
    t0 = time.perf_counter()
    embeddings = embedder.embed_texts([_chunk_embedding_text(c) for c in profile_chunks])
    timings["embed"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    leaf_result = build_leaf_nodes(
        profile_chunks,
        embeddings,
        config.bertopic,
        embedder.embed_texts,
        config.summarization,
    )
    timings["leaf_build"] = time.perf_counter() - t0

    return PreparedDocumentRun(
        doc=doc,
        chunks=chunks,
        profile_chunks=profile_chunks,
        embeddings=embeddings,
        leaf_result=leaf_result,
        chunk_type_distribution=chunk_type_distribution,
        profile_chunk_type_distribution=dict(Counter(c.chunk_type for c in profile_chunks)),
        profile_fallback_used=profile_fallback_used,
        timings=timings,
        warnings=warnings,
        embedding_cache_hits=embedder.stats.hits - before_hits,
        embedding_cache_misses=embedder.stats.misses - before_misses,
    )


def _build_document_run(
    prepared: PreparedDocumentRun,
    config: Config,
    embedding_model: str,
    run_id: str,
    paper_slug: str,
    created_at: str,
    output_dir: Path,
    embed_texts: Any,
) -> dict[str, Any]:
    warnings = list(prepared.warnings)
    chunk_ok = _assert_chunk_integrity(prepared.chunks, config.chunking)
    if not chunk_ok:
        warnings.append("Chunk integrity check failed.")

    leaf_nodes = _copy_leaf_nodes(prepared.leaf_result.leaf_nodes)
    chunk_by_id = {c.chunk_id: c for c in prepared.profile_chunks}
    child_text_map, node_doc_map = _collect_leaf_chunk_context(leaf_nodes, chunk_by_id)
    node_chunk_map = {node.node_id: [cid for cid in node.children_ids if cid in chunk_by_id] for node in leaf_nodes}
    chunk_vector_by_id = {
        chunk.chunk_id: np.asarray(vector, dtype=float)
        for chunk, vector in zip(prepared.profile_chunks, prepared.embeddings, strict=True)
    }

    t0 = time.perf_counter()
    all_nodes, tree_stats = _build_tree_from_leaf_nodes(
        leaf_nodes,
        child_text_map=child_text_map,
        node_doc_map=node_doc_map,
        node_chunk_map=node_chunk_map,
        chunk_by_id=chunk_by_id,
        chunk_vector_by_id=chunk_vector_by_id,
        cfg=config.bertopic,
        embed_texts=embed_texts,
        summary_cfg=config.summarization,
    )
    tree_build_seconds = time.perf_counter() - t0

    tree_ok = _assert_tree_integrity(all_nodes)
    if not tree_ok:
        warnings.append("Tree integrity check failed.")

    t0 = time.perf_counter()
    cluster_keyword_profiles = [
        profile.to_dict()
        for profile in build_all_cluster_keyword_profiles(
            _build_cluster_keyword_payloads(all_nodes, chunk_by_id),
            config.cluster_keywords,
            embed_texts=embed_texts,
        )
    ]
    keyword_profile_seconds = time.perf_counter() - t0
    _apply_cluster_keyword_profiles(all_nodes, cluster_keyword_profiles)

    tree_profile = _build_tree_profile(
        all_nodes,
        stats={
            "document_count": 1,
            "chunk_count": len(prepared.chunks),
            "profile_chunk_count": len(prepared.profile_chunks),
            "leaf_count": len(leaf_nodes),
            "node_count": len(all_nodes),
            "cluster_keyword_profile_count": len(cluster_keyword_profiles),
            **tree_stats,
        },
    )

    report = BuildReport(
        document_count=1,
        chunk_count=len(prepared.chunks),
        embedding_count=len(prepared.embeddings),
        embedding_dimensions=len(prepared.embeddings[0]) if prepared.embeddings else 0,
        leaf_count=len(leaf_nodes),
        node_count=len(all_nodes),
        tree_levels=tree_profile.levels,
        leaf_size_distribution=dict(Counter(str(n.chunk_count) for n in leaf_nodes)),
        embedding_cache_hits=prepared.embedding_cache_hits,
        embedding_cache_misses=prepared.embedding_cache_misses,
        bertopic_stats={
            **prepared.leaf_result.stats,
            **tree_stats,
            "chunk_type_distribution": prepared.chunk_type_distribution,
            "profile_chunk_type_distribution": prepared.profile_chunk_type_distribution,
            "profile_chunk_count": len(prepared.profile_chunks),
            "profile_fallback_used": prepared.profile_fallback_used,
            "cluster_keyword_profile_count": len(cluster_keyword_profiles),
        },
        timings={**prepared.timings, "tree_build": tree_build_seconds, "keyword_profiles": keyword_profile_seconds},
        integrity_checks={"chunk_integrity": chunk_ok, "tree_integrity": tree_ok},
        run_id=run_id,
        paper_slug=paper_slug,
        source_path=prepared.doc.source_path,
        run_type="document",
        embedding_model=embedding_model,
        created_at=created_at,
        warnings=warnings,
    )

    export_chunks_jsonl(output_dir / config.output["chunks_file"], prepared.chunks)
    export_leaf_nodes(output_dir / config.output["leaf_nodes_file"], leaf_nodes)
    export_tree_profile(output_dir / config.output["tree_profile_file"], tree_profile)
    export_build_report(output_dir / config.output["build_report_file"], report)
    export_embeddings(
        output_dir / config.output["embeddings_file"],
        _build_embedding_rows(
            profile_chunks=prepared.profile_chunks,
            embeddings=prepared.embeddings,
            topic_assignments=prepared.leaf_result.topic_assignments,
            leaf_nodes=leaf_nodes,
            clusters=prepared.leaf_result.clusters,
        ),
    )
    export_cluster_points(
        output_dir / config.output["cluster_points_file"],
        _build_cluster_points(
            prepared.profile_chunks,
            prepared.embeddings,
            leaf_nodes,
            prepared.leaf_result.clusters,
            umap_cfg=config.bertopic.get("umap", {}),
        ),
    )
    export_vector_clusters(
        output_dir / config.output["vector_clusters_file"],
        _build_vector_clusters(
            profile_chunks=prepared.profile_chunks,
            embeddings=prepared.embeddings,
            topic_assignments=prepared.leaf_result.topic_assignments,
            umap_cfg=config.bertopic.get("umap", {}),
            leaf_nodes=leaf_nodes,
            clusters=prepared.leaf_result.clusters,
        ),
    )
    export_cluster_keyword_profiles(
        output_dir / config.output["cluster_keywords_file"],
        cluster_keyword_profiles,
    )

    return {
        "run_id": run_id,
        "paper_slug": paper_slug,
        "source_path": prepared.doc.source_path,
        "output_dir": str(output_dir),
        "status": "success",
        "created_at": created_at,
        "run_type": "document",
        "document_count": 1,
        "embedding_model": embedding_model,
        "chunks": prepared.chunks,
        "profile_chunks": prepared.profile_chunks,
        "leaf_nodes": leaf_nodes,
        "nodes": all_nodes,
        "tree_profile": tree_profile,
        "report": report,
        "cluster_keyword_profiles": cluster_keyword_profiles,
        "chunk_type_pools": _chunk_type_pools(prepared.chunks),
    }


def _corpus_input_fingerprint(docs: list[Document]) -> str:
    normalized_paths = sorted(_normalize_source_path(doc.source_path) for doc in docs)
    payload = "|".join(normalized_paths).encode("utf-8")
    return hashlib.sha1(payload).hexdigest()[:16]


def _resolve_corpus_identity(config: Config) -> tuple[str, str]:
    corpus_cfg = config.output.get("corpus", {})
    label = str(corpus_cfg.get("label", "")).strip()
    slug_raw = str(corpus_cfg.get("slug", "")).strip()
    slug = _slugify(slug_raw) if slug_raw else ""
    if not slug:
        base_name = Path(str(config.input.get("source_dir", ""))).resolve().name or "knowledge-base"
        if label:
            slug = _slugify(label)
        else:
            slug = _slugify(f"{base_name}-corpus")
    display_name = label or slug
    return slug, display_name


def _build_corpus_leaf_inputs(
    prepared_docs: list[PreparedDocumentRun],
    *,
    cfg: dict[str, Any],
    embed_texts: Any,
    summary_cfg: dict[str, Any] | None = None,
) -> tuple[LeafBuildResult, list[Chunk], list[list[float]]]:
    corpus_profile_chunks: list[Chunk] = []
    corpus_embeddings: list[list[float]] = []
    for prepared in prepared_docs:
        corpus_profile_chunks.extend(prepared.profile_chunks)
        corpus_embeddings.extend(prepared.embeddings)
    corpus_leaf_result = build_leaf_nodes(
        corpus_profile_chunks,
        corpus_embeddings,
        cfg,
        embed_texts,
        summary_cfg=summary_cfg,
    )
    return corpus_leaf_result, corpus_profile_chunks, corpus_embeddings


def _build_corpus_run(
    prepared_docs: list[PreparedDocumentRun],
    config: Config,
    embedding_model: str,
    run_id: str,
    paper_slug: str,
    created_at: str,
    source_path: str,
    input_fingerprint: str,
    output_dir: Path,
    embed_texts: Any,
) -> dict[str, Any]:
    if not prepared_docs:
        raise ValueError("Corpus run requires at least one prepared document.")

    leaf_t0 = time.perf_counter()
    corpus_leaf_result, corpus_profile_chunks, corpus_embeddings = _build_corpus_leaf_inputs(
        prepared_docs,
        cfg=config.bertopic,
        embed_texts=embed_texts,
        summary_cfg=config.summarization,
    )
    leaf_build_seconds = time.perf_counter() - leaf_t0
    corpus_leaf_nodes = _copy_leaf_nodes(corpus_leaf_result.leaf_nodes)
    corpus_clusters = corpus_leaf_result.clusters
    corpus_topic_assignments = corpus_leaf_result.topic_assignments
    corpus_chunks = [chunk for prepared in prepared_docs for chunk in prepared.chunks]
    chunk_by_id = {c.chunk_id: c for c in corpus_profile_chunks}
    child_text_map, node_doc_map = _collect_leaf_summary_context(corpus_leaf_nodes, chunk_by_id)
    node_chunk_map = {node.node_id: [cid for cid in node.children_ids if cid in chunk_by_id] for node in corpus_leaf_nodes}
    chunk_vector_by_id = {
        chunk.chunk_id: np.asarray(vector, dtype=float)
        for chunk, vector in zip(corpus_profile_chunks, corpus_embeddings, strict=True)
    }

    t0 = time.perf_counter()
    all_nodes, tree_stats = _build_tree_from_leaf_nodes(
        corpus_leaf_nodes,
        child_text_map=child_text_map,
        node_doc_map=node_doc_map,
        node_chunk_map=node_chunk_map,
        chunk_by_id=chunk_by_id,
        chunk_vector_by_id=chunk_vector_by_id,
        cfg=config.bertopic,
        embed_texts=embed_texts,
        summary_cfg=config.summarization,
    )
    tree_build_seconds = time.perf_counter() - t0

    chunk_ok = _assert_chunk_integrity(corpus_chunks, config.chunking)
    tree_ok = _assert_tree_integrity(all_nodes)
    warnings = [warning for prepared in prepared_docs for warning in prepared.warnings]
    if not chunk_ok:
        warnings.append("Chunk integrity check failed.")
    if not tree_ok:
        warnings.append("Tree integrity check failed.")

    t0 = time.perf_counter()
    cluster_keyword_profiles = [
        profile.to_dict()
        for profile in build_all_cluster_keyword_profiles(
            _build_cluster_keyword_payloads(all_nodes, chunk_by_id),
            config.cluster_keywords,
            embed_texts=embed_texts,
        )
    ]
    keyword_profile_seconds = time.perf_counter() - t0
    _apply_cluster_keyword_profiles(all_nodes, cluster_keyword_profiles)

    chunk_type_distribution = dict(Counter(chunk.chunk_type for chunk in corpus_chunks))
    profile_chunk_type_distribution = dict(Counter(chunk.chunk_type for chunk in corpus_profile_chunks))
    profile_fallback_count = sum(1 for prepared in prepared_docs if prepared.profile_fallback_used)

    tree_profile = _build_tree_profile(
        all_nodes,
        stats={
            "document_count": len(prepared_docs),
            "chunk_count": len(corpus_chunks),
            "profile_chunk_count": len(corpus_profile_chunks),
            "leaf_count": len(corpus_leaf_nodes),
            "node_count": len(all_nodes),
            "cluster_keyword_profile_count": len(cluster_keyword_profiles),
            **tree_stats,
        },
    )

    report = BuildReport(
        document_count=len(prepared_docs),
        chunk_count=len(corpus_chunks),
        embedding_count=len(corpus_embeddings),
        embedding_dimensions=len(corpus_embeddings[0]) if corpus_embeddings else 0,
        leaf_count=len(corpus_leaf_nodes),
        node_count=len(all_nodes),
        tree_levels=tree_profile.levels,
        leaf_size_distribution=dict(Counter(str(n.chunk_count) for n in corpus_leaf_nodes)),
        embedding_cache_hits=sum(prepared.embedding_cache_hits for prepared in prepared_docs),
        embedding_cache_misses=sum(prepared.embedding_cache_misses for prepared in prepared_docs),
        bertopic_stats={
            "leaf_assignment_type": "global_chunk_cluster",
            "prepared_documents": len(prepared_docs),
            **corpus_leaf_result.stats,
            "parent_topic_runs": tree_stats.get("parent_topic_runs", 0),
            "recursive_levels": tree_stats.get("recursive_levels", 0),
            "chunk_type_distribution": chunk_type_distribution,
            "profile_chunk_type_distribution": profile_chunk_type_distribution,
            "profile_chunk_count": len(corpus_profile_chunks),
            "profile_fallback_used": profile_fallback_count > 0,
            "profile_fallback_document_count": profile_fallback_count,
            "cluster_keyword_profile_count": len(cluster_keyword_profiles),
        },
        timings={
            "parse": sum(prepared.timings.get("parse", 0.0) for prepared in prepared_docs),
            "chunk": sum(prepared.timings.get("chunk", 0.0) for prepared in prepared_docs),
            "embed": sum(prepared.timings.get("embed", 0.0) for prepared in prepared_docs),
            "leaf_build": leaf_build_seconds,
            "tree_build": tree_build_seconds,
            "keyword_profiles": keyword_profile_seconds,
        },
        integrity_checks={"chunk_integrity": chunk_ok, "tree_integrity": tree_ok},
        run_id=run_id,
        paper_slug=paper_slug,
        source_path=source_path,
        run_type="corpus",
        embedding_model=embedding_model,
        created_at=created_at,
        warnings=warnings,
    )

    export_chunks_jsonl(output_dir / config.output["chunks_file"], corpus_chunks)
    export_leaf_nodes(output_dir / config.output["leaf_nodes_file"], corpus_leaf_nodes)
    export_tree_profile(output_dir / config.output["tree_profile_file"], tree_profile)
    export_build_report(output_dir / config.output["build_report_file"], report)
    export_embeddings(
        output_dir / config.output["embeddings_file"],
        _build_embedding_rows(
            profile_chunks=corpus_profile_chunks,
            embeddings=corpus_embeddings,
            topic_assignments=corpus_topic_assignments,
            leaf_nodes=corpus_leaf_nodes,
            clusters=corpus_clusters,
        ),
    )
    export_cluster_points(
        output_dir / config.output["cluster_points_file"],
        _build_cluster_points(
            corpus_profile_chunks,
            corpus_embeddings,
            corpus_leaf_nodes,
            corpus_clusters,
            umap_cfg=config.bertopic.get("umap", {}),
        ),
    )
    export_vector_clusters(
        output_dir / config.output["vector_clusters_file"],
        _build_vector_clusters(
            profile_chunks=corpus_profile_chunks,
            embeddings=corpus_embeddings,
            topic_assignments=corpus_topic_assignments,
            umap_cfg=config.bertopic.get("umap", {}),
            leaf_nodes=corpus_leaf_nodes,
            clusters=corpus_clusters,
        ),
    )
    export_cluster_keyword_profiles(
        output_dir / config.output["cluster_keywords_file"],
        cluster_keyword_profiles,
    )

    return {
        "run_id": run_id,
        "paper_slug": paper_slug,
        "source_path": source_path,
        "output_dir": str(output_dir),
        "status": "success",
        "created_at": created_at,
        "run_type": "corpus",
        "document_count": len(prepared_docs),
        "embedding_model": embedding_model,
        "input_fingerprint": input_fingerprint,
        "chunks": corpus_chunks,
        "profile_chunks": corpus_profile_chunks,
        "leaf_nodes": corpus_leaf_nodes,
        "nodes": all_nodes,
        "tree_profile": tree_profile,
        "report": report,
        "cluster_keyword_profiles": cluster_keyword_profiles,
        "chunk_type_pools": _chunk_type_pools(corpus_chunks),
    }


def _make_success_record(
    run_id: str,
    paper_slug: str,
    source_path: str,
    output_dir: Path,
    created_at: str,
    embedding_model: str,
    report: BuildReport,
    *,
    input_fingerprint: str = "",
) -> dict[str, Any]:
    record = {
        "run_id": run_id,
        "paper_slug": paper_slug,
        "source_path": source_path,
        "output_dir": str(output_dir),
        "created_at": created_at,
        "run_type": report.run_type,
        "document_count": report.document_count,
        "embedding_model": embedding_model,
        "status": "success",
        "chunk_count": report.chunk_count,
        "leaf_count": report.leaf_count,
        "node_count": report.node_count,
        "tree_levels": report.tree_levels,
    }
    if input_fingerprint:
        record["input_fingerprint"] = input_fingerprint
    return record


def _make_failed_record(
    run_id: str,
    paper_slug: str,
    source_path: str,
    output_dir: Path,
    created_at: str,
    embedding_model: str,
    error: str,
    *,
    run_type: str,
    document_count: int,
    input_fingerprint: str = "",
) -> dict[str, Any]:
    record = {
        "run_id": run_id,
        "paper_slug": paper_slug,
        "source_path": source_path,
        "output_dir": str(output_dir),
        "created_at": created_at,
        "run_type": run_type,
        "document_count": document_count,
        "embedding_model": embedding_model,
        "status": "failed",
        "error": error,
    }
    if input_fingerprint:
        record["input_fingerprint"] = input_fingerprint
    return record


def _make_skipped_record(
    existing: dict[str, Any],
    source_path: str,
    embedding_model: str,
    *,
    run_type: str,
    document_count: int,
    input_fingerprint: str = "",
) -> dict[str, Any]:
    record = {
        "run_id": existing.get("run_id"),
        "paper_slug": existing.get("paper_slug"),
        "source_path": source_path,
        "output_dir": existing.get("output_dir"),
        "run_type": existing.get("run_type", run_type),
        "document_count": existing.get("document_count", document_count),
        "embedding_model": existing.get("embedding_model") or embedding_model,
        "status": "skipped",
        "reason": "already_generated",
        "existing_run_id": existing.get("run_id"),
        "created_at": existing.get("created_at"),
    }
    if input_fingerprint:
        record["input_fingerprint"] = input_fingerprint
    return record


def _existing_success_for_key(
    latest_success_map: dict[tuple[str, str, str, str], dict[str, Any]],
    run_type: str,
    source_path: str,
    embedding_model: str,
    input_fingerprint: str = "",
) -> dict[str, Any] | None:
    key = (run_type, source_path, embedding_model, input_fingerprint)
    existing = latest_success_map.get(key)
    if existing is None and embedding_model == LEGACY_DEFAULT_EMBEDDING_MODEL:
        existing = latest_success_map.get((run_type, source_path, "__unknown__", input_fingerprint))
    return existing


def run_pipeline(config: Config) -> dict[str, Any]:
    mode = str(config.output.get("mode", "per_paper"))
    if mode != "per_paper":
        raise ValueError(f"Unsupported output.mode: {mode}. This build currently supports only 'per_paper'.")

    t0 = time.perf_counter()
    docs = ingest_documents(
        source_dir=config.input["source_dir"],
        glob_patterns=config.input["glob_patterns"],
        encoding=config.input.get("encoding", "utf-8"),
        source_format=str(config.input.get("source_format", "files")),
        jsonl_path=str(config.input.get("jsonl_path", "")),
        jsonl_id_field=str(config.input.get("jsonl_id_field", "_id")),
        jsonl_title_field=str(config.input.get("jsonl_title_field", "title")),
        jsonl_text_field=str(config.input.get("jsonl_text_field", "text")),
    )
    ingest_elapsed = time.perf_counter() - t0

    if not docs:
        raise ValueError("No input documents found.")

    runs_dir = Path(config.output.get("runs_dir", "out/runs"))
    index_path = runs_dir / "index.json"
    latest_pointer_path = Path(config.output.get("latest_pointer_file", "out/latest_run.json"))
    skip_existing = bool(config.output.get("skip_existing", True))
    embedding_model = resolve_embedding_model_name(
        config.embedding,
        explicit_model_name=str(config.embedding.get("model_name", LEGACY_DEFAULT_EMBEDDING_MODEL)),
    )
    existing_records = read_run_index(index_path)
    latest_success_map = _latest_success_by_scope_and_model(existing_records)

    corpus_cfg = config.output.get("corpus", {})
    corpus_enabled = bool(corpus_cfg.get("enabled", False)) and len(docs) > 1
    normalized_source_dir = _normalize_source_path(str(config.input.get("source_dir", "")))
    corpus_input_fingerprint = _corpus_input_fingerprint(docs) if corpus_enabled else ""
    corpus_slug, corpus_display_name = _resolve_corpus_identity(config) if corpus_enabled else ("", "")
    existing_corpus = (
        _existing_success_for_key(
            latest_success_map,
            "corpus",
            normalized_source_dir,
            embedding_model,
            corpus_input_fingerprint,
        )
        if corpus_enabled
        else None
    )
    corpus_should_skip = skip_existing and existing_corpus is not None
    corpus_needed = corpus_enabled and not corpus_should_skip

    embedder = _make_embedder(config, embedding_model)

    run_results: list[dict[str, Any]] = []
    successful_runs = 0
    failed_runs = 0
    skipped_runs = 0
    seen_run_ids: set[str] = set()
    prepared_docs: list[PreparedDocumentRun] = []
    corpus_prepare_errors: list[str] = []

    for doc in docs:
        normalized_doc_source = _normalize_source_path(doc.source_path)
        existing_doc = _existing_success_for_key(latest_success_map, "document", normalized_doc_source, embedding_model)
        doc_should_skip = skip_existing and existing_doc is not None

        prepared: PreparedDocumentRun | None = None
        if (not doc_should_skip) or corpus_needed:
            try:
                prepared = _prepare_document_run(doc, config, embedder)
                prepared_docs.append(prepared)
            except Exception as exc:
                created_dt = datetime.now(timezone.utc)
                created_at = created_dt.isoformat()
                paper_slug = _slugify(Path(doc.source_path).stem)
                run_id = _make_run_id(
                    paper_slug,
                    created_dt,
                    runs_dir=runs_dir,
                    seen_run_ids=seen_run_ids,
                    source_path=doc.source_path,
                )
                failed_record = _make_failed_record(
                    run_id,
                    paper_slug,
                    normalized_doc_source,
                    runs_dir / run_id,
                    created_at,
                    embedding_model,
                    str(exc),
                    run_type="document",
                    document_count=1,
                )
                append_run_index(index_path, failed_record)
                run_results.append(failed_record)
                failed_runs += 1
                if corpus_needed:
                    corpus_prepare_errors.append(f"{doc.source_path}: {exc}")
                continue

        if doc_should_skip and existing_doc is not None:
            skipped_runs += 1
            run_results.append(
                _make_skipped_record(
                    existing_doc,
                    doc.source_path,
                    embedding_model,
                    run_type="document",
                    document_count=1,
                )
            )
            continue

        if prepared is None:
            continue

        created_dt = datetime.now(timezone.utc)
        created_at = created_dt.isoformat()
        paper_slug = _slugify(Path(doc.source_path).stem)
        run_id = _make_run_id(
            paper_slug,
            created_dt,
            runs_dir=runs_dir,
            seen_run_ids=seen_run_ids,
            source_path=doc.source_path,
        )
        run_output_dir = runs_dir / run_id

        try:
            run_payload = _build_document_run(
                prepared,
                config=config,
                embedding_model=embedding_model,
                run_id=run_id,
                paper_slug=paper_slug,
                created_at=created_at,
                output_dir=run_output_dir,
                embed_texts=embedder.embed_texts,
            )
            run_record = _make_success_record(
                run_id,
                paper_slug,
                normalized_doc_source,
                run_output_dir,
                created_at,
                embedding_model,
                run_payload["report"],
            )
            append_run_index(index_path, run_record)
            update_latest_pointer(latest_pointer_path, run_record)
            run_payload["run_record"] = run_record
            run_results.append(run_payload)
            successful_runs += 1
        except Exception as exc:
            failed_record = _make_failed_record(
                run_id,
                paper_slug,
                normalized_doc_source,
                run_output_dir,
                created_at,
                embedding_model,
                str(exc),
                run_type="document",
                document_count=1,
            )
            append_run_index(index_path, failed_record)
            run_results.append(failed_record)
            failed_runs += 1

    if corpus_enabled:
        if corpus_should_skip and existing_corpus is not None:
            skipped_runs += 1
            run_results.append(
                _make_skipped_record(
                    existing_corpus,
                    normalized_source_dir,
                    embedding_model,
                    run_type="corpus",
                    document_count=len(docs),
                    input_fingerprint=corpus_input_fingerprint,
                )
            )
        else:
            created_dt = datetime.now(timezone.utc)
            created_at = created_dt.isoformat()
            corpus_run_id = _make_run_id(
                corpus_slug,
                created_dt,
                runs_dir=runs_dir,
                seen_run_ids=seen_run_ids,
                source_path=normalized_source_dir,
            )
            corpus_output_dir = runs_dir / corpus_run_id

            if corpus_prepare_errors:
                error = "Corpus run blocked by document preparation failures: " + "; ".join(corpus_prepare_errors)
                failed_record = _make_failed_record(
                    corpus_run_id,
                    corpus_display_name,
                    normalized_source_dir,
                    corpus_output_dir,
                    created_at,
                    embedding_model,
                    error,
                    run_type="corpus",
                    document_count=len(docs),
                    input_fingerprint=corpus_input_fingerprint,
                )
                append_run_index(index_path, failed_record)
                run_results.append(failed_record)
                failed_runs += 1
            else:
                try:
                    corpus_payload = _build_corpus_run(
                        prepared_docs,
                        config=config,
                        embedding_model=embedding_model,
                        run_id=corpus_run_id,
                        paper_slug=corpus_display_name,
                            created_at=created_at,
                            source_path=normalized_source_dir,
                            input_fingerprint=corpus_input_fingerprint,
                            output_dir=corpus_output_dir,
                            embed_texts=embedder.embed_texts,
                        )
                    corpus_record = _make_success_record(
                        corpus_run_id,
                        corpus_display_name,
                        normalized_source_dir,
                        corpus_output_dir,
                        created_at,
                        embedding_model,
                        corpus_payload["report"],
                        input_fingerprint=corpus_input_fingerprint,
                    )
                    append_run_index(index_path, corpus_record)
                    update_latest_pointer(latest_pointer_path, corpus_record)
                    corpus_payload["run_record"] = corpus_record
                    run_results.append(corpus_payload)
                    successful_runs += 1
                except Exception as exc:
                    failed_record = _make_failed_record(
                        corpus_run_id,
                        corpus_display_name,
                        normalized_source_dir,
                        corpus_output_dir,
                        created_at,
                        embedding_model,
                        str(exc),
                        run_type="corpus",
                        document_count=len(docs),
                        input_fingerprint=corpus_input_fingerprint,
                    )
                    append_run_index(index_path, failed_record)
                    run_results.append(failed_record)
                    failed_runs += 1

    summary = {
        "mode": mode,
        "corpus_enabled": corpus_enabled,
        "ingest_seconds": ingest_elapsed,
        "documents_total": len(docs),
        "runs_total": len(run_results),
        "runs_succeeded": successful_runs,
        "runs_failed": failed_runs,
        "runs_skipped": skipped_runs,
        "attempted_runs": successful_runs + failed_runs,
        "skip_existing": skip_existing,
        "runs_dir": str(runs_dir),
        "index_file": str(index_path),
        "latest_pointer_file": str(latest_pointer_path),
    }

    if successful_runs == 0 and failed_runs > 0 and skipped_runs == 0:
        raise RuntimeError("All requested runs failed. Inspect out/runs/index.json for details.")

    return {
        "runs": run_results,
        "summary": summary,
    }
