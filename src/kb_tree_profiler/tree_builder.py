from __future__ import annotations

import hashlib
from typing import Any, Callable

import numpy as np

from .leaf_builder import (
    _build_representative_chunk_collection,
    _cluster_medoid,
    _nearest_third_count,
    _rank_by_similarity,
    _run_bertopic,
)
from .schemas import Chunk, Node


def _node_id(level: int, children_ids: list[str]) -> str:
    payload = f"{level}|{'|'.join(sorted(children_ids))}".encode("utf-8")
    return f"node_{hashlib.sha1(payload).hexdigest()[:14]}"


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12))


def _node_vector(node: Node) -> list[float]:
    return node.prototype_embedding or node.centroid_vector


def _ordered_chunk_candidates(node: Node) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for candidate in [
        node.medoid_chunk_id,
        *node.prototype_central_chunk_ids,
        *node.prototype_diverse_chunk_ids,
        *node.prototype_chunk_ids,
        *node.representative_chunk_ids,
    ]:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        ordered.append(candidate)
    return ordered


def _select_parent_prototype_chunks(
    children: list[Node],
    cluster_vectors: np.ndarray,
    *,
    node_chunk_map: dict[str, list[str]],
    chunk_vector_by_id: dict[str, np.ndarray],
    chunk_by_id: dict[str, Chunk],
) -> tuple[str, list[str], list[str], list[str], np.ndarray]:
    centroid_vector = cluster_vectors.mean(axis=0)
    descendant_chunk_ids: list[str] = []
    for child in children:
        descendant_chunk_ids.extend(node_chunk_map.get(child.node_id, []))
    descendant_chunk_ids = list(dict.fromkeys(chunk_id for chunk_id in descendant_chunk_ids if chunk_id in chunk_by_id and chunk_id in chunk_vector_by_id))

    if not descendant_chunk_ids:
        for child in children:
            descendant_chunk_ids.extend(_ordered_chunk_candidates(child))
        descendant_chunk_ids = list(dict.fromkeys(chunk_id for chunk_id in descendant_chunk_ids if chunk_id in chunk_by_id and chunk_id in chunk_vector_by_id))

    if descendant_chunk_ids:
        descendant_vectors = np.asarray([chunk_vector_by_id[chunk_id] for chunk_id in descendant_chunk_ids], dtype=float)
        local_indices = list(range(len(descendant_chunk_ids)))
        medoid_local_idx, medoid_vector = _cluster_medoid(local_indices, descendant_vectors)
        medoid_chunk_id = descendant_chunk_ids[medoid_local_idx]
        ranked_local_indices = [
            idx for idx in _rank_by_similarity(local_indices, descendant_vectors, centroid_vector) if idx != medoid_local_idx
        ]
    else:
        medoid_chunk_id = ""
        medoid_vector = centroid_vector
        ranked_local_indices = []

    total_cluster_chunks = sum(child.chunk_count for child in children)
    support_budget = _nearest_third_count(total_cluster_chunks)
    central_chunk_ids = [descendant_chunk_ids[idx] for idx in ranked_local_indices[:support_budget]]
    diverse_chunk_ids: list[str] = []
    prototype_chunk_ids = ([medoid_chunk_id] if medoid_chunk_id else []) + central_chunk_ids

    return medoid_chunk_id, central_chunk_ids, diverse_chunk_ids, prototype_chunk_ids, medoid_vector


def build_tree(
    leaf_nodes: list[Node],
    child_text_map: dict[str, str],
    node_doc_map: dict[str, set[str]],
    node_chunk_map: dict[str, list[str]],
    chunk_by_id: dict[str, Chunk],
    chunk_vector_by_id: dict[str, np.ndarray],
    cfg: dict[str, Any],
    embed_texts: Callable[[list[str]], list[list[float]] | np.ndarray],
    summary_cfg: dict[str, Any] | None = None,
) -> tuple[list[Node], dict[str, Any]]:
    if not leaf_nodes:
        return [], {"recursive_levels": 0, "parent_topic_runs": 0}

    summary_cfg = summary_cfg or {}
    all_nodes = list(leaf_nodes)
    current = leaf_nodes
    level = 1
    parent_topic_runs = 0
    keyword_top_k = max(1, int(summary_cfg.get("keyword_top_k", 8)))

    while len(current) > 1:
        texts = [child_text_map.get(n.node_id, n.prototype_summary or n.summary) for n in current]
        vectors = np.array([_node_vector(n) for n in current], dtype=float)
        topics = _run_bertopic(
            texts,
            vectors,
            min_topic_size=max(2, cfg.get("min_topic_size", 5)),
            nr_topics=cfg.get("nr_topics", "auto"),
            umap_cfg=cfg.get("umap", {}),
            hdbscan_cfg=cfg.get("hdbscan", {}),
        )
        parent_topic_runs += 1

        groups: dict[int, list[int]] = {}
        for idx, topic in enumerate(topics):
            groups.setdefault(topic, []).append(idx)
        clusters = list(groups.values())

        next_level: list[Node] = []
        for cluster in clusters:
            children = [current[i] for i in cluster]
            children_ids = [c.node_id for c in children]
            cluster_vectors = vectors[cluster]
            centroid = cluster_vectors.mean(axis=0)
            cohesion = float(np.mean([_cos(cluster_vectors[i], centroid) for i in range(len(children))]))

            chunk_count = sum(c.chunk_count for c in children)
            doc_ids: set[str] = set()
            for child in children:
                doc_ids.update(node_doc_map.get(child.node_id, set()))
            medoid_chunk_id, central_chunk_ids, diverse_chunk_ids, prototype_chunk_ids, medoid_vector = _select_parent_prototype_chunks(
                children,
                cluster_vectors,
                node_chunk_map=node_chunk_map,
                chunk_vector_by_id=chunk_vector_by_id,
                chunk_by_id=chunk_by_id,
            )
            text_pool = [chunk_by_id[cid].text for cid in prototype_chunk_ids if cid in chunk_by_id]
            if not text_pool:
                text_pool = [child_text_map.get(c.node_id, c.prototype_summary or c.summary) for c in children]

            prototype_label, prototype_summary, prototype_keywords = _build_representative_chunk_collection(
                medoid_heading="Medoid chunk",
                medoid_text=chunk_by_id.get(medoid_chunk_id).text if medoid_chunk_id in chunk_by_id else (text_pool[0] if text_pool else ""),
                support_heading_prefix="Centroid support chunk",
                support_texts=[chunk_by_id[cid].text for cid in central_chunk_ids if cid in chunk_by_id],
                all_texts=text_pool,
                keyword_top_k=keyword_top_k,
                embed_texts=embed_texts,
            )
            try:
                prototype_embedding_rows = embed_texts([prototype_summary]) if prototype_summary else []
                prototype_embedding = (
                    np.asarray(prototype_embedding_rows, dtype=float)[0].tolist()
                    if len(prototype_embedding_rows)
                    else medoid_vector.astype(float).tolist()
                )
            except Exception:
                prototype_embedding = medoid_vector.astype(float).tolist()

            parent = Node(
                node_id=_node_id(level, children_ids),
                level=level,
                parent_id=None,
                children_ids=children_ids,
                summary=prototype_summary,
                keywords=prototype_keywords,
                centroid_vector=centroid.astype(float).tolist(),
                representative_chunk_ids=prototype_chunk_ids,
                chunk_count=chunk_count,
                doc_count=len(doc_ids),
                cohesion_score=cohesion,
                prototype_label=prototype_label,
                prototype_summary=prototype_summary,
                prototype_keywords=prototype_keywords,
                prototype_embedding=prototype_embedding,
                prototype_chunk_ids=prototype_chunk_ids,
                medoid_chunk_id=medoid_chunk_id,
                medoid_vector=medoid_vector.astype(float).tolist(),
                prototype_central_chunk_ids=central_chunk_ids,
                prototype_diverse_chunk_ids=diverse_chunk_ids,
            )
            for child in children:
                child.parent_id = parent.node_id
            next_level.append(parent)
            child_text_map[parent.node_id] = parent.prototype_summary or parent.summary
            node_doc_map[parent.node_id] = doc_ids
            node_chunk_map[parent.node_id] = list(
                dict.fromkeys(chunk_id for child in children for chunk_id in node_chunk_map.get(child.node_id, []))
            )

        all_nodes.extend(next_level)
        current = next_level
        level += 1

    stats = {"recursive_levels": level - 1, "parent_topic_runs": parent_topic_runs}
    return all_nodes, stats
