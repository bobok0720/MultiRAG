from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from .cluster_keywords import extract_cluster_keyphrases
from .schemas import Chunk, Node


@dataclass(slots=True)
class LeafBuildResult:
    leaf_nodes: list[Node]
    clusters: list[list[int]]
    topic_assignments: list[int]
    stats: dict[str, Any]


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12))


def _run_bertopic(
    texts: list[str],
    vectors: np.ndarray,
    min_topic_size: int,
    nr_topics: str | int,
    umap_cfg: dict[str, Any],
    hdbscan_cfg: dict[str, Any],
) -> list[int]:
    try:
        from hdbscan import HDBSCAN
        use_umap = bool(umap_cfg.get("enabled", umap_cfg.get("use_umap", True)))
        hdbscan_model = HDBSCAN(
            min_cluster_size=hdbscan_cfg.get("min_cluster_size", min_topic_size),
            metric=hdbscan_cfg.get("metric", "euclidean"),
            cluster_selection_method=hdbscan_cfg.get("cluster_selection_method", "eom"),
            prediction_data=True,
        )
        if not use_umap:
            topics = hdbscan_model.fit_predict(vectors)
            return [int(t) for t in topics]

        from bertopic import BERTopic
        from umap import UMAP

        umap_model = UMAP(
            n_neighbors=umap_cfg.get("n_neighbors", 15),
            n_components=umap_cfg.get("n_components", 10),
            min_dist=umap_cfg.get("min_dist", 0.0),
            metric=umap_cfg.get("metric", "cosine"),
            random_state=42,
        )
        model = BERTopic(
            umap_model=umap_model,
            hdbscan_model=hdbscan_model,
            min_topic_size=min_topic_size,
            nr_topics=nr_topics,
            calculate_probabilities=False,
            verbose=False,
        )
        topics, _ = model.fit_transform(texts, embeddings=vectors)
        return [int(t) for t in topics]
    except Exception:
        # Fallback deterministic groups
        size = max(1, min_topic_size)
        return [i // size for i in range(len(texts))]


def _initial_clusters(topics: list[int]) -> list[list[int]]:
    groups: dict[int, list[int]] = {}
    for idx, topic in enumerate(topics):
        groups.setdefault(topic, []).append(idx)
    return [sorted(cluster) for _, cluster in sorted(groups.items(), key=lambda item: item[0]) if cluster]


def _split_oversized(clusters: list[list[int]], max_size: int) -> list[list[int]]:
    balanced: list[list[int]] = []
    for cluster in clusters:
        if len(cluster) <= max_size:
            balanced.append(cluster)
            continue
        for i in range(0, len(cluster), max_size):
            balanced.append(cluster[i : i + max_size])
    return balanced


def _merge_undersized(
    clusters: list[list[int]],
    vectors: np.ndarray,
    min_size: int,
    max_size: int | None = None,
) -> list[list[int]]:
    if len(clusters) <= 1:
        return clusters

    clusters = [list(c) for c in clusters]
    changed = True
    while changed:
        changed = False
        for i, cluster in enumerate(list(clusters)):
            if len(cluster) >= min_size:
                continue
            if len(clusters) == 1:
                return clusters
            c_vec = vectors[cluster].mean(axis=0)
            best_j = None
            best_sim = -2.0
            for j, other in enumerate(clusters):
                if i == j:
                    continue
                if max_size is not None and (len(other) + len(cluster)) > max_size:
                    continue
                o_vec = vectors[other].mean(axis=0)
                sim = _cos(c_vec, o_vec)
                if sim > best_sim:
                    best_sim = sim
                    best_j = j
            if best_j is None and max_size is not None:
                # If no merge candidate fits the max bound, fall back to nearest cluster.
                for j, other in enumerate(clusters):
                    if i == j:
                        continue
                    o_vec = vectors[other].mean(axis=0)
                    sim = _cos(c_vec, o_vec)
                    if sim > best_sim:
                        best_sim = sim
                        best_j = j
            if best_j is not None:
                clusters[best_j].extend(cluster)
                clusters[best_j].sort()
                clusters.pop(i)
                changed = True
                break
    return clusters


def _cluster_centroid(indices: list[int], vectors: np.ndarray) -> np.ndarray:
    return vectors[indices].mean(axis=0)


def _cluster_medoid(indices: list[int], vectors: np.ndarray) -> tuple[int, np.ndarray]:
    if len(indices) == 1:
        medoid_idx = indices[0]
        return medoid_idx, vectors[medoid_idx]

    # Leaf clusters are intentionally small, so an exact medoid is cheap and
    # gives us a real member chunk to anchor the prototype selection.
    normalized = vectors[indices]
    norms = np.linalg.norm(normalized, axis=1, keepdims=True) + 1e-12
    normalized = normalized / norms
    similarity = normalized @ normalized.T
    medoid_offset = int(np.argmax(similarity.mean(axis=1)))
    medoid_idx = indices[medoid_offset]
    return medoid_idx, vectors[medoid_idx]


def _rank_by_similarity(indices: list[int], vectors: np.ndarray, representative: np.ndarray) -> list[int]:
    scored: list[tuple[float, int]] = []
    for idx in indices:
        scored.append((_cos(vectors[idx], representative), idx))
    scored.sort(reverse=True)
    return [idx for _, idx in scored]


def _select_diverse_members(
    ranked_indices: list[int],
    vectors: np.ndarray,
    selected: list[int],
    max_diverse: int,
) -> list[int]:
    if max_diverse <= 0:
        return []

    diverse: list[int] = []
    selected_set = set(selected)
    while len(diverse) < max_diverse:
        best_idx = None
        best_score = -1.0
        current = [vectors[idx] for idx in selected + diverse]
        for idx in ranked_indices:
            if idx in selected_set or idx in diverse:
                continue
            if not current:
                diversity = 1.0
            else:
                diversity = min(1.0 - _cos(vectors[idx], other) for other in current)
            if diversity > best_score:
                best_score = diversity
                best_idx = idx
        if best_idx is None:
            break
        diverse.append(best_idx)
    return diverse


def _normalized_block(text: str) -> str:
    lines = [line.strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def _nearest_third_count(total_items: int) -> int:
    if total_items <= 0:
        return 0
    return max(0, int(np.floor((float(total_items) / 3.0) + 0.5)))


def _prototype_label(summary: str, keywords: list[str]) -> str:
    tokens: list[str] = []
    for keyword in keywords:
        for piece in re.findall(r"[A-Za-z0-9][A-Za-z0-9_-]*", keyword):
            cleaned = piece.strip("-_")
            if cleaned:
                tokens.append(cleaned)
            if len(tokens) >= 8:
                break
        if len(tokens) >= 8:
            break
    if len(tokens) < 3:
        for piece in re.findall(r"[A-Za-z0-9][A-Za-z0-9_-]*", summary):
            tokens.append(piece)
            if len(tokens) >= 8:
                break
    if not tokens:
        return "Cluster Prototype Summary"
    if len(tokens) < 3:
        tokens.extend(["Cluster", "Summary"][: 3 - len(tokens)])
    return " ".join(tokens[:8])


def _prototype_keywords(
    texts: list[str],
    *,
    keyword_top_k: int,
    embed_texts: Callable[[list[str]], list[list[float]] | np.ndarray],
) -> list[str]:
    keywords = extract_cluster_keyphrases(
        texts,
        top_k=max(5, min(keyword_top_k, 10)),
        level="child",
        embed_texts=embed_texts,
    )
    keywords = [item for item in keywords if item][:10]
    if len(keywords) < 5:
        seen = set(keywords)
        for token in re.findall(r"[a-zA-Z][a-zA-Z0-9_-]{2,}", " ".join(texts).lower()):
            if token in seen:
                continue
            keywords.append(token)
            seen.add(token)
            if len(keywords) >= 5:
                break
    return keywords[:10]


def _build_representative_chunk_collection(
    *,
    medoid_heading: str,
    medoid_text: str,
    support_heading_prefix: str,
    support_texts: list[str],
    all_texts: list[str],
    keyword_top_k: int,
    embed_texts: Callable[[list[str]], list[list[float]] | np.ndarray],
) -> tuple[str, str, list[str]]:
    medoid_block = _normalized_block(medoid_text)
    support_blocks: list[str] = []
    seen_support: set[str] = set()
    for text in support_texts:
        block = _normalized_block(text)
        if not block or block == medoid_block or block in seen_support:
            continue
        seen_support.add(block)
        support_blocks.append(block)

    summary_parts: list[str] = []
    if medoid_block:
        summary_parts.append(f"{medoid_heading}:\n{medoid_block}")
    for index, block in enumerate(support_blocks, start=1):
        summary_parts.append(f"{support_heading_prefix} {index}:\n{block}")
    summary = "\n\n".join(summary_parts).strip()
    if not summary:
        summary = "\n\n".join(_normalized_block(text) for text in all_texts if _normalized_block(text)).strip()
    keywords = _prototype_keywords(all_texts, keyword_top_k=keyword_top_k, embed_texts=embed_texts)
    return _prototype_label(summary, keywords), summary, keywords[:10]


def _node_id(level: int, children_ids: list[str]) -> str:
    payload = f"{level}|{'|'.join(sorted(children_ids))}".encode("utf-8")
    return f"node_{hashlib.sha1(payload).hexdigest()[:14]}"


def build_leaf_nodes(
    chunks: list[Chunk],
    vectors: list[list[float]],
    cfg: dict[str, Any],
    embed_texts: Callable[[list[str]], list[list[float]] | np.ndarray],
    summary_cfg: dict[str, Any] | None = None,
    level: int = 0,
) -> LeafBuildResult:
    if not chunks:
        return LeafBuildResult([], [], [], {"topics": 0, "outliers": 0, "split_ops": 0, "merge_ops": 0})

    summary_cfg = summary_cfg or {}
    arr = np.array(vectors, dtype=float)
    topics = _run_bertopic(
        [c.text for c in chunks],
        arr,
        min_topic_size=cfg.get("min_topic_size", 5),
        nr_topics=cfg.get("nr_topics", "auto"),
        umap_cfg=cfg.get("umap", {}),
        hdbscan_cfg=cfg.get("hdbscan", {}),
    )
    clusters = _initial_clusters(topics)

    nodes: list[Node] = []
    chunk_ids = [c.chunk_id for c in chunks]
    keyword_top_k = max(5, min(int(summary_cfg.get("keyword_top_k", 8)), 10))
    for cluster in clusters:
        cluster_chunks = [chunks[i] for i in cluster]
        child_ids = [c.chunk_id for c in cluster_chunks]
        centroid = _cluster_centroid(cluster, arr)
        cohesion = float(np.mean([_cos(arr[i], centroid) for i in cluster]))
        docs = {c.doc_id for c in cluster_chunks}
        medoid_idx, medoid = _cluster_medoid(cluster, arr)
        centroid_ranked_member_indices = [idx for idx in _rank_by_similarity(cluster, arr, centroid) if idx != medoid_idx]
        support_count = min(len(centroid_ranked_member_indices), _nearest_third_count(len(cluster_chunks)))
        central_member_indices = centroid_ranked_member_indices[:support_count]
        prototype_member_indices = [medoid_idx] + [idx for idx in central_member_indices if idx != medoid_idx]
        medoid_chunk_id = chunk_ids[medoid_idx]
        prototype_central_chunk_ids = [chunk_ids[idx] for idx in central_member_indices]
        prototype_diverse_chunk_ids: list[str] = []
        prototype_chunk_ids = [chunk_ids[idx] for idx in prototype_member_indices]
        prototype_texts = [chunks[idx].text for idx in prototype_member_indices]
        prototype_label, prototype_summary, prototype_keywords = _build_representative_chunk_collection(
            medoid_heading="Medoid chunk",
            medoid_text=chunks[medoid_idx].text,
            support_heading_prefix="Centroid support chunk",
            support_texts=[chunks[idx].text for idx in central_member_indices],
            all_texts=prototype_texts,
            keyword_top_k=keyword_top_k,
            embed_texts=embed_texts,
        )
        try:
            prototype_embedding_rows = embed_texts([prototype_summary]) if prototype_summary else []
            prototype_embedding = np.asarray(prototype_embedding_rows, dtype=float)[0].tolist() if len(prototype_embedding_rows) else medoid.astype(float).tolist()
        except Exception:
            prototype_embedding = medoid.astype(float).tolist()
        nodes.append(
            Node(
                node_id=_node_id(level, child_ids),
                level=level,
                parent_id=None,
                children_ids=child_ids,
                summary=prototype_summary,
                keywords=prototype_keywords,
                centroid_vector=centroid.astype(float).tolist(),
                representative_chunk_ids=prototype_chunk_ids,
                chunk_count=len(cluster_chunks),
                doc_count=len(docs),
                cohesion_score=cohesion,
                prototype_label=prototype_label,
                prototype_summary=prototype_summary,
                prototype_keywords=prototype_keywords,
                prototype_embedding=prototype_embedding,
                prototype_chunk_ids=prototype_chunk_ids,
                medoid_chunk_id=medoid_chunk_id,
                medoid_vector=medoid.astype(float).tolist(),
                prototype_central_chunk_ids=prototype_central_chunk_ids,
                prototype_diverse_chunk_ids=prototype_diverse_chunk_ids,
            )
        )

    stats = {
        "topics": len(set(topics)),
        "outliers": topics.count(-1),
        "split_ops": 0,
        "merge_ops": 0,
    }
    return LeafBuildResult(nodes, clusters, topics, stats)
