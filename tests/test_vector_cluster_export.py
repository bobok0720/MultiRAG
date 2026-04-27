from __future__ import annotations

from kb_tree_profiler.pipeline import _build_vector_clusters
from kb_tree_profiler.schemas import Chunk


def _mk_chunk(i: int) -> Chunk:
    return Chunk(
        chunk_id=f"c{i}",
        doc_id="doc_a",
        doc_source_path="/tmp/doc_a.txt",
        section_path=["S"],
        chunk_index=i,
        text=f"text {i}",
        token_count=10,
        prev_chunk_id=f"c{i-1}" if i > 0 else None,
        next_chunk_id=f"c{i+1}" if i < 9 else None,
    )


def test_vector_cluster_count_matches_embeddings() -> None:
    chunks = [_mk_chunk(i) for i in range(4)]
    embeddings = [
        [0.1, 0.2, 0.3],
        [0.2, 0.3, 0.4],
        [0.3, 0.4, 0.5],
        [0.4, 0.5, 0.6],
    ]
    topics = [1, 1, 2, -1]

    points = _build_vector_clusters(chunks, embeddings, topics, umap_cfg={})

    assert len(points) == len(embeddings)
    assert [point["embedding_index"] for point in points] == [0, 1, 2, 3]
    assert all("vector_id" in point for point in points)


def test_vector_cluster_preserves_noise_topic() -> None:
    chunks = [_mk_chunk(i) for i in range(3)]
    embeddings = [
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
    ]
    topics = [3, -1, 3]

    points = _build_vector_clusters(chunks, embeddings, topics, umap_cfg={})

    topic_ids = [int(point["topic_id"]) for point in points]
    assert -1 in topic_ids
