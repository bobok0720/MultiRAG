from __future__ import annotations

from kb_tree_profiler.leaf_builder import build_leaf_nodes
from kb_tree_profiler.schemas import Chunk


def _mk_chunk(i: int) -> Chunk:
    return Chunk(
        chunk_id=f"c{i}",
        doc_id=f"d{i % 3}",
        doc_source_path=f"/tmp/doc_{i % 3}.txt",
        section_path=["S"],
        chunk_index=i,
        text=f"topic text {i} about retrieval pipelines and embeddings",
        token_count=10,
        prev_chunk_id=f"c{i-1}" if i else None,
        next_chunk_id=f"c{i+1}" if i < 29 else None,
    )


def _embed_texts(texts: list[str]) -> list[list[float]]:
    return [[float(len(text)), float(idx + 1), 1.0] for idx, text in enumerate(texts)]


def test_leaf_clusters_preserve_raw_topic_group_sizes(monkeypatch) -> None:
    chunks = [_mk_chunk(i) for i in range(30)]
    vectors = [[float((i + j) % 11) for j in range(16)] for i in range(30)]
    cfg = {
        "min_topic_size": 5,
        "nr_topics": "auto",
        "umap": {},
        "hdbscan": {},
    }

    def fake_topics(*_args, **_kwargs):
        return ([0] * 15) + ([1] * 15)

    monkeypatch.setattr("kb_tree_profiler.leaf_builder._run_bertopic", fake_topics)
    res = build_leaf_nodes(chunks, vectors, cfg, _embed_texts)
    sizes = [n.chunk_count for n in res.leaf_nodes]
    assert sizes == [15, 15]
    assert res.stats["split_ops"] == 0
    assert res.stats["merge_ops"] == 0


def test_leaf_clusters_do_not_merge_small_groups(monkeypatch) -> None:
    chunks = [_mk_chunk(i) for i in range(3)]
    vectors = [[float((i + j) % 7) for j in range(12)] for i in range(3)]
    cfg = {
        "min_topic_size": 5,
        "nr_topics": "auto",
        "umap": {},
        "hdbscan": {},
    }

    def fake_topics(*_args, **_kwargs):
        return [0, 1, 2]

    monkeypatch.setattr("kb_tree_profiler.leaf_builder._run_bertopic", fake_topics)
    res = build_leaf_nodes(chunks, vectors, cfg, _embed_texts)
    assert [n.chunk_count for n in res.leaf_nodes] == [1, 1, 1]


def test_leaf_build_preserves_raw_topic_assignments(monkeypatch) -> None:
    chunks = [_mk_chunk(i) for i in range(3)]
    vectors = [[float((i + j) % 7) for j in range(12)] for i in range(3)]
    cfg = {
        "min_topic_size": 2,
        "nr_topics": "auto",
        "umap": {},
        "hdbscan": {},
    }

    def fake_topics(*_args, **_kwargs):
        return [4, -1, 4]

    monkeypatch.setattr("kb_tree_profiler.leaf_builder._run_bertopic", fake_topics)
    res = build_leaf_nodes(chunks, vectors, cfg, _embed_texts)
    assert res.topic_assignments == [4, -1, 4]
    assert sorted(sorted(cluster) for cluster in res.clusters) == [[0, 2], [1]]


def test_leaf_summary_uses_medoid_and_centroid_support(monkeypatch) -> None:
    chunks = [
        Chunk(
            chunk_id="c0",
            doc_id="d0",
            doc_source_path="/tmp/doc_0.txt",
            section_path=["S"],
            chunk_index=0,
            text="Medoid sentence. Detail zero.",
            token_count=10,
            prev_chunk_id=None,
            next_chunk_id="c1",
        ),
        Chunk(
            chunk_id="c1",
            doc_id="d1",
            doc_source_path="/tmp/doc_1.txt",
            section_path=["S"],
            chunk_index=1,
            text="Neighbor one sentence. Detail one.",
            token_count=10,
            prev_chunk_id="c0",
            next_chunk_id="c2",
        ),
        Chunk(
            chunk_id="c2",
            doc_id="d2",
            doc_source_path="/tmp/doc_2.txt",
            section_path=["S"],
            chunk_index=2,
            text="Neighbor two sentence. Detail two.",
            token_count=10,
            prev_chunk_id="c1",
            next_chunk_id="c3",
        ),
        Chunk(
            chunk_id="c3",
            doc_id="d3",
            doc_source_path="/tmp/doc_3.txt",
            section_path=["S"],
            chunk_index=3,
            text="Far sentence. Detail three.",
            token_count=10,
            prev_chunk_id="c2",
            next_chunk_id=None,
        ),
    ]
    vectors = [
        [1.0, 0.0],
        [1.0, 0.1],
        [1.0, -0.1],
        [-1.0, 0.0],
    ]
    cfg = {
        "min_topic_size": 2,
        "nr_topics": "auto",
        "umap": {},
        "hdbscan": {},
    }

    def fake_topics(*_args, **_kwargs):
        return [0, 0, 0, 0]

    monkeypatch.setattr("kb_tree_profiler.leaf_builder._run_bertopic", fake_topics)
    res = build_leaf_nodes(chunks, vectors, cfg, _embed_texts)
    assert len(res.leaf_nodes) == 1

    leaf = res.leaf_nodes[0]
    assert leaf.medoid_chunk_id == "c0"
    assert len(leaf.prototype_central_chunk_ids) == 1
    assert leaf.prototype_diverse_chunk_ids == []
    assert leaf.prototype_chunk_ids[0] == "c0"
    assert len(leaf.prototype_chunk_ids) == 2
    assert "Medoid chunk:\nMedoid sentence. Detail zero." in leaf.prototype_summary
    assert "Centroid support chunk" in leaf.prototype_summary
    included_support_texts = [chunks[idx].text for idx in (1, 2) if chunks[idx].chunk_id in leaf.prototype_central_chunk_ids]
    excluded_support_texts = [chunks[idx].text for idx in (1, 2) if chunks[idx].chunk_id not in leaf.prototype_central_chunk_ids]
    for text in included_support_texts:
        assert text in leaf.prototype_summary
    for text in excluded_support_texts:
        assert text not in leaf.prototype_summary
    assert "Far sentence." not in leaf.prototype_summary
