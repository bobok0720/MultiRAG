from __future__ import annotations

import numpy as np

from kb_tree_profiler.schemas import Chunk, Node
from kb_tree_profiler.tree_builder import _select_parent_prototype_chunks, build_tree


def _make_chunk(chunk_id: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=f"doc-{chunk_id}",
        doc_source_path=f"/tmp/{chunk_id}.txt",
        section_path=["Body"],
        chunk_index=0,
        text=f"text for {chunk_id}",
        token_count=4,
        prev_chunk_id=None,
        next_chunk_id=None,
    )


def _make_child(node_id: str, chunk_ids: list[str]) -> Node:
    medoid = chunk_ids[0]
    return Node(
        node_id=node_id,
        level=1,
        parent_id=None,
        children_ids=[],
        summary="summary",
        keywords=[],
        centroid_vector=[1.0, 0.0],
        representative_chunk_ids=list(chunk_ids),
        chunk_count=len(chunk_ids),
        doc_count=len(chunk_ids),
        cohesion_score=1.0,
        prototype_summary="summary",
        prototype_chunk_ids=list(chunk_ids),
        medoid_chunk_id=medoid,
        medoid_vector=[1.0, 0.0],
        prototype_central_chunk_ids=list(chunk_ids[:3]),
        prototype_diverse_chunk_ids=list(chunk_ids[3:]),
    )


def test_parent_prototype_chunks_follow_dynamic_support_budget() -> None:
    children = [
        _make_child("child-a", [f"a-{idx}" for idx in range(8)]),
        _make_child("child-b", [f"b-{idx}" for idx in range(8)]),
        _make_child("child-c", [f"c-{idx}" for idx in range(8)]),
        _make_child("child-d", [f"d-{idx}" for idx in range(8)]),
        _make_child("child-e", [f"e-{idx}" for idx in range(8)]),
    ]
    chunk_by_id = {
        chunk_id: _make_chunk(chunk_id)
        for child in children
        for chunk_id in child.prototype_chunk_ids
    }
    node_chunk_map = {child.node_id: list(child.prototype_chunk_ids) for child in children}
    chunk_vector_by_id = {
        chunk_id: np.asarray([1.0 - (idx * 0.01), idx * 0.01], dtype=float)
        for idx, chunk_id in enumerate(chunk_by_id)
    }
    cluster_vectors = np.array(
        [
            [1.0, 0.0],
            [0.96, 0.04],
            [0.94, 0.06],
            [0.2, 0.8],
            [0.18, 0.82],
        ],
        dtype=float,
    )

    medoid_chunk_id, central_chunk_ids, diverse_chunk_ids, prototype_chunk_ids, _ = _select_parent_prototype_chunks(
        children,
        cluster_vectors,
        node_chunk_map=node_chunk_map,
        chunk_vector_by_id=chunk_vector_by_id,
        chunk_by_id=chunk_by_id,
    )

    assert medoid_chunk_id
    assert len(central_chunk_ids) == 13
    assert diverse_chunk_ids == []
    assert len(prototype_chunk_ids) == 14
    assert len(prototype_chunk_ids) == len(set(prototype_chunk_ids))
    assert medoid_chunk_id in chunk_by_id


def test_parent_summary_uses_full_medoid_and_support_chunks(monkeypatch) -> None:
    chunk_by_id = {
        "m0": _make_chunk("m0"),
        "c1": _make_chunk("c1"),
        "c2": _make_chunk("c2"),
        "x0": _make_chunk("x0"),
    }
    chunk_by_id["m0"].text = "medoid parent chunk full text"
    chunk_by_id["c1"].text = "centroid support chunk one full text"
    chunk_by_id["c2"].text = "centroid support chunk two full text"
    chunk_by_id["x0"].text = "unused far chunk full text"

    leaf_nodes = [
        Node(
            node_id="leaf-a",
            level=0,
            parent_id=None,
            children_ids=["m0"],
            summary="leaf a",
            keywords=[],
            centroid_vector=[1.0, 0.0],
            representative_chunk_ids=["m0"],
            chunk_count=1,
            doc_count=1,
            cohesion_score=1.0,
            prototype_summary="leaf a full text",
            prototype_embedding=[1.0, 0.0],
            prototype_chunk_ids=["m0"],
            medoid_chunk_id="m0",
            medoid_vector=[1.0, 0.0],
            prototype_central_chunk_ids=[],
            prototype_diverse_chunk_ids=[],
        ),
        Node(
            node_id="leaf-b",
            level=0,
            parent_id=None,
            children_ids=["c1"],
            summary="leaf b",
            keywords=[],
            centroid_vector=[0.95, 0.05],
            representative_chunk_ids=["c1"],
            chunk_count=1,
            doc_count=1,
            cohesion_score=1.0,
            prototype_summary="leaf b full text",
            prototype_embedding=[0.95, 0.05],
            prototype_chunk_ids=["c1"],
            medoid_chunk_id="c1",
            medoid_vector=[0.95, 0.05],
            prototype_central_chunk_ids=[],
            prototype_diverse_chunk_ids=[],
        ),
        Node(
            node_id="leaf-c",
            level=0,
            parent_id=None,
            children_ids=["c2"],
            summary="leaf c",
            keywords=[],
            centroid_vector=[0.94, 0.06],
            representative_chunk_ids=["c2"],
            chunk_count=1,
            doc_count=1,
            cohesion_score=1.0,
            prototype_summary="leaf c full text",
            prototype_embedding=[0.94, 0.06],
            prototype_chunk_ids=["c2"],
            medoid_chunk_id="c2",
            medoid_vector=[0.94, 0.06],
            prototype_central_chunk_ids=[],
            prototype_diverse_chunk_ids=[],
        ),
        Node(
            node_id="leaf-d",
            level=0,
            parent_id=None,
            children_ids=["x0"],
            summary="leaf d",
            keywords=[],
            centroid_vector=[-1.0, 0.0],
            representative_chunk_ids=["x0"],
            chunk_count=1,
            doc_count=1,
            cohesion_score=1.0,
            prototype_summary="leaf d full text",
            prototype_embedding=[-1.0, 0.0],
            prototype_chunk_ids=["x0"],
            medoid_chunk_id="x0",
            medoid_vector=[-1.0, 0.0],
            prototype_central_chunk_ids=[],
            prototype_diverse_chunk_ids=[],
        ),
    ]
    child_text_map = {node.node_id: node.prototype_summary for node in leaf_nodes}
    node_doc_map = {node.node_id: {node.node_id} for node in leaf_nodes}
    node_chunk_map = {node.node_id: list(node.prototype_chunk_ids) for node in leaf_nodes}
    chunk_vector_by_id = {
        "m0": np.asarray([1.0, 0.0], dtype=float),
        "c1": np.asarray([0.95, 0.05], dtype=float),
        "c2": np.asarray([0.94, 0.06], dtype=float),
        "x0": np.asarray([-1.0, 0.0], dtype=float),
    }
    cfg = {
        "min_topic_size": 2,
        "nr_topics": "auto",
        "umap": {},
        "hdbscan": {},
    }

    def fake_topics(*_args, **_kwargs):
        return [0, 0, 0, 0]

    def embed_texts(texts: list[str]) -> list[list[float]]:
        return [[float(len(text)), 1.0] for text in texts]

    monkeypatch.setattr("kb_tree_profiler.tree_builder._run_bertopic", fake_topics)
    nodes, _ = build_tree(
        leaf_nodes,
        child_text_map=child_text_map,
        node_doc_map=node_doc_map,
        node_chunk_map=node_chunk_map,
        chunk_by_id=chunk_by_id,
        chunk_vector_by_id=chunk_vector_by_id,
        cfg=cfg,
        embed_texts=embed_texts,
        summary_cfg={"keyword_top_k": 8},
    )

    parent_nodes = [node for node in nodes if node.level == 1]
    assert len(parent_nodes) == 1
    parent = parent_nodes[0]
    medoid_text = chunk_by_id[parent.medoid_chunk_id].text
    assert f"Medoid chunk:\n{medoid_text}" in parent.prototype_summary
    assert "Centroid support chunk" in parent.prototype_summary
    assert len(parent.prototype_central_chunk_ids) == 1
    for chunk_id in parent.prototype_central_chunk_ids:
        assert chunk_by_id[chunk_id].text in parent.prototype_summary
    excluded_chunk_ids = set(chunk_by_id) - set(parent.prototype_chunk_ids)
    for chunk_id in excluded_chunk_ids:
        assert chunk_by_id[chunk_id].text not in parent.prototype_summary
