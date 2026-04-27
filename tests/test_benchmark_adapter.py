from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from kb_tree_profiler.benchmark import (
    BenchmarkQuery,
    _retrieve_corpus_raw,
    BuildManifestEntry,
    KBArtifacts,
    KnowledgeBase,
    RetrieveResult,
    RankedKB,
    _select_branch_nodes,
    _score_nodes,
    build_kb_profiles,
    compute_retrieval_metrics,
    load_kb_registry_dataset,
    load_manifest,
    load_scifact_dataset,
    retrieve_for_queries,
    route_queries,
    run_registry_routing_benchmark,
    run_scifact_benchmark,
)
from kb_tree_profiler.config import load_config
from kb_tree_profiler.schemas import Chunk, Node


def _write_config(tmp_path: Path, extra: str = "") -> Path:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        f"""
input:
  source_dir: "{(tmp_path / "input").as_posix()}"
  glob_patterns: ["**/*.txt"]
output:
  dir: "{(tmp_path / "out").as_posix()}"
  runs_dir: "{(tmp_path / "out" / "runs").as_posix()}"
  latest_pointer_file: "{(tmp_path / "out" / "latest_run.json").as_posix()}"
embedding:
  model_name: "BAAI/bge-large-en-v1.5"
benchmark:
  work_dir: "{(tmp_path / "benchmark").as_posix()}"
  route_top_k: 3
  branch_top_k: 2
  chunk_top_k: 4
  files:
    manifest: "kb_manifest.json"
    routing_run: "routing_run.jsonl"
    retrieval_run: "retrieval_run.jsonl"
    comparison: "comparison.json"
    summary: "benchmark_summary.json"
{extra}
""",
        encoding="utf-8",
    )
    return cfg_path


def _write_docs(tmp_path: Path) -> list[KnowledgeBase]:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    cat_path = docs_dir / "cats.txt"
    dog_path = docs_dir / "dogs.txt"
    astro_path = docs_dir / "space.txt"
    cat_path.write_text("Cats are mammals. Cats purr and like climbing trees.", encoding="utf-8")
    dog_path.write_text("Dogs are mammals. Dogs bark and enjoy walks.", encoding="utf-8")
    astro_path.write_text("Galaxies contain stars and planets in outer space.", encoding="utf-8")
    return [
        KnowledgeBase(kb_id="cats", source_path=cat_path.as_posix(), dataset_name="synthetic"),
        KnowledgeBase(kb_id="dogs", source_path=dog_path.as_posix(), dataset_name="synthetic"),
        KnowledgeBase(kb_id="space", source_path=astro_path.as_posix(), dataset_name="synthetic"),
    ]


def _write_scifact_fixture(base_dir: Path) -> Path:
    scifact_dir = base_dir / "scifact"
    (scifact_dir / "qrels").mkdir(parents=True, exist_ok=True)
    corpus = [
        {"_id": "doc-alpha", "title": "Alpha", "text": "Cats purr when relaxed."},
        {"_id": "doc-beta", "title": "Beta", "text": "Dogs bark when alerted."},
        {"_id": "doc-gamma", "title": "Gamma", "text": "Space has stars and planets."},
    ]
    queries = [
        {"_id": "q1", "text": "Which animal purrs?"},
        {"_id": "q2", "text": "What contains stars?"},
    ]
    (scifact_dir / "corpus.jsonl").write_text(
        "\n".join(json.dumps(row) for row in corpus) + "\n",
        encoding="utf-8",
    )
    (scifact_dir / "queries.jsonl").write_text(
        "\n".join(json.dumps(row) for row in queries) + "\n",
        encoding="utf-8",
    )
    (scifact_dir / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq1\tdoc-alpha\t1\nq2\tdoc-gamma\t1\n",
        encoding="utf-8",
    )
    return scifact_dir


def _write_jsonl_corpus_fixture(base_dir: Path) -> Path:
    corpus_path = base_dir / "corpus.jsonl"
    rows = [
        {"_id": "doc-a", "title": "Alpha", "text": "Cats purr and climb trees."},
        {"_id": "doc-b", "title": "Beta", "text": "Dogs bark and enjoy walks."},
        {"_id": "doc-c", "title": "Gamma", "text": "Stars and galaxies fill space."},
    ]
    corpus_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return corpus_path


def _write_registry_fixture(base_dir: Path) -> tuple[Path, Path, Path]:
    registry_root = base_dir / "multi_kb"
    cats_dir = registry_root / "cats_kb"
    dogs_dir = registry_root / "dogs_kb"
    space_dir = registry_root / "space_kb"
    for path in [cats_dir, dogs_dir, space_dir]:
        path.mkdir(parents=True, exist_ok=True)

    (cats_dir / "a.txt").write_text("Cats purr softly. Cats climb trees.", encoding="utf-8")
    (cats_dir / "b.txt").write_text("Felines are agile mammals with whiskers.", encoding="utf-8")
    (dogs_dir / "a.txt").write_text("Dogs bark loudly. Dogs enjoy walks.", encoding="utf-8")
    (dogs_dir / "b.txt").write_text("Canines are loyal mammals that wag tails.", encoding="utf-8")
    (space_dir / "a.txt").write_text("Galaxies contain stars and planets.", encoding="utf-8")
    (space_dir / "b.txt").write_text("Outer space includes nebulae and black holes.", encoding="utf-8")

    queries_path = registry_root / "queries.jsonl"
    queries_path.write_text(
        "\n".join(
            [
                json.dumps({"qid": "q-cats", "question": "Which knowledge base talks about purring felines?", "gold_kb_id": "cats-kb", "relevant_kb_ids": ["cats-kb"]}),
                json.dumps({"qid": "q-space", "question": "Which knowledge base covers galaxies and stars?", "gold_kb_id": "space-kb", "relevant_kb_ids": ["space-kb"]}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return registry_root, queries_path, cats_dir


def test_scifact_loader_preserves_external_ids(tmp_path: Path) -> None:
    scifact_dir = _write_scifact_fixture(tmp_path)
    cfg = load_config(
        _write_config(
            tmp_path,
            extra=f"""
  datasets:
    scifact_dir: "{scifact_dir.as_posix()}"
""",
        )
    )

    bundle = load_scifact_dataset(cfg)

    assert {kb.kb_id for kb in bundle.kbs} == {"doc-alpha", "doc-beta", "doc-gamma"}
    assert {query.qid for query in bundle.queries} == {"q1", "q2"}
    assert next(query for query in bundle.queries if query.qid == "q1").gold_kb_id == "doc-alpha"
    assert next(query for query in bundle.queries if query.qid == "q2").relevant_kb_ids == ["doc-gamma"]


def test_build_kb_profiles_persists_manifest(tmp_path: Path) -> None:
    cfg = load_config(_write_config(tmp_path))
    manifest = build_kb_profiles(_write_docs(tmp_path), cfg)

    manifest_file = Path(manifest.manifest_path)
    assert manifest_file.exists()
    reloaded = load_manifest(manifest_file)
    assert sorted(entry.kb_id for entry in reloaded.entries) == ["cats", "dogs", "space"]
    assert all(Path(entry.artifact_dir).exists() for entry in reloaded.entries)


def test_route_and_tree_guided_retrieve_for_synthetic_kbs(tmp_path: Path) -> None:
    cfg = load_config(_write_config(tmp_path))
    manifest = build_kb_profiles(_write_docs(tmp_path), cfg)
    queries = [
        BenchmarkQuery(
            qid="q-cats",
            question="Which animal purrs and climbs trees?",
            gold_kb_id="cats",
            relevant_kb_ids=["cats"],
        )
    ]

    routes = route_queries(queries, manifest, cfg)
    assert routes[0].ranked_kbs
    assert routes[0].ranked_kbs[0].kb_id == "cats"

    retrieved = retrieve_for_queries(queries, routes, manifest, cfg)
    assert retrieved[0].ranked_chunks
    assert retrieved[0].kb_id == "cats"
    routed_ids = {item.kb_id for item in retrieved[0].routed_kbs}
    assert all(chunk.kb_id in routed_ids for chunk in retrieved[0].ranked_chunks)
    assert retrieved[0].branch_node_ids


def test_run_scifact_benchmark_smoke(tmp_path: Path) -> None:
    scifact_dir = _write_scifact_fixture(tmp_path)
    cfg = load_config(
        _write_config(
            tmp_path,
            extra=f"""
  systems:
    - "raw-hybrid-global"
    - "profile-route+tree-guided-within-kb"
  datasets:
    scifact_dir: "{scifact_dir.as_posix()}"
""",
        )
    )

    summary = run_scifact_benchmark(cfg)

    assert summary["dataset"] == "scifact"
    assert len(summary["systems"]) == 2
    systems = {row["system"] for row in summary["systems"]}
    assert "raw-hybrid-global" in systems
    assert "profile-route+tree-guided-within-kb" in systems
    assert all("Recall@1" in row for row in summary["systems"])
    assert all("Recall@10" in row for row in summary["systems"])
    assert all("Recall@50" in row for row in summary["systems"])
    assert all("Recall@100" in row for row in summary["systems"])
    assert all("RetrievalTotalSeconds" in row for row in summary["systems"])
    assert all("ClusterBuildSeconds" in row for row in summary["systems"])
    assert all("KeywordExtractionSeconds" in row for row in summary["systems"])
    assert "build_timings" in summary


def test_registry_loader_builds_dataset_level_kbs(tmp_path: Path) -> None:
    registry_root, queries_path, _ = _write_registry_fixture(tmp_path)
    cfg = load_config(
        _write_config(
            tmp_path,
            extra=f"""
  query_file: "{queries_path.as_posix()}"
  datasets:
    dataset_name: "multi-kb"
  kb_registry:
    - kb_id: "cats-kb"
      dataset_name: "cats"
      source_dir: "{(registry_root / "cats_kb").as_posix()}"
      build_scope: "corpus"
      glob_patterns: ["**/*.txt"]
    - kb_id: "dogs-kb"
      dataset_name: "dogs"
      source_dir: "{(registry_root / "dogs_kb").as_posix()}"
      build_scope: "corpus"
      glob_patterns: ["**/*.txt"]
    - kb_id: "space-kb"
      dataset_name: "space"
      source_dir: "{(registry_root / "space_kb").as_posix()}"
      build_scope: "corpus"
      glob_patterns: ["**/*.txt"]
""",
        )
    )

    bundle = load_kb_registry_dataset(cfg)
    assert {kb.kb_id for kb in bundle.kbs} == {"cats-kb", "dogs-kb", "space-kb"}
    assert all(kb.build_scope == "corpus" for kb in bundle.kbs)
    assert {query.gold_kb_id for query in bundle.queries} == {"cats-kb", "space-kb"}

    manifest = build_kb_profiles(bundle.kbs, cfg)
    assert len(manifest.entries) == 3
    assert all(entry.build_scope == "corpus" for entry in manifest.entries)
    assert all(Path(entry.artifact_dir).exists() for entry in manifest.entries)


def test_registry_routing_benchmark_smoke(tmp_path: Path) -> None:
    registry_root, queries_path, _ = _write_registry_fixture(tmp_path)
    cfg = load_config(
        _write_config(
            tmp_path,
            extra=f"""
  systems:
    - "profile-route+tree-guided-within-kb"
  query_file: "{queries_path.as_posix()}"
  datasets:
    dataset_name: "multi-kb"
  kb_registry:
    - kb_id: "cats-kb"
      dataset_name: "cats"
      source_dir: "{(registry_root / "cats_kb").as_posix()}"
      build_scope: "corpus"
      glob_patterns: ["**/*.txt"]
    - kb_id: "dogs-kb"
      dataset_name: "dogs"
      source_dir: "{(registry_root / "dogs_kb").as_posix()}"
      build_scope: "corpus"
      glob_patterns: ["**/*.txt"]
    - kb_id: "space-kb"
      dataset_name: "space"
      source_dir: "{(registry_root / "space_kb").as_posix()}"
      build_scope: "corpus"
      glob_patterns: ["**/*.txt"]
""",
        )
    )

    summary = run_registry_routing_benchmark(cfg)
    assert summary["dataset"] == "multi-kb"
    assert len(summary["systems"]) == 1
    row = summary["systems"][0]
    assert row["system"] == "profile-route+tree-guided-within-kb"
    assert row["Recall@1"] >= 0.5
    assert "Recall@10" in row
    assert "RetrievalTotalSeconds" in row
    assert "ClusterBuildSeconds" in row
    assert "KeywordExtractionSeconds" in row


def test_registry_loader_supports_jsonl_corpus_kb(tmp_path: Path) -> None:
    corpus_path = _write_jsonl_corpus_fixture(tmp_path)
    queries_path = tmp_path / "queries.jsonl"
    queries_path.write_text(
        json.dumps(
            {
                "qid": "q-jsonl",
                "question": "Which knowledge base discusses purring cats?",
                "gold_kb_id": "jsonl-kb",
                "relevant_kb_ids": ["jsonl-kb"],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    cfg = load_config(
        _write_config(
            tmp_path,
            extra=f"""
  query_file: "{queries_path.as_posix()}"
  datasets:
    dataset_name: "jsonl-kb-suite"
  kb_registry:
    - kb_id: "jsonl-kb"
      dataset_name: "jsonl-kb"
      source_dir: "{corpus_path.as_posix()}"
      source_format: "beir_jsonl"
      build_scope: "corpus"
""",
        )
    )

    bundle = load_kb_registry_dataset(cfg)
    assert len(bundle.kbs) == 1
    assert bundle.kbs[0].source_format == "beir_jsonl"

    manifest = build_kb_profiles(bundle.kbs, cfg)
    assert len(manifest.entries) == 1
    assert Path(manifest.entries[0].artifact_dir).exists()


def test_retrieve_corpus_raw_scores_all_chunks_not_top_docs_only() -> None:
    entry = BuildManifestEntry(
        kb_id="scifact-corpus",
        dataset_name="scifact",
        source_path="/tmp/scifact/corpus.jsonl",
        run_id="run-1",
        artifact_dir="/tmp/artifact",
        build_scope="corpus",
    )
    chunks: list[Chunk] = []
    for idx in range(11):
        chunks.append(
            Chunk(
                chunk_id=f"chunk-{idx}",
                doc_id=f"doc-hash-{idx}",
                doc_source_path=f"/tmp/scifact/corpus.jsonl::doc-{idx}.txt",
                section_path=[f"Doc {idx}", "Document"],
                chunk_index=0,
                text=f"Doc {idx} body",
                token_count=4,
                prev_chunk_id=None,
                next_chunk_id=None,
                doc_title=f"Doc {idx}",
            )
        )

    artifact = KBArtifacts(
        entry=entry,
        nodes=[],
        chunks=chunks,
        node_by_id={},
        chunk_by_id={chunk.chunk_id: chunk for chunk in chunks},
        root_node_id="",
        descendant_chunk_ids={},
        doc_ids=[f"doc-{idx}" for idx in range(11)],
        doc_chunk_ids={f"doc-{idx}": [f"chunk-{idx}"] for idx in range(11)},
        chunk_embeddings=np.asarray([[0.1, 0.9]] * 10 + [[1.0, 0.0]], dtype=float),
        doc_embeddings=np.asarray([[1.0, 0.0]] * 10 + [[0.0, 1.0]], dtype=float),
    )

    class DummyEmbedder:
        def embed_query(self, question: str) -> np.ndarray:
            return np.asarray([1.0, 0.0], dtype=float)

    ranked_chunks, ranking = _retrieve_corpus_raw("relevant query", artifact, DummyEmbedder(), chunk_top_k=3)

    assert ranked_chunks
    assert ranked_chunks[0].metadata["external_doc_id"] == "doc-10"
    assert ranking
    assert ranking[0].kb_id == "doc-10"


def test_score_nodes_prefers_prototype_embeddings_over_centroids(tmp_path: Path) -> None:
    cfg = load_config(_write_config(tmp_path))

    nodes = [
        Node(
            node_id="node-prototype",
            level=0,
            parent_id=None,
            children_ids=["chunk-a"],
            summary="prototype-aligned node",
            keywords=["prototype"],
            centroid_vector=[0.0, 1.0],
            representative_chunk_ids=["chunk-a"],
            chunk_count=1,
            doc_count=1,
            cohesion_score=0.5,
            prototype_label="Prototype Aligned Node",
            prototype_summary="Aligned with the query via prototype.",
            prototype_keywords=["aligned", "prototype", "query", "match", "routing"],
            prototype_embedding=[1.0, 0.0],
            prototype_chunk_ids=["chunk-a"],
        ),
        Node(
            node_id="node-centroid",
            level=0,
            parent_id=None,
            children_ids=["chunk-b"],
            summary="centroid-aligned node",
            keywords=["centroid"],
            centroid_vector=[1.0, 0.0],
            representative_chunk_ids=["chunk-b"],
            chunk_count=1,
            doc_count=1,
            cohesion_score=0.5,
            prototype_label="Centroid Aligned Node",
            prototype_summary="Should lose once prototype routing is enabled.",
            prototype_keywords=["centroid", "routing", "fallback", "vector", "node"],
            prototype_embedding=[0.0, 1.0],
            prototype_chunk_ids=["chunk-b"],
        ),
    ]
    artifact = KBArtifacts(
        entry=BuildManifestEntry(
            kb_id="kb-test",
            dataset_name="synthetic",
            source_path="/tmp/doc.txt",
            run_id="run-1",
            artifact_dir="/tmp/artifacts",
        ),
        nodes=nodes,
        chunks=[],
        node_by_id={node.node_id: node for node in nodes},
        chunk_by_id={},
        root_node_id="node-prototype",
        descendant_chunk_ids={node.node_id: [] for node in nodes},
    )

    scored = _score_nodes(np.asarray([1.0, 0.0], dtype=float), artifact, embedder=None)
    assert scored[0][0] == "node-prototype"


def test_score_nodes_supports_cluster_representation_weighting(tmp_path: Path) -> None:
    cfg = load_config(
        _write_config(
            tmp_path,
            extra="""
  routing:
    beta: 1.0
    gamma: 0.0
""",
        )
    )

    nodes = [
        Node(
            node_id="node-cluster-repr",
            level=0,
            parent_id=None,
            children_ids=["chunk-a"],
            summary="cluster-representation-aligned node",
            keywords=["cluster"],
            centroid_vector=[0.0, 1.0],
            representative_chunk_ids=["chunk-a"],
            chunk_count=1,
            doc_count=1,
            cohesion_score=0.5,
            prototype_embedding=[1.0, 0.0],
            medoid_vector=[0.0, 1.0],
        ),
        Node(
            node_id="node-other",
            level=0,
            parent_id=None,
            children_ids=["chunk-b"],
            summary="other node",
            keywords=["other"],
            centroid_vector=[1.0, 0.0],
            representative_chunk_ids=["chunk-b"],
            chunk_count=1,
            doc_count=1,
            cohesion_score=0.5,
            prototype_embedding=[1.0, 0.0],
            medoid_vector=[0.0, 1.0],
        ),
    ]
    artifact = KBArtifacts(
        entry=BuildManifestEntry(
            kb_id="kb-test",
            dataset_name="synthetic",
            source_path="/tmp/doc.txt",
            run_id="run-1",
            artifact_dir="/tmp/artifacts",
        ),
        nodes=nodes,
        chunks=[],
        node_by_id={node.node_id: node for node in nodes},
        chunk_by_id={},
        root_node_id="node-cluster-repr",
        descendant_chunk_ids={node.node_id: [] for node in nodes},
    )

    scored = _score_nodes(np.asarray([1.0, 0.0], dtype=float), artifact, embedder=None, config=cfg)
    assert scored[0][0] == "node-cluster-repr"


def test_score_nodes_supports_keyword_and_cluster_representation_combination(tmp_path: Path) -> None:
    cfg = load_config(
        _write_config(
            tmp_path,
            extra="""
  routing:
    beta: 0.5
    gamma: 0.5
""",
        )
    )
    nodes = [
        Node(
            node_id="node-combined",
            level=0,
            parent_id=None,
            children_ids=["chunk-stars"],
            summary="cluster representation one",
            keywords=["stars"],
            centroid_vector=[0.0, 1.0],
            representative_chunk_ids=["chunk-stars"],
            chunk_count=1,
            doc_count=1,
            cohesion_score=0.5,
            prototype_summary="cluster representation one",
            prototype_embedding=[0.7, 0.3],
            prototype_chunk_ids=["chunk-stars"],
            medoid_vector=[0.7, 0.3],
        ),
        Node(
            node_id="node-other",
            level=0,
            parent_id=None,
            children_ids=["chunk-finance"],
            summary="other node",
            keywords=["finance"],
            centroid_vector=[0.0, 1.0],
            representative_chunk_ids=["chunk-finance"],
            chunk_count=1,
            doc_count=1,
            cohesion_score=0.5,
            prototype_summary="cluster representation two",
            prototype_embedding=[0.4, 0.6],
            prototype_chunk_ids=["chunk-finance"],
            medoid_vector=[0.4, 0.6],
        ),
    ]
    artifact = KBArtifacts(
        entry=BuildManifestEntry(
            kb_id="kb-test",
            dataset_name="synthetic",
            source_path="/tmp/doc.txt",
            run_id="run-1",
            artifact_dir="/tmp/artifacts",
        ),
        nodes=nodes,
        chunks=[],
        node_by_id={node.node_id: node for node in nodes},
        chunk_by_id={},
        root_node_id="node-combined",
        descendant_chunk_ids={node.node_id: [] for node in nodes},
    )

    scored = _score_nodes(
        np.asarray([1.0, 0.0], dtype=float),
        artifact,
        embedder=None,
        config=cfg,
        query_text="Which node talks about stars?",
    )
    assert scored[0][0] == "node-combined"


def test_parent_only_descendants_selects_highest_non_root_level(tmp_path: Path) -> None:
    cfg = load_config(
        _write_config(
            tmp_path,
            extra="""
  routing:
    mode: "parent_only_descendants"
""",
        )
    )

    class StubEmbedder:
        def embed_query(self, query: str):
            return np.asarray([1.0, 0.0], dtype=float)

        def embed_texts(self, texts: list[str]):
            return np.asarray([[0.0, 0.0] for _ in texts], dtype=float)

    nodes = [
        Node(
            node_id="node-root",
            level=2,
            parent_id=None,
            children_ids=["node-parent", "node-leaf"],
            summary="root",
            keywords=[],
            centroid_vector=[0.0, 1.0],
            representative_chunk_ids=[],
            chunk_count=2,
            doc_count=2,
            cohesion_score=0.5,
            prototype_embedding=[0.0, 1.0],
            medoid_vector=[0.0, 1.0],
        ),
        Node(
            node_id="node-parent",
            level=1,
            parent_id="node-root",
            children_ids=["chunk-a"],
            summary="parent",
            keywords=[],
            centroid_vector=[0.0, 1.0],
            representative_chunk_ids=["chunk-a"],
            chunk_count=1,
            doc_count=1,
            cohesion_score=0.5,
            prototype_embedding=[0.8, 0.2],
            medoid_vector=[0.8, 0.2],
        ),
        Node(
            node_id="node-leaf",
            level=0,
            parent_id="node-parent",
            children_ids=["chunk-b"],
            summary="leaf",
            keywords=[],
            centroid_vector=[0.0, 1.0],
            representative_chunk_ids=["chunk-b"],
            chunk_count=1,
            doc_count=1,
            cohesion_score=0.5,
            prototype_embedding=[1.0, 0.0],
            medoid_vector=[1.0, 0.0],
        ),
    ]
    artifact = KBArtifacts(
        entry=BuildManifestEntry(
            kb_id="kb-test",
            dataset_name="synthetic",
            source_path="/tmp/doc.txt",
            run_id="run-1",
            artifact_dir="/tmp/artifacts",
        ),
        nodes=nodes,
        chunks=[],
        node_by_id={node.node_id: node for node in nodes},
        chunk_by_id={},
        root_node_id="node-root",
        descendant_chunk_ids={node.node_id: [] for node in nodes},
    )

    branch_ids, diagnostics = _select_branch_nodes(
        np.asarray([1.0, 0.0], dtype=float),
        artifact,
        StubEmbedder(),
        "find parent subtree",
        cfg,
        branch_top_k=1,
    )

    assert branch_ids == ["node-parent"]
    assert diagnostics["selected_branch_node_ids"] == ["node-parent"]


def test_score_nodes_supports_keyword_augmented_routing_mode(tmp_path: Path) -> None:
    cfg = load_config(
        _write_config(
            tmp_path,
            extra="""
  routing:
    mode: "prototype_plus_keywords"
    beta: 0.0
    gamma: 1.0
""",
        )
    )

    nodes = [
        Node(
            node_id="node-keywords",
            level=0,
            parent_id=None,
            children_ids=["chunk-a"],
            summary="keyword-aligned node",
            keywords=["stars", "planets"],
            centroid_vector=[0.0, 1.0],
            representative_chunk_ids=["chunk-a"],
            chunk_count=1,
            doc_count=1,
            cohesion_score=0.5,
            prototype_keywords=["stars", "planets"],
            prototype_embedding=[0.0, 1.0],
        ),
        Node(
            node_id="node-miss",
            level=0,
            parent_id=None,
            children_ids=["chunk-b"],
            summary="keyword-miss node",
            keywords=["finance", "revenue"],
            centroid_vector=[0.0, 1.0],
            representative_chunk_ids=["chunk-b"],
            chunk_count=1,
            doc_count=1,
            cohesion_score=0.5,
            prototype_keywords=["finance", "revenue"],
            prototype_embedding=[0.0, 1.0],
        ),
    ]
    artifact = KBArtifacts(
        entry=BuildManifestEntry(
            kb_id="kb-test",
            dataset_name="synthetic",
            source_path="/tmp/doc.txt",
            run_id="run-1",
            artifact_dir="/tmp/artifacts",
        ),
        nodes=nodes,
        chunks=[],
        node_by_id={node.node_id: node for node in nodes},
        chunk_by_id={},
        root_node_id="node-keywords",
        descendant_chunk_ids={node.node_id: [] for node in nodes},
    )

    scored = _score_nodes(
        np.asarray([1.0, 0.0], dtype=float),
        artifact,
        embedder=None,
        config=cfg,
        query_text="Which cluster talks about stars and planets?",
    )
    assert scored[0][0] == "node-keywords"


def test_compute_retrieval_metrics_includes_cluster_hit_rates(tmp_path: Path) -> None:
    cfg = load_config(_write_config(tmp_path))
    queries = [
        BenchmarkQuery(
            qid="q1",
            question="Which document mentions stars?",
            gold_kb_id="doc-1",
            relevant_kb_ids=["doc-1"],
        )
    ]
    results = [
        RetrieveResult(
            qid="q1",
            kb_id="doc-1",
            system="profile-route+tree-guided-within-kb",
            routed_kbs=[RankedKB(kb_id="doc-1", score=1.0)],
            ranked_chunks=[],
            document_scores=[RankedKB(kb_id="doc-1", score=0.9)],
            gold_kb_id="doc-1",
            relevant_kb_ids=["doc-1"],
            search_latency_ms=10.0,
            metadata={
                "routing_diagnostics": {
                    "hits": {
                        "parent": True,
                        "child": False,
                        "lowest": True,
                    }
                }
            },
        )
    ]

    metrics = compute_retrieval_metrics(queries, results, cfg)

    assert metrics["DocRecall@1"] == 1.0
    assert metrics["ParentClusterHitRate"] == 1.0
    assert metrics["ChildClusterHitRate"] == 0.0
    assert metrics["LowestLevelClusterHitRate"] == 1.0
