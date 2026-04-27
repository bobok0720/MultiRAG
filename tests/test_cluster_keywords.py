from __future__ import annotations

from kb_tree_profiler.cluster_keywords import (
    build_all_cluster_keyword_profiles,
    build_cluster_documents,
    extract_cluster_keyphrases,
)


def _mock_embed(texts: list[str]) -> list[list[float]]:
    rows: list[list[float]] = []
    for text in texts:
        lowered = text.lower()
        rows.append(
            [
                1.0 if "retrieval" in lowered or "rag" in lowered else 0.0,
                1.0 if "graph" in lowered or "node" in lowered else 0.0,
                1.0 if "protein" in lowered or "cell" in lowered else 0.0,
            ]
        )
    return rows


def test_build_cluster_documents_filters_noise() -> None:
    clusters = [
        {
            "cluster_id": "cluster-a",
            "level": "child",
            "centroid_embedding": [1.0, 0.0, 0.0],
            "member_chunks": [
                {
                    "chunk_id": "keep-1",
                    "text": "Retrieval augmented generation improves grounded question answering.",
                    "chunk_type": "body_paragraph",
                    "major_section": "Introduction",
                    "index_tier": "primary",
                },
                {
                    "chunk_id": "drop-ref",
                    "text": "[1] Example reference entry",
                    "chunk_type": "references",
                    "is_reference": True,
                },
                {
                    "chunk_id": "drop-app",
                    "text": "Appendix boilerplate that should not influence the cluster profile.",
                    "chunk_type": "body_paragraph",
                    "is_appendix": True,
                },
            ],
        }
    ]

    documents = build_cluster_documents(clusters)
    assert len(documents) == 1
    document = documents[0]
    assert document.selected_chunk_count == 1
    assert document.filtered_chunk_count == 2
    assert document.member_chunk_ids == ["keep-1"]


def test_build_all_cluster_keyword_profiles_returns_cluster_specific_phrases() -> None:
    clusters = [
        {
            "cluster_id": "cluster-rag",
            "level": "child",
            "centroid_embedding": [1.0, 0.0, 0.0],
            "member_chunks": [
                {
                    "chunk_id": "rag-1",
                    "doc_title": "Retrieval Augmented Generation for QA",
                    "major_section": "Introduction",
                    "text": "Retrieval augmented generation improves question answering with hybrid retrieval and reranking.",
                    "retrieval_priority": "high",
                    "index_tier": "primary",
                },
                {
                    "chunk_id": "rag-2",
                    "doc_title": "Retrieval Augmented Generation for QA",
                    "major_section": "Method",
                    "text": "The RAG pipeline uses context compression, query rewriting, and grounded generation.",
                    "retrieval_priority": "high",
                    "index_tier": "primary",
                },
            ],
        },
        {
            "cluster_id": "cluster-graph",
            "level": "child",
            "centroid_embedding": [0.0, 1.0, 0.0],
            "member_chunks": [
                {
                    "chunk_id": "graph-1",
                    "doc_title": "Graph Neural Networks for Knowledge Graphs",
                    "major_section": "Introduction",
                    "text": "Graph neural networks learn node embeddings on knowledge graphs with message passing.",
                    "retrieval_priority": "high",
                    "index_tier": "primary",
                },
                {
                    "chunk_id": "graph-2",
                    "doc_title": "Graph Neural Networks for Knowledge Graphs",
                    "major_section": "Results",
                    "text": "Knowledge graph completion depends on relational structure and graph context.",
                    "retrieval_priority": "normal",
                    "index_tier": "primary",
                },
            ],
        },
    ]

    profiles = build_all_cluster_keyword_profiles(clusters, embed_texts=_mock_embed)
    profile_by_id = {profile.cluster_id: profile for profile in profiles}

    rag_profile = profile_by_id["cluster-rag"]
    graph_profile = profile_by_id["cluster-graph"]

    assert rag_profile.top_keyphrases
    assert graph_profile.top_keyphrases
    assert any("retrieval" in phrase.lower() for phrase in rag_profile.top_keyphrases)
    assert any("graph" in phrase.lower() for phrase in graph_profile.top_keyphrases)
    assert rag_profile.label
    assert graph_profile.label
    assert rag_profile.diagnostics["candidate_count"] > 0
    assert rag_profile.diagnostics["top_candidates"]


def test_extract_cluster_keyphrases_uses_cluster_keyword_pipeline() -> None:
    phrases = extract_cluster_keyphrases(
        [
            "Retrieval augmented generation improves grounded answer generation with query rewriting.",
            "Grounded retrieval and reranking keep the retrieval augmented generation pipeline factual.",
        ],
        top_k=5,
        embed_texts=_mock_embed,
    )

    assert phrases
    assert any("retrieval" in phrase.lower() for phrase in phrases)
