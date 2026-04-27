from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .cluster_keywords import DEFAULT_CLUSTER_KEYWORD_CONFIG


@dataclass(slots=True)
class Config:
    input: dict[str, Any]
    docling: dict[str, Any]
    chunking: dict[str, Any]
    embedding: dict[str, Any]
    bertopic: dict[str, Any]
    summarization: dict[str, Any]
    cluster_keywords: dict[str, Any]
    output: dict[str, Any]
    benchmark: dict[str, Any]
    runtime: dict[str, Any] = field(default_factory=dict)


DEFAULT_CONFIG = {
    "input": {
        "source_dir": "tests/fixtures/docs",
        "glob_patterns": ["**/*.md", "**/*.txt", "**/*.pdf"],
        "encoding": "utf-8",
        "source_format": "files",
        "jsonl_path": "",
        "jsonl_id_field": "_id",
        "jsonl_title_field": "title",
        "jsonl_text_field": "text",
    },
    "docling": {
        "enable_ocr": False,
        "prefer_structure": True,
    },
    "chunking": {
        "tokenizer": "cl100k_base",
        "max_tokens_per_chunk": 400,
        "min_tokens_per_chunk": 40,
        "overlap_tokens": 0,
        "tiny_fragment_tokens": 35,
        "prose_overlap_tokens": 20,
        "prose_target_min_tokens": 120,
        "prose_target_max_tokens": 220,
        "table_max_tokens": 450,
        "caption_max_tokens": 140,
        "reference_max_tokens": 160,
        "code_max_tokens": 260,
        "heading_max_tokens": 80,
        "exclude_references_from_profile": True,
        "include_appendix_in_profile": False,
        "profile_chunk_types": ["body_paragraph", "tables", "figures_captions", "code_pseudocode", "heading"],
        "profile_sections": [
            "abstract",
            "intro",
            "introduction",
            "method",
            "methods",
            "experiment",
            "experiments",
            "results",
            "conclusion",
        ],
    },
    "embedding": {
        "model_name": "BAAI/bge-large-en-v1.5",
        "batch_size": 16,
        "cache_path": ".cache/embeddings.sqlite",
    },
    "bertopic": {
        "min_topic_size": 5,
        "nr_topics": "auto",
        "umap": {"enabled": True, "n_neighbors": 15, "n_components": 10, "min_dist": 0.0, "metric": "cosine"},
        "hdbscan": {"min_cluster_size": 5, "metric": "euclidean", "cluster_selection_method": "eom"},
    },
    "summarization": {
        "keyword_top_k": 8,
    },
    "cluster_keywords": deepcopy(DEFAULT_CLUSTER_KEYWORD_CONFIG),
    "output": {
        "dir": "out",
        "runs_dir": "out/runs",
        "mode": "per_paper",
        "skip_existing": True,
        "corpus": {
            "enabled": False,
            "slug": "",
            "label": "",
        },
        "latest_pointer_file": "out/latest_run.json",
        "chunks_file": "chunks.jsonl",
        "leaf_nodes_file": "leaf_nodes.json",
        "tree_profile_file": "tree_profile.json",
        "build_report_file": "build_report.json",
        "embeddings_file": "embeddings.json",
        "cluster_points_file": "cluster_points.json",
        "vector_clusters_file": "vector_clusters.json",
        "cluster_keywords_file": "cluster_keywords.json",
    },
    "benchmark": {
        "work_dir": "benchmark_out",
        "active_system": "profile-route+tree-guided-within-kb",
        "query_file": "",
        "kb_registry": [],
        "systems": [
            "raw-global",
            "profile-route+raw-within-kb",
            "profile-route+tree-guided-within-kb",
        ],
        "route_top_k": 3,
        "branch_top_k": 2,
        "chunk_top_k": 8,
        "oracle_enabled": False,
        "skip_existing_builds": True,
        "routing_metrics_k": [1, 10, 50, 100],
        "datasets": {
            "dataset_name": "fin",
            "beir_root_dir": ".",
            "beir_dataset_dir": "",
            "scifact_dir": "scifact",
            "uda_root_dir": "rag_eval_UAD/UDA_code",
            "uda_dataset": "fin",
            "uda_use_example_docs": True,
        },
        "files": {
            "manifest": "kb_manifest.json",
            "routing_run": "routing_run.jsonl",
            "retrieval_run": "retrieval_run.jsonl",
            "comparison": "comparison.json",
            "comparison_csv": "comparison.csv",
            "summary": "benchmark_summary.json",
        },
        "routing": {
            # Node routing now combines the cluster representation embedding
            # with keyword overlap against the query.
            "mode": "legacy",
            # beta = cluster representation score, gamma = keyword score
            "alpha": 0.5,
            "beta": 0.5,
            "gamma": 0.2,
            "keyword_match": "token_overlap",
        },
    },
    "runtime": {"random_seed": 42, "log_level": "INFO"},
}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path) -> Config:
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    merged = deep_merge(DEFAULT_CONFIG, data)
    return Config(**merged)
