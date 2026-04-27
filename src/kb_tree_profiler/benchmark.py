from __future__ import annotations

import contextlib
import csv
import json
import math
import os
import re
import shutil
import time
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .config import Config
from .pipeline import run_pipeline
from .retrieval.metrics import compute_retrieval_metrics, compute_routing_metrics
from .retrieval.routing import (
    DEFAULT_SYSTEMS,
    ROUTING_MODES,
    ROUTING_MODE_LEGACY,
    ROUTING_MODE_PARENT_ONLY_DESCENDANTS,
    SYSTEM_HYBRID_GLOBAL,
    SYSTEM_ORACLE_TREE,
    SYSTEM_PROFILE_RAW,
    SYSTEM_PROFILE_TREE,
    SYSTEM_RAW_GLOBAL,
    NodeScoreRow,
    RoutingConfig,
    ROUTING_STOPWORDS,
    TOKEN_RE,
)
from .retrieval.types import (
    BenchmarkQuery,
    BuildManifest,
    BuildManifestEntry,
    DatasetBundle,
    KBArtifacts,
    KnowledgeBase,
    RankedKB,
    RetrieveResult,
    RetrievedChunkResult,
    RouteResult,
)
from .retrieval.datasets import (
    cli_dataset_name as _cli_dataset_name,
    dataset_work_dir as _dataset_work_dir,
    is_beir_dataset as _is_beir_dataset,
    load_beir_corpus_dataset,
    load_beir_dataset,
    load_kb_registry_dataset,
    load_scifact_dataset,
    load_uda_dataset,
    safe_filename as _safe_filename,
)
from .retrieval.embedder import BenchmarkEmbedder
from .schemas import Chunk, Node


def build_kb_profiles(kbs: list[KnowledgeBase], config: Config) -> BuildManifest:
    if not kbs:
        raise ValueError("build_kb_profiles requires at least one knowledge base.")

    dataset_name = _manifest_dataset_name(kbs, config)
    dataset_dir = _dataset_work_dir(config, dataset_name)
    if _can_batch_document_kbs(kbs):
        entries = _build_document_kbs_batched(kbs, config, dataset_dir)
    else:
        entries = _build_kbs_individually(kbs, config, dataset_dir)

    manifest_path = dataset_dir / str(config.benchmark.get("files", {}).get("manifest", "kb_manifest.json"))
    _write_json(
        manifest_path,
        {
            "dataset_name": dataset_name,
            "entries": [asdict(entry) for entry in sorted(entries, key=lambda item: item.kb_id)],
        },
    )
    return BuildManifest(dataset_name=dataset_name, manifest_path=manifest_path.as_posix(), entries=entries)


def load_manifest(path: str | Path) -> BuildManifest:
    payload = _read_json(Path(path))
    dataset_name = str(payload.get("dataset_name", "")).strip()
    raw_entries = payload.get("entries", [])
    entries = [BuildManifestEntry(**item) for item in raw_entries if isinstance(item, dict)]
    return BuildManifest(dataset_name=dataset_name, manifest_path=str(path), entries=entries)


def route_queries(queries: list[BenchmarkQuery], manifest: BuildManifest, config: Config) -> list[RouteResult]:
    return _route_queries_for_system(queries, manifest, config, system=str(config.benchmark.get("active_system", SYSTEM_PROFILE_TREE)))


def retrieve_for_queries(
    queries: list[BenchmarkQuery],
    routes: list[RouteResult],
    manifest: BuildManifest,
    config: Config,
) -> list[RetrieveResult]:
    route_by_qid = {route.qid: route for route in routes}
    artifacts = _load_artifacts(manifest)
    embedder = BenchmarkEmbedder(config)
    active_system = str(config.benchmark.get("active_system", SYSTEM_PROFILE_TREE))
    return [
        _retrieve_single_query(query, route_by_qid[query.qid], artifacts, embedder, config, system=active_system)
        for query in queries
        if query.qid in route_by_qid
    ]


def run_scifact_benchmark(config: Config) -> dict[str, Any]:
    bundle = load_scifact_dataset(config)
    manifest = build_kb_profiles(bundle.kbs, config)
    build_timings = _aggregate_build_timings(manifest)
    comparison = _run_standard_benchmark_systems(bundle.queries, manifest, config, bundle.dataset_name, build_timings)
    summary = {"dataset": bundle.dataset_name, "systems": comparison, "manifest_path": manifest.manifest_path, "build_timings": build_timings}
    _write_comparison_outputs(config, bundle.dataset_name, comparison, summary)
    return summary


def run_beir_corpus_benchmark(config: Config, dataset_name: str | None = None) -> dict[str, Any]:
    bundle = load_beir_corpus_dataset(config, dataset_name=dataset_name)
    manifest = build_kb_profiles(bundle.kbs, config)
    artifacts = _load_artifacts(manifest)
    if len(artifacts) != 1:
        raise RuntimeError(f"Expected exactly one corpus artifact for {bundle.dataset_name}, got {len(artifacts)}")
    corpus_artifact = next(iter(artifacts.values()))
    build_timings = _aggregate_build_timings(manifest)
    comparison = _run_corpus_benchmark_systems(bundle.queries, corpus_artifact, config, bundle.dataset_name, build_timings)

    summary = {
        "dataset": bundle.dataset_name,
        "systems": comparison,
        "manifest_path": manifest.manifest_path,
        "mode": "beir_corpus",
        "build_timings": build_timings,
    }
    _write_comparison_outputs(config, bundle.dataset_name, comparison, summary)
    return summary


def run_beir_benchmark(config: Config, dataset_name: str | None = None) -> dict[str, Any]:
    bundle = load_beir_dataset(config, dataset_name=dataset_name)
    manifest = build_kb_profiles(bundle.kbs, config)
    build_timings = _aggregate_build_timings(manifest)
    comparison = _run_standard_benchmark_systems(bundle.queries, manifest, config, bundle.dataset_name, build_timings)
    summary = {"dataset": bundle.dataset_name, "systems": comparison, "manifest_path": manifest.manifest_path, "build_timings": build_timings}
    _write_comparison_outputs(config, bundle.dataset_name, comparison, summary)
    return summary


def run_registry_routing_benchmark(config: Config) -> dict[str, Any]:
    bundle = load_kb_registry_dataset(config)
    if not bundle.queries:
        raise ValueError("benchmark.query_file is required to evaluate routing for registry-backed KBs.")
    manifest = build_kb_profiles(bundle.kbs, config)
    build_timings = _aggregate_build_timings(manifest)
    comparison = _run_standard_benchmark_systems(bundle.queries, manifest, config, bundle.dataset_name, build_timings)
    summary = {"dataset": bundle.dataset_name, "systems": comparison, "manifest_path": manifest.manifest_path, "build_timings": build_timings}
    _write_comparison_outputs(config, bundle.dataset_name, comparison, summary)
    return summary


def run_benchmark_cli(config: Config, mode: str) -> dict[str, Any]:
    normalized = mode.strip().lower()
    if normalized == "build-kbs":
        bundle = _load_bundle_for_cli(config)
        manifest = build_kb_profiles(bundle.kbs, config)
        return {"mode": normalized, "manifest_path": manifest.manifest_path, "dataset": manifest.dataset_name}
    if normalized == "eval-routing":
        return run_registry_routing_benchmark(config) if _has_kb_registry(config) else run_beir_corpus_benchmark(config, dataset_name=_cli_dataset_name(config))
    raise ValueError(f"Unsupported benchmark mode: {mode}")


def export_routing_run(results: list[RouteResult], path: str | Path) -> None:
    rows = []
    for item in results:
        rows.append(
            {
                "qid": item.qid,
                "system": item.system,
                "gold_kb_id": item.gold_kb_id,
                "relevant_kb_ids": list(item.relevant_kb_ids),
                "ranked_kbs": [asdict(rank) for rank in item.ranked_kbs],
                "metadata": item.metadata,
            }
        )
    _write_jsonl(Path(path), rows)


def export_retrieval_run(results: list[RetrieveResult], path: str | Path) -> None:
    rows = []
    for item in results:
        rows.append(
            {
                "qid": item.qid,
                "kb_id": item.kb_id,
                "system": item.system,
                "gold_kb_id": item.gold_kb_id,
                "relevant_kb_ids": list(item.relevant_kb_ids),
                "routed_kbs": [asdict(rank) for rank in item.routed_kbs],
                "document_scores": [asdict(rank) for rank in item.document_scores],
                "branch_node_ids": list(item.branch_node_ids),
                "search_latency_ms": round(float(item.search_latency_ms), 3),
                "ranked_chunks": [asdict(chunk) for chunk in item.ranked_chunks],
                "metadata": item.metadata,
            }
        )
    _write_jsonl(Path(path), rows)


def _run_standard_benchmark_systems(
    queries: list[BenchmarkQuery],
    manifest: BuildManifest,
    config: Config,
    dataset_name: str,
    build_timings: dict[str, float],
) -> list[dict[str, Any]]:
    comparison: list[dict[str, Any]] = []
    artifacts = _load_artifacts(manifest)
    for system in _systems_to_run(config):
        routes = _route_queries_for_system(queries, manifest, config, system)
        embedder = BenchmarkEmbedder(config)
        retrieved = [
            _retrieve_single_query(query, _route_for_qid(routes, query.qid), artifacts, embedder, config, system)
            for query in queries
        ]
        _write_system_outputs(config, dataset_name, system, routes, retrieved)
        metrics = compute_routing_metrics(queries, routes, config) | compute_retrieval_metrics(queries, retrieved, config)
        comparison.append(_comparison_row(system, metrics, build_timings))
    return comparison


def _run_corpus_benchmark_systems(
    queries: list[BenchmarkQuery],
    artifact: KBArtifacts,
    config: Config,
    dataset_name: str,
    build_timings: dict[str, float],
) -> list[dict[str, Any]]:
    comparison: list[dict[str, Any]] = []
    route_kb_id = artifact.entry.kb_id
    for system in _systems_to_run(config):
        routes = [
            RouteResult(
                qid=query.qid,
                ranked_kbs=[RankedKB(kb_id=route_kb_id, score=1.0)],
                system=system,
                gold_kb_id=route_kb_id,
                relevant_kb_ids=[route_kb_id],
                metadata={"question": query.question, "dataset_mode": "beir_corpus"},
            )
            for query in queries
        ]
        embedder = BenchmarkEmbedder(config)
        retrieved = [_retrieve_single_query_corpus(query, artifact, embedder, config, system) for query in queries]
        _write_system_outputs(config, dataset_name, system, routes, retrieved)
        metrics = compute_retrieval_metrics(queries, retrieved, config)
        comparison.append(_comparison_row(system, metrics, build_timings))
    return comparison


def _write_system_outputs(
    config: Config,
    dataset_name: str,
    system: str,
    routes: list[RouteResult],
    retrieved: list[RetrieveResult],
) -> None:
    export_routing_run(routes, _system_file_path(config, dataset_name, system, "routing_run"))
    export_retrieval_run(retrieved, _system_file_path(config, dataset_name, system, "retrieval_run"))


def _systems_to_run(config: Config) -> list[str]:
    systems = [str(item).strip() for item in config.benchmark.get("systems", DEFAULT_SYSTEMS)]
    systems = [item for item in systems if item]
    if bool(config.benchmark.get("oracle_enabled", False)) and SYSTEM_ORACLE_TREE not in systems:
        systems.append(SYSTEM_ORACLE_TREE)
    return systems or list(DEFAULT_SYSTEMS)


def _routing_config(config: Config | None) -> RoutingConfig:
    if config is None:
        return RoutingConfig()
    raw = config.benchmark.get("routing", {})
    cfg = raw if isinstance(raw, dict) else {}
    mode = str(cfg.get("mode", ROUTING_MODE_LEGACY)).strip().lower() or ROUTING_MODE_LEGACY
    if mode not in ROUTING_MODES:
        raise ValueError(f"Unsupported benchmark.routing.mode: {mode}")
    return RoutingConfig(
        mode=mode,
        alpha=max(0.0, float(cfg.get("alpha", 0.5))),
        beta=max(0.0, float(cfg.get("beta", 0.5))),
        gamma=max(0.0, float(cfg.get("gamma", 0.2))),
        keyword_match=str(cfg.get("keyword_match", "token_overlap")).strip().lower() or "token_overlap",
    )


def _weighted_score(components: list[tuple[float, float]]) -> float:
    active = [(weight, score) for weight, score in components if weight > 0]
    if not active:
        return 0.0
    weight_total = sum(weight for weight, _ in active)
    if weight_total <= 0:
        return 0.0
    return sum(weight * score for weight, score in active) / weight_total


def _tokenize(text: str) -> set[str]:
    return {
        token
        for token in (piece.lower() for piece in TOKEN_RE.findall(text))
        if token and token not in ROUTING_STOPWORDS
    }


def _keyword_tokens(node: Node) -> set[str]:
    tokens: set[str] = set()
    for keyword in node.prototype_keywords or node.keywords:
        if not isinstance(keyword, str):
            continue
        tokens.update(_tokenize(keyword))
    return tokens


def _keyword_match_score(query_text: str, node_tokens: set[str], strategy: str) -> float:
    if strategy != "token_overlap":
        raise ValueError(f"Unsupported benchmark.routing.keyword_match: {strategy}")
    query_tokens = _tokenize(query_text)
    if not query_tokens or not node_tokens:
        return 0.0
    overlap = query_tokens & node_tokens
    if not overlap:
        return 0.0
    return float(len(overlap)) / math.sqrt(float(len(query_tokens)) * float(len(node_tokens)))


def _comparison_row(system: str, metrics: dict[str, Any], build_timings: dict[str, float]) -> dict[str, Any]:
    row = {
        "system": system,
        "Recall@1": round(float(metrics.get("DocRecall@1", metrics.get("Recall@1", 0.0))), 6),
        "Recall@10": round(float(metrics.get("DocRecall@10", metrics.get("Recall@10", 0.0))), 6),
        "Recall@50": round(float(metrics.get("DocRecall@50", metrics.get("Recall@50", 0.0))), 6),
        "Recall@100": round(float(metrics.get("DocRecall@100", metrics.get("Recall@100", 0.0))), 6),
        "RetrievalTotalSeconds": round(float(metrics.get("SearchTotalSeconds", 0.0)), 3),
        "ClusterBuildSeconds": round(float(build_timings.get("ClusterBuildSeconds", 0.0)), 3),
        "KeywordExtractionSeconds": round(float(build_timings.get("KeywordExtractionSeconds", 0.0)), 3),
    }
    return row


def _aggregate_build_timings(manifest: BuildManifest) -> dict[str, float]:
    total_cluster_build = 0.0
    total_keyword_extraction = 0.0
    for entry in manifest.entries:
        build_report_path = Path(entry.artifact_dir) / "build_report.json"
        if not build_report_path.exists():
            continue
        payload = _read_json(build_report_path)
        timings = payload.get("timings", {})
        if not isinstance(timings, dict):
            continue
        total_cluster_build += float(timings.get("leaf_build", 0.0)) + float(timings.get("tree_build", 0.0))
        total_keyword_extraction += float(timings.get("keyword_profiles", 0.0))
    return {
        "ClusterBuildSeconds": round(total_cluster_build, 3),
        "KeywordExtractionSeconds": round(total_keyword_extraction, 3),
    }


def _write_comparison_outputs(config: Config, dataset_name: str, comparison: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    dataset_dir = _dataset_work_dir(config, dataset_name)
    files_cfg = dict(config.benchmark.get("files", {}))
    _write_json(dataset_dir / str(files_cfg.get("comparison", "comparison.json")), comparison)
    comparison_csv = str(files_cfg.get("comparison_csv", "comparison.csv")).strip()
    if comparison_csv:
        _write_comparison_csv(dataset_dir / comparison_csv, comparison)
    _write_json(dataset_dir / str(files_cfg.get("summary", "benchmark_summary.json")), summary)


def _write_comparison_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    header: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in header:
                header.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, ensure_ascii=False)
                    if isinstance(value, (dict, list))
                    else value
                    for key, value in row.items()
                }
            )


def _has_kb_registry(config: Config) -> bool:
    registry = config.benchmark.get("kb_registry", [])
    return isinstance(registry, list) and len(registry) > 0


def _load_bundle_for_cli(config: Config) -> DatasetBundle:
    if _has_kb_registry(config):
        return load_kb_registry_dataset(config)
    dataset_name = _cli_dataset_name(config)
    return load_beir_corpus_dataset(config, dataset_name=dataset_name) if _is_beir_dataset(config, dataset_name) else load_uda_dataset(config, dataset_name=dataset_name)


def _build_document_kbs_batched(kbs: list[KnowledgeBase], config: Config, dataset_dir: Path) -> list[BuildManifestEntry]:
    staged_dir = dataset_dir / "staged_kbs"
    staged_mapping = _stage_kbs(kbs, staged_dir)

    build_cfg = _clone_config(config)
    build_cfg.input["source_dir"] = staged_dir.as_posix()
    build_cfg.input["source_format"] = "files"
    build_cfg.input["jsonl_path"] = ""
    build_cfg.input["glob_patterns"] = _staged_glob_patterns(staged_mapping.keys())
    build_cfg.output["dir"] = (dataset_dir / "profile_builds").as_posix()
    build_cfg.output["runs_dir"] = (dataset_dir / "profile_builds" / "runs").as_posix()
    build_cfg.output["latest_pointer_file"] = (dataset_dir / "profile_builds" / "latest_run.json").as_posix()
    build_cfg.output["skip_existing"] = bool(config.benchmark.get("skip_existing_builds", True))
    build_cfg.output["corpus"]["enabled"] = False

    result = run_pipeline(build_cfg)
    by_source = {_normalize_path(path): kb for path, kb in staged_mapping.items()}
    run_by_source: dict[str, dict[str, Any]] = {}
    for run in result.get("runs", []):
        source_path = str(run.get("source_path", "")).strip()
        if not source_path:
            continue
        normalized = _normalize_path(source_path)
        if normalized in by_source and run.get("status") in {"success", "skipped"}:
            run_by_source[normalized] = run

    entries: list[BuildManifestEntry] = []
    missing: list[str] = []
    for normalized_source, kb in by_source.items():
        run = run_by_source.get(normalized_source)
        if run is None:
            missing.append(kb.kb_id)
            continue
        entry = _manifest_entry_from_run(kb, run)
        if entry is None:
            missing.append(kb.kb_id)
            continue
        entries.append(entry)
    if missing:
        raise RuntimeError(f"Profile builds missing for KB ids: {', '.join(sorted(missing))}")
    return entries


def _build_kbs_individually(kbs: list[KnowledgeBase], config: Config, dataset_dir: Path) -> list[BuildManifestEntry]:
    entries: list[BuildManifestEntry] = []
    missing: list[str] = []
    for kb in kbs:
        run = _build_single_kb(kb, config, dataset_dir)
        entry = _manifest_entry_from_run(kb, run)
        if entry is None:
            missing.append(kb.kb_id)
            continue
        entries.append(entry)
    if missing:
        raise RuntimeError(f"Profile builds missing for KB ids: {', '.join(sorted(missing))}")
    return entries


def _build_single_kb(kb: KnowledgeBase, config: Config, dataset_dir: Path) -> dict[str, Any]:
    build_cfg = _clone_config(config)
    safe_kb_id = _safe_filename(kb.kb_id)
    build_root = dataset_dir / "profile_builds" / safe_kb_id
    build_cfg.output["dir"] = build_root.as_posix()
    build_cfg.output["runs_dir"] = (build_root / "runs").as_posix()
    build_cfg.output["latest_pointer_file"] = (build_root / "latest_run.json").as_posix()
    build_cfg.output["skip_existing"] = bool(config.benchmark.get("skip_existing_builds", True))

    source_path = Path(kb.source_path).resolve()
    build_cfg.input["source_format"] = kb.source_format
    if kb.build_scope == "corpus":
        if kb.source_format in {"jsonl", "beir_jsonl", "scifact_jsonl"}:
            build_cfg.input["source_dir"] = source_path.as_posix()
            build_cfg.input["jsonl_path"] = source_path.as_posix()
            build_cfg.input["glob_patterns"] = []
        else:
            build_cfg.input["source_dir"] = source_path.as_posix()
            build_cfg.input["jsonl_path"] = ""
            build_cfg.input["glob_patterns"] = list(kb.glob_patterns or config.input.get("glob_patterns", ["**/*.txt"]))
        build_cfg.output["corpus"]["enabled"] = True
        build_cfg.output["corpus"]["slug"] = safe_kb_id
        build_cfg.output["corpus"]["label"] = str(kb.metadata.get("label", kb.kb_id))
    else:
        staged_dir = build_root / "staged_kbs"
        staged_mapping = _stage_kbs([kb], staged_dir)
        build_cfg.input["source_dir"] = staged_dir.as_posix()
        build_cfg.input["jsonl_path"] = ""
        build_cfg.input["source_format"] = "files"
        build_cfg.input["glob_patterns"] = _staged_glob_patterns(staged_mapping.keys())
        build_cfg.output["corpus"]["enabled"] = False

    result = run_pipeline(build_cfg)
    candidates = [run for run in result.get("runs", []) if run.get("status") in {"success", "skipped"}]
    preferred_run_type = "corpus" if kb.build_scope == "corpus" else "document"
    selected = next((run for run in candidates if str(run.get("run_type", "")) == preferred_run_type), None)
    if selected is None and preferred_run_type == "corpus":
        selected = next((run for run in candidates if str(run.get("run_type", "")) == "document"), None)
    if selected is None:
        raise RuntimeError(f"Profile build missing for KB id={kb.kb_id}")
    return selected


def _manifest_entry_from_run(kb: KnowledgeBase, run: dict[str, Any]) -> BuildManifestEntry | None:
    run_id = str(run.get("run_id") or run.get("existing_run_id") or "").strip()
    artifact_dir = str(run.get("output_dir") or "").strip()
    if not run_id or not artifact_dir:
        return None
    return BuildManifestEntry(
        kb_id=kb.kb_id,
        dataset_name=kb.dataset_name,
        source_path=kb.source_path,
        run_id=run_id,
        artifact_dir=artifact_dir,
        build_scope=kb.build_scope,
        metadata=dict(kb.metadata),
    )


def _can_batch_document_kbs(kbs: list[KnowledgeBase]) -> bool:
    return (
        bool(kbs)
        and all(kb.build_scope == "document" and kb.source_format == "files" for kb in kbs)
        and len({kb.dataset_name for kb in kbs if kb.dataset_name}) == 1
    )


def _manifest_dataset_name(kbs: list[KnowledgeBase], config: Config) -> str:
    names = {kb.dataset_name for kb in kbs if kb.dataset_name}
    if len(names) == 1:
        return next(iter(names))
    configured = str(config.benchmark.get("datasets", {}).get("dataset_name", "")).strip()
    if configured:
        return configured
    return "multi-kb"


def _route_queries_for_system(
    queries: list[BenchmarkQuery],
    manifest: BuildManifest,
    config: Config,
    system: str,
) -> list[RouteResult]:
    artifacts = _load_artifacts(manifest)
    embedder = BenchmarkEmbedder(config)
    results: list[RouteResult] = []
    route_top_k = max(1, int(config.benchmark.get("route_top_k", 3)))

    for query in queries:
        if system == SYSTEM_ORACLE_TREE:
            ranked = [RankedKB(kb_id=query.gold_kb_id, score=1.0)]
        elif system == SYSTEM_HYBRID_GLOBAL:
            ranked = _hybrid_global_doc_ranking(query.question, artifacts, embedder, route_top_k, config)
        elif system == SYSTEM_RAW_GLOBAL:
            ranked = _raw_global_doc_ranking(query.question, artifacts, embedder, route_top_k)
        else:
            ranked = _profile_doc_ranking(query.question, artifacts, embedder, route_top_k, config)
        results.append(
            RouteResult(
                qid=query.qid,
                ranked_kbs=ranked,
                system=system,
                gold_kb_id=query.gold_kb_id,
                relevant_kb_ids=_relevant_kb_ids(query),
                metadata={"question": query.question},
            )
        )
    return results


def _route_for_qid(routes: list[RouteResult], qid: str) -> RouteResult:
    for route in routes:
        if route.qid == qid:
            return route
    raise KeyError(f"Route missing for qid={qid}")


def _route_limit(config: Config) -> int:
    return max(1, int(config.benchmark.get("route_top_k", 3)))


def _top_result_kb_id(ranked_chunks: list[RetrievedChunkResult], fallback_kb_id: str) -> str:
    return ranked_chunks[0].kb_id if ranked_chunks else fallback_kb_id


def _build_retrieve_result(
    *,
    query: BenchmarkQuery,
    system: str,
    routed_kbs: list[RankedKB],
    ranked_chunks: list[RetrievedChunkResult],
    document_scores: list[RankedKB],
    branch_node_ids: list[str],
    search_started_at: float,
    metadata: dict[str, Any],
    kb_id: str,
) -> RetrieveResult:
    latency_ms = (time.perf_counter() - search_started_at) * 1000.0
    return RetrieveResult(
        qid=query.qid,
        kb_id=kb_id,
        system=system,
        routed_kbs=routed_kbs,
        ranked_chunks=ranked_chunks,
        branch_node_ids=branch_node_ids,
        document_scores=document_scores,
        gold_kb_id=query.gold_kb_id,
        relevant_kb_ids=_relevant_kb_ids(query),
        search_latency_ms=round(latency_ms, 3),
        metadata=metadata,
    )


def _retrieve_single_query(
    query: BenchmarkQuery,
    route: RouteResult,
    artifacts: dict[str, KBArtifacts],
    embedder: BenchmarkEmbedder,
    config: Config,
    system: str,
) -> RetrieveResult:
    chunk_top_k = max(1, int(config.benchmark.get("chunk_top_k", 8)))
    branch_top_k = max(1, int(config.benchmark.get("branch_top_k", 2)))
    routed = route.ranked_kbs[: _route_limit(config)]
    started_at = time.perf_counter()

    if system == SYSTEM_RAW_GLOBAL:
        ranked_chunks, doc_scores = _retrieve_raw_global(query.question, artifacts, embedder, chunk_top_k)
        routed_doc_scores = doc_scores[: _route_limit(config)]
        fallback_kb_id = routed[0].kb_id if routed else query.gold_kb_id
        return _build_retrieve_result(
            query=query,
            system=system,
            routed_kbs=routed_doc_scores,
            ranked_chunks=ranked_chunks,
            document_scores=doc_scores,
            branch_node_ids=[],
            search_started_at=started_at,
            metadata={"question": query.question},
            kb_id=_top_result_kb_id(ranked_chunks, fallback_kb_id),
        )
    if system == SYSTEM_HYBRID_GLOBAL:
        ranked_chunks, doc_scores = _retrieve_hybrid_global(query.question, artifacts, embedder, chunk_top_k, config)
        routed_doc_scores = doc_scores[: _route_limit(config)]
        fallback_kb_id = routed[0].kb_id if routed else query.gold_kb_id
        return _build_retrieve_result(
            query=query,
            system=system,
            routed_kbs=routed_doc_scores,
            ranked_chunks=ranked_chunks,
            document_scores=doc_scores,
            branch_node_ids=[],
            search_started_at=started_at,
            metadata={"question": query.question},
            kb_id=_top_result_kb_id(ranked_chunks, fallback_kb_id),
        )

    if system == SYSTEM_ORACLE_TREE:
        routed = [RankedKB(kb_id=query.gold_kb_id, score=1.0)]

    selected_artifacts = [artifact for artifact in artifacts.values() if any(rank.kb_id == artifact.entry.kb_id for rank in routed)]
    diagnostics: dict[str, Any] = {}
    if system == SYSTEM_PROFILE_RAW:
        ranked_chunks, doc_scores = _retrieve_within_kbs_raw(query.question, selected_artifacts, embedder, chunk_top_k)
        branch_ids: list[str] = []
    else:
        ranked_chunks, doc_scores, branch_ids, diagnostics = _retrieve_within_kbs_tree(
            query.question,
            selected_artifacts,
            embedder,
            config,
            chunk_top_k=chunk_top_k,
            branch_top_k=branch_top_k,
        )

    metadata = {"question": query.question}
    if diagnostics:
        metadata["routing_diagnostics"] = _finalize_routing_diagnostics(query, selected_artifacts, diagnostics, config)

    fallback_kb_id = routed[0].kb_id if routed else query.gold_kb_id
    return _build_retrieve_result(
        query=query,
        system=system,
        routed_kbs=routed,
        ranked_chunks=ranked_chunks,
        document_scores=doc_scores,
        branch_node_ids=branch_ids,
        search_started_at=started_at,
        metadata=metadata,
        kb_id=_top_result_kb_id(ranked_chunks, fallback_kb_id),
    )


def _retrieve_single_query_corpus(
    query: BenchmarkQuery,
    artifact: KBArtifacts,
    embedder: BenchmarkEmbedder,
    config: Config,
    system: str,
) -> RetrieveResult:
    chunk_top_k = max(1, int(config.benchmark.get("chunk_top_k", 8)))
    branch_top_k = max(1, int(config.benchmark.get("branch_top_k", 2)))
    routed = [RankedKB(kb_id=artifact.entry.kb_id, score=1.0)]
    started_at = time.perf_counter()
    diagnostics: dict[str, Any] = {}

    if system == SYSTEM_RAW_GLOBAL:
        ranked_chunks, doc_scores = _retrieve_corpus_raw(query.question, artifact, embedder, chunk_top_k)
        branch_ids: list[str] = []
    elif system == SYSTEM_HYBRID_GLOBAL:
        ranked_chunks, doc_scores = _retrieve_corpus_hybrid(query.question, artifact, embedder, chunk_top_k, config)
        branch_ids = []
    elif system == SYSTEM_PROFILE_RAW:
        ranked_chunks, doc_scores = _retrieve_corpus_raw(query.question, artifact, embedder, chunk_top_k)
        branch_ids = []
    else:
        ranked_chunks, doc_scores, branch_ids, diagnostics = _retrieve_corpus_tree(
            query.question,
            artifact,
            embedder,
            config,
            chunk_top_k=chunk_top_k,
            branch_top_k=branch_top_k,
        )

    metadata = {"question": query.question, "dataset_mode": "beir_corpus"}
    if diagnostics:
        metadata["routing_diagnostics"] = _finalize_routing_diagnostics(query, [artifact], diagnostics, config)

    return _build_retrieve_result(
        query=query,
        system=system,
        routed_kbs=routed,
        ranked_chunks=ranked_chunks,
        document_scores=doc_scores,
        branch_node_ids=branch_ids,
        search_started_at=started_at,
        metadata=metadata,
        kb_id=artifact.entry.kb_id,
    )


def _profile_doc_ranking(
    question: str,
    artifacts: dict[str, KBArtifacts],
    embedder: BenchmarkEmbedder,
    top_k: int,
    config: Config,
) -> list[RankedKB]:
    query_vec = embedder.embed_query(question)
    ranked: list[RankedKB] = []
    for artifact in artifacts.values():
        score, _ = _best_node_match(query_vec, artifact, embedder, config=config, query_text=question)
        ranked.append(RankedKB(kb_id=artifact.entry.kb_id, score=round(score, 6)))
    ranked.sort(key=lambda item: (-item.score, item.kb_id))
    return ranked[:top_k]


def _raw_global_doc_ranking(
    question: str,
    artifacts: dict[str, KBArtifacts],
    embedder: BenchmarkEmbedder,
    top_k: int,
) -> list[RankedKB]:
    _, doc_scores = _retrieve_raw_global(question, artifacts, embedder, max(1, top_k))
    return doc_scores[:top_k]


def _hybrid_global_doc_ranking(
    question: str,
    artifacts: dict[str, KBArtifacts],
    embedder: BenchmarkEmbedder,
    top_k: int,
    config: Config,
) -> list[RankedKB]:
    _, doc_scores = _retrieve_hybrid_global(question, artifacts, embedder, max(1, top_k), config)
    return doc_scores[:top_k]


def _retrieve_raw_global(
    question: str,
    artifacts: dict[str, KBArtifacts],
    embedder: BenchmarkEmbedder,
    chunk_top_k: int,
) -> tuple[list[RetrievedChunkResult], list[RankedKB]]:
    query_vec = embedder.embed_query(question)
    ranked_chunks: list[RetrievedChunkResult] = []
    doc_scores: dict[str, float] = {}
    for artifact in artifacts.values():
        _ensure_chunk_embeddings(artifact, embedder)
        assert artifact.chunk_embeddings is not None
        scores = _cosine_scores(query_vec, artifact.chunk_embeddings)
        for idx, chunk in enumerate(artifact.chunks):
            score = float(scores[idx])
            kb_id = artifact.entry.kb_id
            doc_scores[kb_id] = max(doc_scores.get(kb_id, -1.0), score)
            ranked_chunks.append(_chunk_result(artifact, chunk, score))
    ranked_chunks.sort(key=lambda item: (-item.score, item.kb_id, item.chunk_id))
    doc_ranking = [RankedKB(kb_id=kb_id, score=round(score, 6)) for kb_id, score in sorted(doc_scores.items(), key=lambda item: (-item[1], item[0]))]
    return ranked_chunks[:chunk_top_k], doc_ranking


def _retrieve_corpus_raw(
    question: str,
    artifact: KBArtifacts,
    embedder: BenchmarkEmbedder,
    chunk_top_k: int,
) -> tuple[list[RetrievedChunkResult], list[RankedKB]]:
    query_vec = embedder.embed_query(question)
    _ensure_chunk_embeddings(artifact, embedder)
    assert artifact.chunk_embeddings is not None
    scores = _cosine_scores(query_vec, artifact.chunk_embeddings)
    doc_scores: dict[str, float] = {}
    ranked_chunks: list[RetrievedChunkResult] = []
    for idx, chunk in enumerate(artifact.chunks):
        score = float(scores[idx])
        doc_id = _corpus_doc_key(chunk)
        doc_scores[doc_id] = max(doc_scores.get(doc_id, -1.0), score)
        ranked_chunks.append(_chunk_result(artifact, chunk, score))
    ranked_chunks.sort(key=lambda item: (-item.score, item.metadata.get("external_doc_id", ""), item.chunk_id))
    ranking = [
        RankedKB(kb_id=doc_id, score=round(score, 6))
        for doc_id, score in sorted(doc_scores.items(), key=lambda item: (-item[1], item[0]))
    ]
    return ranked_chunks[:chunk_top_k], ranking


def _retrieve_corpus_hybrid(
    question: str,
    artifact: KBArtifacts,
    embedder: BenchmarkEmbedder,
    chunk_top_k: int,
    config: Config,
) -> tuple[list[RetrievedChunkResult], list[RankedKB]]:
    query_vec = embedder.embed_query(question)
    _ensure_doc_embeddings(artifact, embedder)
    assert artifact.doc_embeddings is not None

    dense_scores = _cosine_scores(query_vec, artifact.doc_embeddings)
    dense_ranking = [artifact.doc_ids[idx] for idx in sorted(range(len(artifact.doc_ids)), key=lambda i: (-float(dense_scores[i]), artifact.doc_ids[i]))]
    bm25_scores = _bm25_scores(
        question,
        artifact,
        k1=float(config.benchmark.get("bm25_k1", 1.5)),
        b=float(config.benchmark.get("bm25_b", 0.75)),
    )
    bm25_ranking = [artifact.doc_ids[idx] for idx in sorted(range(len(artifact.doc_ids)), key=lambda i: (-float(bm25_scores[i]), artifact.doc_ids[i]))]
    fused = _rrf_fuse_rankings(
        [dense_ranking, bm25_ranking],
        k=max(1, int(config.benchmark.get("rrf_k", 60))),
    )
    ranking = [RankedKB(kb_id=doc_id, score=round(float(score), 6)) for doc_id, score in fused]
    top_doc_ids = [item.kb_id for item in ranking[: max(chunk_top_k, 10)]]
    ranked_chunks = _rank_chunks_within_docs(query_vec, artifact, embedder, top_doc_ids, chunk_top_k)
    return ranked_chunks, ranking


def _retrieve_within_kbs_raw(
    question: str,
    artifacts: list[KBArtifacts],
    embedder: BenchmarkEmbedder,
    chunk_top_k: int,
) -> tuple[list[RetrievedChunkResult], list[RankedKB]]:
    query_vec = embedder.embed_query(question)
    ranked_chunks: list[RetrievedChunkResult] = []
    doc_scores: dict[str, float] = {}
    for artifact in artifacts:
        _ensure_chunk_embeddings(artifact, embedder)
        assert artifact.chunk_embeddings is not None
        scores = _cosine_scores(query_vec, artifact.chunk_embeddings)
        for idx, chunk in enumerate(artifact.chunks):
            score = float(scores[idx])
            kb_id = artifact.entry.kb_id
            doc_scores[kb_id] = max(doc_scores.get(kb_id, -1.0), score)
            ranked_chunks.append(_chunk_result(artifact, chunk, score))
    ranked_chunks.sort(key=lambda item: (-item.score, item.kb_id, item.chunk_id))
    ranking = [RankedKB(kb_id=kb_id, score=round(score, 6)) for kb_id, score in sorted(doc_scores.items(), key=lambda item: (-item[1], item[0]))]
    return ranked_chunks[:chunk_top_k], ranking


def _retrieve_hybrid_global(
    question: str,
    artifacts: dict[str, KBArtifacts],
    embedder: BenchmarkEmbedder,
    chunk_top_k: int,
    config: Config,
) -> tuple[list[RetrievedChunkResult], list[RankedKB]]:
    query_vec = embedder.embed_query(question)
    kb_scores: dict[str, float] = {}
    ranked_chunks: list[RetrievedChunkResult] = []
    per_artifact_doc_limit = max(chunk_top_k, int(config.benchmark.get("hybrid_top_docs_per_kb", 10)))

    for artifact in artifacts.values():
        ranking_chunks, doc_ranking = _retrieve_corpus_hybrid(question, artifact, embedder, per_artifact_doc_limit, config)
        if doc_ranking:
            kb_scores[artifact.entry.kb_id] = float(doc_ranking[0].score)
        ranked_chunks.extend(ranking_chunks)

    ranked_chunks.sort(key=lambda item: (-item.score, item.kb_id, item.chunk_id))
    ranking = [RankedKB(kb_id=kb_id, score=round(score, 6)) for kb_id, score in sorted(kb_scores.items(), key=lambda item: (-item[1], item[0]))]
    return ranked_chunks[:chunk_top_k], ranking


def _retrieve_within_kbs_tree(
    question: str,
    artifacts: list[KBArtifacts],
    embedder: BenchmarkEmbedder,
    config: Config,
    *,
    chunk_top_k: int,
    branch_top_k: int,
) -> tuple[list[RetrievedChunkResult], list[RankedKB], list[str], dict[str, Any]]:
    query_vec = embedder.embed_query(question)
    ranked_chunks: list[RetrievedChunkResult] = []
    doc_scores: dict[str, float] = {}
    selected_branch_ids: list[str] = []
    per_artifact_diagnostics: list[dict[str, Any]] = []

    for artifact in artifacts:
        _ensure_chunk_embeddings(artifact, embedder)
        assert artifact.chunk_embeddings is not None
        branch_ids, diagnostic_payload = _select_branch_nodes(query_vec, artifact, embedder, question, config, branch_top_k)
        selected_branch_ids.extend(branch_ids)
        per_artifact_diagnostics.append(diagnostic_payload)
        candidate_ids: list[str] = []
        for node_id in branch_ids:
            candidate_ids.extend(artifact.descendant_chunk_ids.get(node_id, []))
        candidate_ids = list(dict.fromkeys(candidate_ids))
        if not candidate_ids:
            candidate_ids = [chunk.chunk_id for chunk in artifact.chunks]
        index_lookup = {chunk.chunk_id: idx for idx, chunk in enumerate(artifact.chunks)}
        candidate_indices = [index_lookup[cid] for cid in candidate_ids if cid in index_lookup]
        if not candidate_indices:
            continue
        scores = _cosine_scores(query_vec, artifact.chunk_embeddings[candidate_indices])
        local_best = -1.0
        for relative_idx, score in enumerate(scores.tolist()):
            chunk = artifact.chunks[candidate_indices[relative_idx]]
            score_value = float(score)
            local_best = max(local_best, score_value)
            ranked_chunks.append(_chunk_result(artifact, chunk, score_value))
        doc_scores[artifact.entry.kb_id] = local_best

    ranked_chunks.sort(key=lambda item: (-item.score, item.kb_id, item.chunk_id))
    ranking = [RankedKB(kb_id=kb_id, score=round(score, 6)) for kb_id, score in sorted(doc_scores.items(), key=lambda item: (-item[1], item[0]))]
    diagnostics = _merge_routing_diagnostics(per_artifact_diagnostics)
    return ranked_chunks[:chunk_top_k], ranking, selected_branch_ids, diagnostics


def _retrieve_corpus_tree(
    question: str,
    artifact: KBArtifacts,
    embedder: BenchmarkEmbedder,
    config: Config,
    *,
    chunk_top_k: int,
    branch_top_k: int,
) -> tuple[list[RetrievedChunkResult], list[RankedKB], list[str], dict[str, Any]]:
    query_vec = embedder.embed_query(question)
    _ensure_doc_embeddings(artifact, embedder)
    assert artifact.doc_embeddings is not None

    branch_ids, diagnostics = _select_branch_nodes(query_vec, artifact, embedder, question, config, branch_top_k)
    candidate_ids: list[str] = []
    for node_id in branch_ids:
        candidate_ids.extend(artifact.descendant_chunk_ids.get(node_id, []))
    candidate_ids = list(dict.fromkeys(candidate_ids))
    if not candidate_ids:
        candidate_ids = [chunk.chunk_id for chunk in artifact.chunks]

    candidate_doc_ids = list(
        dict.fromkeys(_corpus_doc_key(artifact.chunk_by_id[cid]) for cid in candidate_ids if cid in artifact.chunk_by_id)
    )
    doc_index = {doc_id: idx for idx, doc_id in enumerate(artifact.doc_ids)}
    candidate_doc_indices = [doc_index[doc_id] for doc_id in candidate_doc_ids if doc_id in doc_index]
    ranking: list[RankedKB] = []
    top_doc_ids: list[str] = []
    if candidate_doc_indices:
        scores = _cosine_scores(query_vec, artifact.doc_embeddings[candidate_doc_indices])
        ranked_doc_pairs = sorted(
            zip(candidate_doc_indices, scores.tolist(), strict=True),
            key=lambda item: (-float(item[1]), artifact.doc_ids[item[0]]),
        )
        ranking = [RankedKB(kb_id=artifact.doc_ids[idx], score=round(float(score), 6)) for idx, score in ranked_doc_pairs]
        top_doc_ids = [item.kb_id for item in ranking[: max(chunk_top_k, 10)]]

    ranked_chunks = _rank_chunks_within_docs(query_vec, artifact, embedder, top_doc_ids, chunk_top_k)
    return ranked_chunks, ranking, branch_ids, diagnostics


def _select_branch_nodes(
    query_vec: np.ndarray,
    artifact: KBArtifacts,
    embedder: BenchmarkEmbedder,
    query_text: str,
    config: Config,
    branch_top_k: int,
) -> tuple[list[str], dict[str, Any]]:
    score_rows = _score_node_rows(query_vec, artifact, embedder, config=config, query_text=query_text)
    if not score_rows:
        return [artifact.root_node_id], {"by_level": {}, "selected_branch_node_ids": [artifact.root_node_id]}
    non_root = [row for row in score_rows if row.node_id != artifact.root_node_id]
    if non_root:
        score_rows = non_root
    routing_cfg = _routing_config(config)
    if routing_cfg.mode == ROUTING_MODE_PARENT_ONLY_DESCENDANTS and score_rows:
        parent_level = max(int(row.level) for row in score_rows)
        branch_ids = [row.node_id for row in score_rows if int(row.level) == parent_level][:branch_top_k]
    else:
        branch_ids = [row.node_id for row in score_rows[:branch_top_k]]
    by_level = _top_nodes_by_level(score_rows, branch_top_k)
    return branch_ids, {"by_level": by_level, "selected_branch_node_ids": list(branch_ids)}


def _best_node_match(
    query_vec: np.ndarray,
    artifact: KBArtifacts,
    embedder: BenchmarkEmbedder,
    *,
    config: Config | None = None,
    query_text: str = "",
) -> tuple[float, str]:
    score_rows = _score_node_rows(query_vec, artifact, embedder, config=config, query_text=query_text)
    if not score_rows:
        return (0.0, artifact.root_node_id)
    return score_rows[0].score, score_rows[0].node_id


def _score_nodes(
    query_vec: np.ndarray,
    artifact: KBArtifacts,
    embedder: BenchmarkEmbedder,
    config: Config | None = None,
    query_text: str = "",
) -> list[tuple[str, float]]:
    return [(row.node_id, row.score) for row in _score_node_rows(query_vec, artifact, embedder, config=config, query_text=query_text)]


def _score_node_rows(
    query_vec: np.ndarray,
    artifact: KBArtifacts,
    embedder: BenchmarkEmbedder,
    *,
    config: Config | None = None,
    query_text: str = "",
) -> list[NodeScoreRow]:
    _ensure_node_embeddings(artifact, embedder)
    assert artifact.node_cluster_representation_vectors is not None

    routing_cfg = _routing_config(config)
    cluster_representation_scores = _cosine_scores(query_vec, artifact.node_cluster_representation_vectors)
    scored: list[NodeScoreRow] = []
    for idx, node in enumerate(artifact.nodes):
        keyword_score = _keyword_match_score(query_text, artifact.node_keyword_token_sets[idx], routing_cfg.keyword_match)
        combined = _combine_routing_score(
            routing_cfg,
            cluster_representation_score=float(cluster_representation_scores[idx]),
            keyword_score=float(keyword_score),
        )
        bonus = 1.0 + 0.05 * max(node.level, 0) + 0.02 * max(node.cohesion_score, 0.0)
        scored.append(NodeScoreRow(node_id=node.node_id, level=node.level, score=combined * bonus))
    scored.sort(key=lambda item: (-item.score, item.node_id))
    return scored


def _load_artifacts(manifest: BuildManifest) -> dict[str, KBArtifacts]:
    out: dict[str, KBArtifacts] = {}
    for entry in manifest.entries:
        artifact_dir = Path(entry.artifact_dir)
        tree = _read_json(artifact_dir / "tree_profile.json")
        chunk_rows = _read_jsonl(artifact_dir / "chunks.jsonl")
        nodes = [Node(**row) for row in tree.get("nodes", []) if isinstance(row, dict)]
        chunks = [Chunk(**row) for row in chunk_rows if isinstance(row, dict)]
        node_by_id = {node.node_id: node for node in nodes}
        chunk_by_id = {chunk.chunk_id: chunk for chunk in chunks}
        root_node_id = str(tree.get("root_node_id", "")).strip() or next(node.node_id for node in nodes if node.parent_id is None)
        descendant_chunk_ids = {node.node_id: _descendant_chunk_ids(node.node_id, node_by_id, chunk_by_id) for node in nodes}
        descendant_doc_ids = {
            node.node_id: list(
                dict.fromkeys(_corpus_doc_key(chunk_by_id[cid]) for cid in descendant_chunk_ids[node.node_id] if cid in chunk_by_id)
            )
            for node in nodes
        }
        chunk_index_by_id = {chunk.chunk_id: idx for idx, chunk in enumerate(chunks)}
        doc_ids, doc_texts, doc_chunk_ids, doc_term_freqs, doc_lengths, doc_idf, avg_doc_length = _build_doc_views(chunks)
        out[entry.kb_id] = KBArtifacts(
            entry=entry,
            nodes=nodes,
            chunks=chunks,
            node_by_id=node_by_id,
            chunk_by_id=chunk_by_id,
            root_node_id=root_node_id,
            descendant_chunk_ids=descendant_chunk_ids,
            descendant_doc_ids=descendant_doc_ids,
            doc_ids=doc_ids,
            doc_texts=doc_texts,
            doc_chunk_ids=doc_chunk_ids,
            doc_term_freqs=doc_term_freqs,
            doc_lengths=doc_lengths,
            doc_idf=doc_idf,
            avg_doc_length=avg_doc_length,
        )
    return out


def _ensure_node_embeddings(artifact: KBArtifacts, embedder: BenchmarkEmbedder) -> None:
    if artifact.node_cluster_representation_vectors is None:
        vectors: list[list[float]] = []
        default_dim = 0
        for node in artifact.nodes:
            for candidate in (node.prototype_embedding, node.centroid_vector, node.medoid_vector):
                if candidate:
                    default_dim = len(candidate)
                    break
            if default_dim:
                break
        for node in artifact.nodes:
            selected: list[float] | None = None
            for candidate in (node.prototype_embedding, node.centroid_vector, node.medoid_vector):
                if candidate and (default_dim == 0 or len(candidate) == default_dim):
                    selected = list(candidate)
                    break
            if selected is None:
                selected = [0.0] * default_dim
            vectors.append(selected)
        artifact.node_cluster_representation_vectors = np.asarray(vectors, dtype=float)
    if not artifact.node_keyword_token_sets:
        artifact.node_keyword_token_sets = [_keyword_tokens(node) for node in artifact.nodes]


def _ensure_chunk_embeddings(artifact: KBArtifacts, embedder: BenchmarkEmbedder) -> None:
    if artifact.chunk_embeddings is None:
        artifact.chunk_embeddings = embedder.embed_texts([_chunk_embedding_text(chunk) for chunk in artifact.chunks])


def _ensure_doc_embeddings(artifact: KBArtifacts, embedder: BenchmarkEmbedder) -> None:
    if artifact.doc_embeddings is None:
        artifact.doc_embeddings = embedder.embed_texts(artifact.doc_texts)


def _chunk_result(artifact: KBArtifacts, chunk: Chunk, score: float) -> RetrievedChunkResult:
    external_doc_id = _corpus_doc_key(chunk)
    return RetrievedChunkResult(
        chunk_id=chunk.chunk_id,
        kb_id=artifact.entry.kb_id,
        score=round(float(score), 6),
        snippet=_clip_text(chunk.text, 900),
        section=" / ".join(chunk.section_path),
        doc_title=chunk.doc_title,
        run_id=artifact.entry.run_id,
        metadata={"doc_id": chunk.doc_id, "doc_source_path": chunk.doc_source_path, "external_doc_id": external_doc_id},
    )


def _system_file_path(config: Config, dataset_name: str, system: str, file_key: str) -> Path:
    files_cfg = dict(config.benchmark.get("files", {}))
    filename = str(files_cfg.get(file_key, f"{file_key}.json")).strip() or f"{file_key}.json"
    return _dataset_work_dir(config, dataset_name) / _safe_filename(system) / filename


def _stage_kbs(kbs: list[KnowledgeBase], staged_dir: Path) -> dict[Path, KnowledgeBase]:
    if staged_dir.exists():
        shutil.rmtree(staged_dir)
    staged_dir.mkdir(parents=True, exist_ok=True)
    mapping: dict[Path, KnowledgeBase] = {}
    for kb in kbs:
        source = Path(kb.source_path).resolve()
        suffix = source.suffix or ".txt"
        staged = staged_dir / f"{_safe_filename(kb.kb_id)}{suffix}"
        _copy_or_link(source, staged)
        mapping[staged.resolve()] = kb
    return mapping


def _copy_or_link(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(FileNotFoundError):
        target.unlink()
    try:
        os.symlink(source.as_posix(), target.as_posix())
    except Exception:
        shutil.copy2(source, target)


def _staged_glob_patterns(paths: Iterable[Path]) -> list[str]:
    suffixes = sorted({path.suffix.lower() for path in paths if path.suffix})
    return [f"**/*{suffix}" for suffix in suffixes] or ["**/*.txt"]


def _clone_config(config: Config) -> Config:
    payload = {field.name: _deep_copy(getattr(config, field.name)) for field in fields(Config)}
    return Config(**payload)


def _deep_copy(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _deep_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_deep_copy(item) for item in value]
    return value


def _single_dataset_name(kbs: list[KnowledgeBase]) -> str:
    names = {kb.dataset_name for kb in kbs if kb.dataset_name}
    if len(names) != 1:
        raise ValueError(f"Expected one dataset per build, got: {sorted(names)}")
    return next(iter(names))


def _relevant_kb_ids(query: BenchmarkQuery) -> list[str]:
    relevant = [item for item in query.relevant_kb_ids if item]
    if relevant:
        return relevant
    if query.gold_kb_id:
        return [query.gold_kb_id]
    return []


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return payload


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        row = json.loads(raw)
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _descendant_chunk_ids(node_id: str, node_by_id: dict[str, Node], chunk_by_id: dict[str, Chunk]) -> list[str]:
    node = node_by_id[node_id]
    out: list[str] = []
    for child_id in node.children_ids:
        if child_id in chunk_by_id:
            out.append(child_id)
        elif child_id in node_by_id:
            out.extend(_descendant_chunk_ids(child_id, node_by_id, chunk_by_id))
    return list(dict.fromkeys(out))


def _cosine_scores(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    if matrix.size == 0:
        return np.zeros((0,), dtype=float)
    query_norm = float(np.linalg.norm(query_vec)) + 1e-12
    matrix_norm = np.linalg.norm(matrix, axis=1) + 1e-12
    return (matrix @ query_vec) / (matrix_norm * query_norm)


def _combine_routing_score(
    routing_cfg: RoutingConfig,
    *,
    cluster_representation_score: float,
    keyword_score: float,
) -> float:
    return _weighted_score([(routing_cfg.beta, cluster_representation_score), (routing_cfg.gamma, keyword_score)])


def _top_nodes_by_level(score_rows: list[NodeScoreRow], branch_top_k: int) -> dict[int, list[str]]:
    selected: dict[int, list[str]] = {}
    for row in score_rows:
        bucket = selected.setdefault(int(row.level), [])
        if len(bucket) < branch_top_k:
            bucket.append(row.node_id)
    return selected


def _merge_routing_diagnostics(items: list[dict[str, Any]]) -> dict[str, Any]:
    by_level: dict[int, list[str]] = {}
    selected_branch_node_ids: list[str] = []
    for item in items:
        raw_by_level = item.get("by_level", {})
        if isinstance(raw_by_level, dict):
            for key, value in raw_by_level.items():
                try:
                    level = int(key)
                except Exception:
                    continue
                bucket = by_level.setdefault(level, [])
                for node_id in value if isinstance(value, list) else []:
                    if isinstance(node_id, str) and node_id not in bucket:
                        bucket.append(node_id)
        for node_id in item.get("selected_branch_node_ids", []):
            if isinstance(node_id, str) and node_id not in selected_branch_node_ids:
                selected_branch_node_ids.append(node_id)
    return {"by_level": by_level, "selected_branch_node_ids": selected_branch_node_ids}


def _finalize_routing_diagnostics(
    query: BenchmarkQuery,
    artifacts: list[KBArtifacts],
    diagnostics: dict[str, Any],
    config: Config,
) -> dict[str, Any]:
    level_buckets = diagnostics.get("by_level", {})
    available_levels = sorted((int(level) for level in level_buckets.keys()), reverse=True)
    if not available_levels:
        return {
            "routing_mode": _routing_config(config).mode,
            "selected_branch_node_ids": list(diagnostics.get("selected_branch_node_ids", [])),
            "selected_levels": {},
            "hits": {},
        }

    parent_level = available_levels[0]
    child_level = available_levels[1] if len(available_levels) > 1 else available_levels[0]
    lowest_level = available_levels[-1]
    relevant_ids = set(_relevant_kb_ids(query))

    def has_hit(node_ids: list[str]) -> bool:
        for artifact in artifacts:
            for node_id in node_ids:
                if _node_contains_relevant_document(artifact, node_id, relevant_ids):
                    return True
        return False

    selected_levels = {
        "parent": list(level_buckets.get(parent_level, [])),
        "child": list(level_buckets.get(child_level, [])),
        "lowest": list(level_buckets.get(lowest_level, [])),
    }
    hits = {bucket: has_hit(node_ids) for bucket, node_ids in selected_levels.items()}
    return {
        "routing_mode": _routing_config(config).mode,
        "selected_branch_node_ids": list(diagnostics.get("selected_branch_node_ids", [])),
        "level_values": {
            "parent": parent_level,
            "child": child_level,
            "lowest": lowest_level,
        },
        "selected_levels": selected_levels,
        "hits": hits,
    }


def _node_contains_relevant_document(artifact: KBArtifacts, node_id: str, relevant_ids: set[str]) -> bool:
    if artifact.entry.kb_id in relevant_ids:
        return True
    return bool(set(artifact.descendant_doc_ids.get(node_id, [])) & relevant_ids)


def _clip_text(text: str, max_chars: int) -> str:
    normalized = " ".join(text.split())
    if len(normalized) <= max_chars:
        return normalized
    return normalized[: max_chars - 3] + "..."


def _normalize_path(path: str | Path) -> str:
    return str(Path(path).resolve())


def _corpus_doc_key(chunk: Chunk) -> str:
    source_path = str(chunk.doc_source_path).strip()
    marker = ".jsonl::"
    lowered = source_path.lower()
    if marker in lowered and lowered.endswith(".txt"):
        start = lowered.index(marker) + len(marker)
        return source_path[start:-4]
    return chunk.doc_id


def _chunk_embedding_text(chunk: Chunk) -> str:
    title = str(chunk.doc_title).strip()
    text = str(chunk.text).strip()
    if title and text.startswith(f"{title}\n\n"):
        return text
    if title and text:
        return f"{title}\n\n{text}"
    return title or text


def _bm25_tokenize(text: str) -> list[str]:
    return [token for token in re.findall(r"[a-zA-Z0-9_]+", text.lower()) if token]


def _build_bm25_state(doc_texts: list[str]) -> tuple[list[dict[str, int]], list[int], dict[str, float], float]:
    doc_term_freqs: list[dict[str, int]] = []
    doc_lengths: list[int] = []
    doc_freqs: dict[str, int] = {}
    for text in doc_texts:
        tokens = _bm25_tokenize(text)
        doc_lengths.append(len(tokens))
        term_freqs: dict[str, int] = {}
        seen: set[str] = set()
        for token in tokens:
            term_freqs[token] = term_freqs.get(token, 0) + 1
            if token not in seen:
                doc_freqs[token] = doc_freqs.get(token, 0) + 1
                seen.add(token)
        doc_term_freqs.append(term_freqs)

    total_docs = max(1, len(doc_texts))
    avg_doc_length = float(sum(doc_lengths)) / total_docs if doc_lengths else 0.0
    doc_idf = {
        token: math.log(1.0 + ((total_docs - df + 0.5) / (df + 0.5)))
        for token, df in doc_freqs.items()
    }
    return doc_term_freqs, doc_lengths, doc_idf, avg_doc_length


def _bm25_scores(
    query: str,
    artifact: KBArtifacts,
    *,
    doc_indices: list[int] | None = None,
    k1: float = 1.5,
    b: float = 0.75,
) -> np.ndarray:
    query_tokens = _bm25_tokenize(query)
    if not query_tokens:
        return np.zeros((0 if doc_indices is None else len(doc_indices),), dtype=float)
    indices = doc_indices if doc_indices is not None else list(range(len(artifact.doc_ids)))
    if not indices:
        return np.zeros((0,), dtype=float)
    avgdl = artifact.avg_doc_length or 1.0
    scores: list[float] = []
    for doc_idx in indices:
        term_freqs = artifact.doc_term_freqs[doc_idx]
        doc_len = max(0, artifact.doc_lengths[doc_idx])
        score = 0.0
        for token in query_tokens:
            tf = term_freqs.get(token, 0)
            if tf <= 0:
                continue
            idf = artifact.doc_idf.get(token, 0.0)
            denom = tf + k1 * (1.0 - b + b * (doc_len / avgdl))
            score += idf * ((tf * (k1 + 1.0)) / (denom + 1e-12))
        scores.append(score)
    return np.asarray(scores, dtype=float)


def _rrf_fuse_rankings(rankings: list[list[str]], *, k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def _build_doc_views(
    chunks: list[Chunk],
) -> tuple[list[str], list[str], dict[str, list[str]], list[dict[str, int]], list[int], dict[str, float], float]:
    by_doc: dict[str, list[Chunk]] = {}
    for chunk in chunks:
        doc_id = _corpus_doc_key(chunk)
        by_doc.setdefault(doc_id, []).append(chunk)

    doc_ids: list[str] = []
    doc_texts: list[str] = []
    doc_chunk_ids: dict[str, list[str]] = {}
    for doc_id in sorted(by_doc):
        doc_chunks = sorted(by_doc[doc_id], key=lambda item: (item.chunk_index, item.chunk_id))
        doc_chunk_ids[doc_id] = [chunk.chunk_id for chunk in doc_chunks]
        title = str(doc_chunks[0].doc_title).strip() if doc_chunks else ""
        body = "\n\n".join(chunk.text.strip() for chunk in doc_chunks if str(chunk.text).strip())
        if title and body.startswith(f"{title}\n\n"):
            doc_text = body
        else:
            doc_text = f"{title}\n\n{body}".strip() if title else body
        doc_ids.append(doc_id)
        doc_texts.append(doc_text)
    doc_term_freqs, doc_lengths, doc_idf, avg_doc_length = _build_bm25_state(doc_texts)
    return doc_ids, doc_texts, doc_chunk_ids, doc_term_freqs, doc_lengths, doc_idf, avg_doc_length


def _rank_chunks_within_docs(
    query_vec: np.ndarray,
    artifact: KBArtifacts,
    embedder: BenchmarkEmbedder,
    doc_ids: list[str],
    chunk_top_k: int,
) -> list[RetrievedChunkResult]:
    if not doc_ids:
        return []
    _ensure_chunk_embeddings(artifact, embedder)
    assert artifact.chunk_embeddings is not None
    candidate_chunk_ids: list[str] = []
    for doc_id in doc_ids:
        candidate_chunk_ids.extend(artifact.doc_chunk_ids.get(doc_id, []))
    candidate_chunk_ids = list(dict.fromkeys(candidate_chunk_ids))
    if not candidate_chunk_ids:
        return []

    index_lookup = {chunk.chunk_id: idx for idx, chunk in enumerate(artifact.chunks)}
    candidate_indices = [index_lookup[cid] for cid in candidate_chunk_ids if cid in index_lookup]
    if not candidate_indices:
        return []

    scores = _cosine_scores(query_vec, artifact.chunk_embeddings[candidate_indices])
    ranked_chunks = [
        _chunk_result(artifact, artifact.chunks[candidate_indices[i]], float(score))
        for i, score in enumerate(scores.tolist())
    ]
    ranked_chunks.sort(key=lambda item: (-item.score, item.metadata.get("external_doc_id", ""), item.chunk_id))
    return ranked_chunks[:chunk_top_k]
