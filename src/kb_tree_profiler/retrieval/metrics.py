from __future__ import annotations

import math
from typing import Any

import numpy as np

from .types import BenchmarkQuery, RetrieveResult, RouteResult


def _relevant_kb_ids(query: BenchmarkQuery) -> list[str]:
    if query.relevant_kb_ids:
        return list(query.relevant_kb_ids)
    return [query.gold_kb_id] if query.gold_kb_id else []


def compute_routing_metrics(queries: list[BenchmarkQuery], routes: list[RouteResult], config: Any) -> dict[str, float]:
    route_by_qid = {item.qid: item for item in routes}
    ks = [int(value) for value in config.benchmark.get("routing_metrics_k", [1, 10, 50, 100])]
    hits = {k: 0.0 for k in ks}
    ndcg = {k: 0.0 for k in ks}
    mrr_total = 0.0
    count = 0

    for query in queries:
        route = route_by_qid.get(query.qid)
        if route is None:
            continue
        count += 1
        relevant = set(_relevant_kb_ids(query))
        ranked_ids = [item.kb_id for item in route.ranked_kbs]
        for k in ks:
            top_ids = ranked_ids[:k]
            if any(doc_id in relevant for doc_id in top_ids):
                hits[k] += 1.0
            ndcg[k] += _ndcg_at_k(top_ids, relevant, k)
        mrr_total += _mrr_at_k(ranked_ids, relevant, 10)

    if count == 0:
        return {f"Recall@{k}": 0.0 for k in ks} | {f"NDCG@{k}": 0.0 for k in ks} | {"MRR@10": 0.0}

    metrics = {f"Recall@{k}": round(hits[k] / count, 6) for k in ks}
    metrics.update({f"NDCG@{k}": round(ndcg[k] / count, 6) for k in ks})
    metrics["MRR@10"] = round(mrr_total / count, 6)
    return metrics


def compute_retrieval_metrics(queries: list[BenchmarkQuery], results: list[RetrieveResult], config: Any) -> dict[str, float]:
    result_by_qid = {item.qid: item for item in results}
    ks = [int(value) for value in config.benchmark.get("routing_metrics_k", [1, 10, 50, 100])]
    hits = {k: 0.0 for k in ks}
    ndcg = {k: 0.0 for k in ks}
    mrr_total = 0.0
    count = 0
    latencies_ms: list[float] = []
    diagnostic_hits = {
        "ParentClusterHitRate": 0.0,
        "ChildClusterHitRate": 0.0,
        "LowestLevelClusterHitRate": 0.0,
    }

    for query in queries:
        result = result_by_qid.get(query.qid)
        if result is None:
            continue
        count += 1
        if result.search_latency_ms > 0:
            latencies_ms.append(float(result.search_latency_ms))
        relevant = set(_relevant_kb_ids(query))
        ranked_ids = [item.kb_id for item in result.document_scores]
        for k in ks:
            top_ids = ranked_ids[:k]
            if any(doc_id in relevant for doc_id in top_ids):
                hits[k] += 1.0
            ndcg[k] += _ndcg_at_k(top_ids, relevant, k)
        mrr_total += _mrr_at_k(ranked_ids, relevant, 10)
        routing_diag = result.metadata.get("routing_diagnostics", {})
        if isinstance(routing_diag, dict):
            diag_hits = routing_diag.get("hits", {})
            if isinstance(diag_hits, dict):
                diagnostic_hits["ParentClusterHitRate"] += float(bool(diag_hits.get("parent", False)))
                diagnostic_hits["ChildClusterHitRate"] += float(bool(diag_hits.get("child", False)))
                diagnostic_hits["LowestLevelClusterHitRate"] += float(bool(diag_hits.get("lowest", False)))

    if count == 0:
        return (
            {f"DocRecall@{k}": 0.0 for k in ks}
            | {f"DocNDCG@{k}": 0.0 for k in ks}
            | {
                "DocMRR@10": 0.0,
                "ParentClusterHitRate": 0.0,
                "ChildClusterHitRate": 0.0,
                "LowestLevelClusterHitRate": 0.0,
            }
        )

    metrics = {f"DocRecall@{k}": round(hits[k] / count, 6) for k in ks}
    metrics.update({f"DocNDCG@{k}": round(ndcg[k] / count, 6) for k in ks})
    metrics["DocMRR@10"] = round(mrr_total / count, 6)
    for key, value in diagnostic_hits.items():
        metrics[key] = round(value / count, 6)
    metrics.update(_latency_metrics(latencies_ms))
    return metrics


def _latency_metrics(latencies_ms: list[float]) -> dict[str, float]:
    if not latencies_ms:
        return {
            "SearchTotalSeconds": 0.0,
        }

    arr = np.asarray(latencies_ms, dtype=float)
    total_ms = float(arr.sum())
    return {
        "SearchTotalSeconds": round(total_ms / 1000.0, 3),
    }


def _ndcg_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids or k <= 0:
        return 0.0
    dcg = 0.0
    for idx, kb_id in enumerate(ranked_ids[:k], start=1):
        if kb_id in relevant_ids:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(len(relevant_ids), k)
    if ideal_hits <= 0:
        return 0.0
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def _mrr_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    for idx, kb_id in enumerate(ranked_ids[:k], start=1):
        if kb_id in relevant_ids:
            return 1.0 / idx
    return 0.0
