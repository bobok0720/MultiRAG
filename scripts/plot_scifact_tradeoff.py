#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


DEFAULT_SYSTEMS = [
    "raw-global",
    "raw-hybrid-global",
    "profile-route+tree-guided-within-kb",
]

SYSTEM_LABELS = {
    "raw-global": "Brute Force",
    "raw-hybrid-global": "Hybrid",
    "profile-route+tree-guided-within-kb": "Profile Guided",
}

SYSTEM_COLORS = {
    "raw-global": "#1f77b4",
    "raw-hybrid-global": "#ff7f0e",
    "profile-route+tree-guided-within-kb": "#2ca02c",
}


@dataclass(frozen=True)
class SystemMetric:
    system: str
    label: str
    model_name: str
    qps: float
    total_time_seconds: float
    recall_by_k: dict[int, float]
    ndcg_by_k: dict[int, float]
    mrr_at_10: float
    mean_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    query_count: int


@dataclass(frozen=True)
class BuildInfo:
    embedding_model: str
    embedding_dimensions: int


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            raw = line.strip()
            if not raw:
                continue
            payload = json.loads(raw)
            if isinstance(payload, dict):
                rows.append(payload)
    return rows


def _read_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return payload


def _safe_filename(value: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "-" for ch in value.strip().lower())
    while "--" in cleaned:
        cleaned = cleaned.replace("--", "-")
    return cleaned.strip("-") or "item"


def _resolve_build_info(benchmark_dir: Path) -> BuildInfo:
    manifest_path = benchmark_dir / "kb_manifest.json"
    if not manifest_path.exists():
        return BuildInfo(embedding_model="unknown", embedding_dimensions=0)
    manifest = _read_json(manifest_path)
    entries = manifest.get("entries", [])
    if not isinstance(entries, list) or not entries:
        return BuildInfo(embedding_model="unknown", embedding_dimensions=0)
    first = entries[0] if isinstance(entries[0], dict) else {}
    artifact_dir = Path(str(first.get("artifact_dir", "")).strip())
    build_report_path = artifact_dir / "build_report.json"
    if not build_report_path.exists():
        return BuildInfo(embedding_model="unknown", embedding_dimensions=0)
    build_report = _read_json(build_report_path)
    return BuildInfo(
        embedding_model=str(build_report.get("embedding_model", "unknown")).strip() or "unknown",
        embedding_dimensions=int(build_report.get("embedding_dimensions", 0) or 0),
    )


def _resolve_system_model_name(benchmark_dir: Path, system: str, default_model_name: str) -> str:
    system_dir = benchmark_dir / _safe_filename(system)
    summary_candidates = [
        system_dir / "bge_run_summary.json",
        system_dir / "run_summary.json",
        system_dir / "summary.json",
    ]
    for candidate in summary_candidates:
        if not candidate.exists():
            continue
        try:
            payload = _read_json(candidate)
        except Exception:
            continue
        model_name = str(payload.get("embedding_model", "")).strip()
        if model_name:
            return model_name
    return default_model_name


def _load_summary_metrics(benchmark_dir: Path) -> dict[str, dict]:
    candidates = [
        benchmark_dir / "comparison.json",
        benchmark_dir / "benchmark_summary.json",
    ]
    for candidate in candidates:
        if not candidate.exists():
            continue
        try:
            payload = _read_json(candidate)
        except Exception:
            continue
        if isinstance(payload, dict):
            systems = payload.get("systems")
            if isinstance(systems, list):
                return {
                    str(item.get("system", "")).strip(): item
                    for item in systems
                    if isinstance(item, dict) and str(item.get("system", "")).strip()
                }
        if isinstance(payload, list):
            return {
                str(item.get("system", "")).strip(): item
                for item in payload
                if isinstance(item, dict) and str(item.get("system", "")).strip()
            }
    return {}


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    ordered = sorted(values)
    rank = (len(ordered) - 1) * pct / 100.0
    lower = int(math.floor(rank))
    upper = int(math.ceil(rank))
    if lower == upper:
        return float(ordered[lower])
    weight = rank - lower
    return float(ordered[lower] * (1.0 - weight) + ordered[upper] * weight)


def _compute_metrics(run_path: Path, ks: Iterable[int], *, model_name: str, summary_metrics: dict | None = None) -> SystemMetric:
    rows = _read_jsonl(run_path)
    if not rows:
        raise ValueError(f"No retrieval rows found in {run_path}")

    system = str(rows[0].get("system", run_path.parent.name)).strip() or run_path.parent.name
    recalls = {int(k): 0.0 for k in ks}
    latencies_ms: list[float] = []
    query_count = 0

    for row in rows:
        query_count += 1
        latency_ms = float(row.get("search_latency_ms", 0.0) or 0.0)
        if latency_ms > 0:
            latencies_ms.append(latency_ms)

        relevant_ids = {
            str(item).strip()
            for item in row.get("relevant_kb_ids", [])
            if str(item).strip()
        }
        ranked_ids = [
            str(item.get("kb_id", "")).strip()
            for item in row.get("document_scores", [])
            if isinstance(item, dict) and str(item.get("kb_id", "")).strip()
        ]
        for k in recalls:
            if any(doc_id in relevant_ids for doc_id in ranked_ids[:k]):
                recalls[k] += 1.0

    recall_by_k = {
        k: (recalls[k] / query_count if query_count else 0.0)
        for k in recalls
    }
    summary_metrics = summary_metrics or {}
    ndcg_by_k = {
        int(k): float(summary_metrics.get(f"DocNDCG@{int(k)}", 0.0) or 0.0)
        for k in ks
    }
    mrr_at_10 = float(summary_metrics.get("DocMRR@10", 0.0) or 0.0)
    total_ms = sum(latencies_ms)
    qps = (len(latencies_ms) * 1000.0 / total_ms) if total_ms > 0 else 0.0
    label = SYSTEM_LABELS.get(system, system)
    return SystemMetric(
        system=system,
        label=label,
        model_name=model_name,
        qps=qps,
        total_time_seconds=(total_ms / 1000.0) if total_ms > 0 else 0.0,
        recall_by_k=recall_by_k,
        ndcg_by_k=ndcg_by_k,
        mrr_at_10=mrr_at_10,
        mean_latency_ms=(sum(latencies_ms) / len(latencies_ms)) if latencies_ms else 0.0,
        p50_latency_ms=_percentile(latencies_ms, 50),
        p95_latency_ms=_percentile(latencies_ms, 95),
        query_count=query_count,
    )


def _svg_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _format_tick(value: float) -> str:
    if value >= 100:
        return f"{value:.0f}"
    if value >= 10:
        return f"{value:.1f}"
    return f"{value:.2f}"


def _circle(cx: float, cy: float, r: float, fill: str, stroke: str = "#ffffff", stroke_width: float = 1.5) -> str:
    return (
        f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{stroke_width:.2f}" />'
    )


def _line(x1: float, y1: float, x2: float, y2: float, stroke: str, stroke_width: float = 1.0, dash: str = "") -> str:
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
        f'stroke="{stroke}" stroke-width="{stroke_width:.2f}"{dash_attr} />'
    )


def _text(x: float, y: float, value: str, *, size: int = 14, fill: str = "#1f2937", anchor: str = "start", weight: str = "400") -> str:
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" font-family="Helvetica, Arial, sans-serif" '
        f'font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{_svg_escape(value)}</text>'
    )


def _rect(x: float, y: float, width: float, height: float, fill: str, stroke: str = "none", stroke_width: float = 0.0) -> str:
    return (
        f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" height="{height:.2f}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{stroke_width:.2f}" rx="10" ry="10" />'
    )


def _build_single_plot_svg(metrics: list[SystemMetric], k: int, title: str, build_info: BuildInfo) -> str:
    width = 1040
    height = 610
    left = 90
    right = 280
    top = 98
    bottom = 110
    plot_width = width - left - right
    plot_height = height - top - bottom

    max_total_time = max((item.total_time_seconds for item in metrics), default=1.0)
    x_max = max_total_time * 1.15 if max_total_time > 0 else 1.0
    x_ticks = 5
    y_ticks = 5

    def x_scale(value: float) -> float:
        return left + (value / x_max) * plot_width if x_max > 0 else left

    def y_scale(value: float) -> float:
        return top + plot_height - max(0.0, min(1.0, value)) * plot_height

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        _rect(0, 0, width, height, "#ffffff"),
        _text(left, 36, title, size=24, weight="700"),
        _text(left, 58, "X-axis: Total search time in seconds to finish all SciFact queries for a system.", size=13, fill="#4b5563"),
        _text(left, 78, f"Y-axis: DocRecall@{k}, the fraction of SciFact queries with at least one relevant document in top-{k} document_scores.", size=13, fill="#4b5563"),
        _line(left, top + plot_height, left + plot_width, top + plot_height, "#111827", 1.5),
        _line(left, top, left, top + plot_height, "#111827", 1.5),
    ]

    for idx in range(y_ticks + 1):
        value = idx / y_ticks
        y = y_scale(value)
        parts.append(_line(left, y, left + plot_width, y, "#e5e7eb", 1.0))
        parts.append(_text(left - 12, y + 4, f"{value:.1f}", size=12, fill="#6b7280", anchor="end"))

    for idx in range(x_ticks + 1):
        value = x_max * idx / x_ticks
        x = x_scale(value)
        parts.append(_line(x, top, x, top + plot_height, "#f3f4f6", 1.0))
        parts.append(_text(x, top + plot_height + 24, _format_tick(value), size=12, fill="#6b7280", anchor="middle"))

    parts.append(
        _text(
            left + plot_width / 2.0,
            top + plot_height + 48,
            "Total Search Time for Full Query Set (seconds, summed search_latency_ms)",
            size=14,
            anchor="middle",
        )
    )
    parts.append(
        f'<text x="24" y="{top + plot_height / 2.0:.2f}" transform="rotate(-90 24 {top + plot_height / 2.0:.2f})" '
        f'font-family="Helvetica, Arial, sans-serif" font-size="14" fill="#1f2937" text-anchor="middle">Document Recall@{k} (relevant doc found in top-{k})</text>'
    )

    ranked = sorted(metrics, key=lambda item: item.total_time_seconds)
    if len(ranked) > 1:
        for prev, curr in zip(ranked, ranked[1:]):
            parts.append(
                _line(
                    x_scale(prev.total_time_seconds),
                    y_scale(prev.recall_by_k[k]),
                    x_scale(curr.total_time_seconds),
                    y_scale(curr.recall_by_k[k]),
                    "#cbd5e1",
                    1.5,
                    "6 5",
                )
            )

    for item in metrics:
        x = x_scale(item.total_time_seconds)
        y = y_scale(item.recall_by_k[k])
        color = SYSTEM_COLORS.get(item.system, "#374151")
        parts.append(_circle(x, y, 7.5, color))
        label = f"{item.label} ({item.total_time_seconds:.2f}s, {item.recall_by_k[k]:.3f})"
        label_x = min(x + 12.0, left + plot_width - 10.0)
        label_anchor = "start"
        if label_x > left + plot_width - 140:
            label_x = x - 12.0
            label_anchor = "end"
        parts.append(_text(label_x, y - 10.0, label, size=12, fill="#111827", anchor=label_anchor, weight="600"))

    legend_x = left + plot_width + 24
    legend_y = 106
    parts.append(_rect(legend_x, legend_y, 220, 126, "#ffffff", "#d1d5db", 1.0))
    parts.append(_text(legend_x + 14, legend_y + 22, "Systems", size=13, weight="700"))
    for idx, item in enumerate(metrics):
        y = legend_y + 44 + idx * 18
        parts.append(_circle(legend_x + 16, y - 4, 5, SYSTEM_COLORS.get(item.system, "#374151"), stroke="none"))
        parts.append(_text(legend_x + 28, y, item.label, size=12))
    model_text = f"Embedding model: {build_info.embedding_model}"
    if build_info.embedding_dimensions > 0:
        model_text += f" ({build_info.embedding_dimensions}d)"
    parts.append(_text(legend_x + 14, legend_y + 104, model_text, size=12, fill="#374151"))

    parts.append("</svg>")
    return "\n".join(parts)


def _build_combined_svg(metrics: list[SystemMetric], ks: list[int], title: str, build_info: BuildInfo) -> str:
    panel_width = 420
    panel_height = 360
    gap = 24
    width = panel_width * len(ks) + gap * (len(ks) - 1)
    table_height = 126
    height = panel_height + 170 + table_height

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        _rect(0, 0, width, height, "#ffffff"),
        _text(20, 30, title, size=22, weight="700"),
        _text(20, 52, "X-axis: Total search time in seconds to finish all SciFact queries for a system.", size=12, fill="#4b5563"),
        _text(20, 70, "Y-axis: DocRecall@k, the fraction of SciFact queries with at least one relevant document in top-k document_scores.", size=12, fill="#4b5563"),
    ]
    model_text = f"Embedding model: {build_info.embedding_model}"
    if build_info.embedding_dimensions > 0:
        model_text += f" ({build_info.embedding_dimensions}d)"
    parts.append(_text(20, 88, model_text, size=12, fill="#374151"))
    legend_x = 20
    legend_y = 106
    parts.append(_rect(legend_x, legend_y, 430, 42, "#ffffff", "#d1d5db", 1.0))
    parts.append(_text(legend_x + 12, legend_y + 18, "Systems", size=12, weight="700"))
    for idx, item in enumerate(metrics):
        x = legend_x + 78 + idx * 120
        parts.append(_circle(x, legend_y + 15, 5, SYSTEM_COLORS.get(item.system, "#374151"), stroke="none"))
        parts.append(_text(x + 12, legend_y + 19, item.label, size=11))

    max_total_time = max((item.total_time_seconds for item in metrics), default=1.0)
    x_max = max_total_time * 1.15 if max_total_time > 0 else 1.0

    for panel_idx, k in enumerate(ks):
        ox = panel_idx * (panel_width + gap)
        oy = 160
        left = ox + 58
        top = oy + 26
        right = ox + panel_width - 18
        bottom = oy + panel_height - 48
        plot_width = right - left
        plot_height = bottom - top

        def x_scale(value: float) -> float:
            return left + (value / x_max) * plot_width if x_max > 0 else left

        def y_scale(value: float) -> float:
            return top + plot_height - max(0.0, min(1.0, value)) * plot_height

        parts.append(_text(ox + panel_width / 2.0, oy + 12, f"DocRecall@{k}", size=15, anchor="middle", weight="700"))
        parts.append(_line(left, bottom, right, bottom, "#111827", 1.2))
        parts.append(_line(left, top, left, bottom, "#111827", 1.2))

        for idx in range(6):
            val = idx / 5.0
            y = y_scale(val)
            parts.append(_line(left, y, right, y, "#eef2f7", 1.0))
            parts.append(_text(left - 8, y + 4, f"{val:.1f}", size=11, fill="#6b7280", anchor="end"))

        for idx in range(6):
            val = x_max * idx / 5.0
            x = x_scale(val)
            parts.append(_line(x, top, x, bottom, "#f3f4f6", 1.0))
            parts.append(_text(x, bottom + 20, _format_tick(val), size=11, fill="#6b7280", anchor="middle"))

        parts.append(
            _text(
                left + plot_width / 2.0,
                bottom + 42,
                "Total Search Time for Full Query Set (seconds, summed search_latency_ms)",
                size=11,
                anchor="middle",
            )
        )
        parts.append(
            f'<text x="{ox + 18:.2f}" y="{top + plot_height / 2.0:.2f}" transform="rotate(-90 {ox + 18:.2f} {top + plot_height / 2.0:.2f})" '
            f'font-family="Helvetica, Arial, sans-serif" font-size="11" fill="#1f2937" text-anchor="middle">Document Recall@{k} (relevant doc found in top-{k})</text>'
        )

        ranked = sorted(metrics, key=lambda item: item.total_time_seconds)
        if len(ranked) > 1:
            for prev, curr in zip(ranked, ranked[1:]):
                parts.append(
                    _line(
                        x_scale(prev.total_time_seconds),
                        y_scale(prev.recall_by_k[k]),
                        x_scale(curr.total_time_seconds),
                        y_scale(curr.recall_by_k[k]),
                        "#cbd5e1",
                        1.1,
                        "5 4",
                    )
                )

        for item in metrics:
            x = x_scale(item.total_time_seconds)
            y = y_scale(item.recall_by_k[k])
            color = SYSTEM_COLORS.get(item.system, "#374151")
            parts.append(_circle(x, y, 6.5, color))
            parts.append(_text(x, y - 10, item.label, size=10, anchor="middle", weight="600"))

    table_x = 20
    table_y = 160 + panel_height + 18
    table_width = width - 40
    row_height = 24
    columns = [
        ("System", 0.12),
        ("Model", 0.19),
        ("Total s", 0.08),
        ("Mean ms", 0.08),
        ("P50 ms", 0.08),
        ("P95 ms", 0.08),
        ("R@1", 0.05),
        ("R@3", 0.05),
        ("R@10", 0.06),
        ("N@10", 0.06),
        ("MRR@10", 0.07),
    ]
    parts.append(_rect(table_x, table_y, table_width, table_height, "#ffffff", "#d1d5db", 1.0))
    parts.append(_text(table_x + 12, table_y + 18, "Explicit Metrics", size=12, weight="700"))
    content_x = table_x + 12
    content_y = table_y + 36
    usable_width = table_width - 24
    column_edges: list[float] = [content_x]
    current_x = content_x
    for _, fraction in columns:
        current_x += usable_width * fraction
        column_edges.append(current_x)
    parts.append(_line(content_x, content_y + 4, content_x + usable_width, content_y + 4, "#d1d5db", 1.0))
    for edge in column_edges[1:-1]:
        parts.append(_line(edge, content_y - 14, edge, content_y + row_height * (len(metrics) + 1), "#eef2f7", 1.0))
    row_top = content_y
    start_x = content_x
    for idx, (header, fraction) in enumerate(columns):
        end_x = column_edges[idx + 1]
        parts.append(_text(start_x + 4, row_top, header, size=11, weight="700"))
        start_x = end_x
    for row_idx, item in enumerate(metrics, start=1):
        y = content_y + row_height * row_idx
        parts.append(_line(content_x, y + 4, content_x + usable_width, y + 4, "#eef2f7", 1.0))
        values = [
            item.label,
            item.model_name,
            f"{item.total_time_seconds:.3f}",
            f"{item.mean_latency_ms:.3f}",
            f"{item.p50_latency_ms:.3f}",
            f"{item.p95_latency_ms:.3f}",
            f"{item.recall_by_k.get(1, 0.0):.3f}",
            f"{item.recall_by_k.get(3, 0.0):.3f}",
            f"{item.recall_by_k.get(10, 0.0):.3f}",
            f"{item.ndcg_by_k.get(10, 0.0):.3f}",
            f"{item.mrr_at_10:.3f}",
        ]
        x = content_x
        for idx, value in enumerate(values):
            parts.append(_text(x + 4, y, value, size=10))
            x = column_edges[idx + 1]

    parts.append("</svg>")
    return "\n".join(parts)


def _write_metrics_csv(metrics: list[SystemMetric], ks: list[int], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "system",
        "label",
        "model_name",
        "qps",
        "total_time_seconds",
        "mean_latency_ms",
        "p50_latency_ms",
        "p95_latency_ms",
        "query_count",
        *[f"doc_recall_at_{k}" for k in ks],
        *[f"doc_ndcg_at_{k}" for k in ks],
        "doc_mrr_at_10",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for item in metrics:
            row = {
                "system": item.system,
                "label": item.label,
                "model_name": item.model_name,
                "qps": round(item.qps, 6),
                "total_time_seconds": round(item.total_time_seconds, 6),
                "mean_latency_ms": round(item.mean_latency_ms, 6),
                "p50_latency_ms": round(item.p50_latency_ms, 6),
                "p95_latency_ms": round(item.p95_latency_ms, 6),
                "query_count": item.query_count,
            }
            for k in ks:
                row[f"doc_recall_at_{k}"] = round(item.recall_by_k[k], 6)
                row[f"doc_ndcg_at_{k}"] = round(item.ndcg_by_k[k], 6)
            row["doc_mrr_at_10"] = round(item.mrr_at_10, 6)
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot SciFact retrieval tradeoff curves from retrieval_run.jsonl files.")
    parser.add_argument(
        "--benchmark-dir",
        default="/Users/bobuk/Desktop/MULTIRAG/profile/benchmark_out/scifact",
        help="Directory containing per-system benchmark outputs.",
    )
    parser.add_argument(
        "--systems",
        nargs="+",
        default=DEFAULT_SYSTEMS,
        help="System directories to compare.",
    )
    parser.add_argument(
        "--ks",
        nargs="+",
        type=int,
        default=[1, 3, 10],
        help="Recall cutoffs to plot.",
    )
    parser.add_argument(
        "--out-dir",
        default="/Users/bobuk/Desktop/MULTIRAG/profile/benchmark_out/scifact/tradeoff_plots",
        help="Output directory for SVG plots and CSV metrics.",
    )
    args = parser.parse_args()

    benchmark_dir = Path(args.benchmark_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    ks = [int(k) for k in args.ks]
    build_info = _resolve_build_info(benchmark_dir)
    summary_metrics_by_system = _load_summary_metrics(benchmark_dir)

    metrics: list[SystemMetric] = []
    for system in args.systems:
        run_path = benchmark_dir / _safe_filename(system) / "retrieval_run.jsonl"
        if not run_path.exists():
            raise FileNotFoundError(f"Missing retrieval run: {run_path}")
        model_name = _resolve_system_model_name(benchmark_dir, system, build_info.embedding_model)
        metrics.append(
            _compute_metrics(
                run_path,
                ks,
                model_name=model_name,
                summary_metrics=summary_metrics_by_system.get(system, {}),
            )
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_metrics_csv(metrics, ks, out_dir / "scifact_tradeoff_metrics.csv")

    combined_svg = _build_combined_svg(metrics, ks, "SciFact Retrieval Tradeoff", build_info)
    (out_dir / "scifact_tradeoff_combined.svg").write_text(combined_svg, encoding="utf-8")

    for k in ks:
        single_svg = _build_single_plot_svg(metrics, k, f"SciFact Tradeoff: DocRecall@{k} vs Total Search Time", build_info)
        (out_dir / f"scifact_tradeoff_recall_at_{k}.svg").write_text(single_svg, encoding="utf-8")

    print(
        json.dumps(
            {
                "benchmark_dir": benchmark_dir.as_posix(),
                "out_dir": out_dir.as_posix(),
                "systems": [item.system for item in metrics],
                "ks": ks,
                "metrics_csv": (out_dir / "scifact_tradeoff_metrics.csv").as_posix(),
                "combined_svg": (out_dir / "scifact_tradeoff_combined.svg").as_posix(),
                "plots": [(out_dir / f"scifact_tradeoff_recall_at_{k}.svg").as_posix() for k in ks],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
