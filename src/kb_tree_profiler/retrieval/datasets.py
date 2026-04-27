from __future__ import annotations

import contextlib
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Iterable

from ..config import Config
from .types import BenchmarkQuery, DatasetBundle, KnowledgeBase


def load_scifact_dataset(config: Config) -> DatasetBundle:
    return load_beir_dataset(config, dataset_name="scifact")


def load_beir_corpus_dataset(config: Config, dataset_name: str | None = None) -> DatasetBundle:
    resolved_dataset = (dataset_name or cli_dataset_name(config)).strip() or "scifact"
    dataset_dir = resolve_beir_dataset_dir(config, resolved_dataset)
    corpus_path = dataset_dir / "corpus.jsonl"
    queries_path = dataset_dir / "queries.jsonl"
    qrels_path = resolve_beir_qrels_path(dataset_dir)

    corpus_rows = _read_jsonl(corpus_path)
    corpus: dict[str, dict[str, str]] = {}
    for row in corpus_rows:
        doc_id = str(row.get("_id", "")).strip()
        if not doc_id:
            continue
        corpus[doc_id] = {
            "title": str(row.get("title", "")).strip(),
            "text": str(row.get("text", "")).strip(),
        }

    qrels = load_qrels_tsv(qrels_path)
    queries: list[BenchmarkQuery] = []
    for row in _read_jsonl(queries_path):
        qid = str(row.get("_id", "")).strip()
        question = str(row.get("text", "")).strip()
        relevant = sorted(qrels.get(qid, {}).keys())
        if not qid or not question or not relevant:
            continue
        primary = best_relevant_doc_id(qrels.get(qid, {}))
        ground_truth = corpus_text(corpus.get(primary, {}))
        queries.append(
            BenchmarkQuery(
                qid=qid,
                question=question,
                gold_kb_id=primary,
                ground_truth=ground_truth[:600],
                relevant_kb_ids=relevant,
                metadata={"dataset_name": resolved_dataset},
            )
        )

    corpus_kb_id = f"{resolved_dataset}-corpus"
    kbs = [
        KnowledgeBase(
            kb_id=corpus_kb_id,
            source_path=corpus_path.as_posix(),
            dataset_name=resolved_dataset,
            build_scope="corpus",
            source_format="beir_jsonl",
            metadata={"label": resolved_dataset, "source_dataset_dir": dataset_dir.as_posix()},
        )
    ]
    return DatasetBundle(dataset_name=resolved_dataset, kbs=kbs, queries=queries)


def load_beir_dataset(config: Config, dataset_name: str | None = None) -> DatasetBundle:
    resolved_dataset = (dataset_name or cli_dataset_name(config)).strip() or "scifact"
    dataset_dir = resolve_beir_dataset_dir(config, resolved_dataset)
    corpus_path = dataset_dir / "corpus.jsonl"
    queries_path = dataset_dir / "queries.jsonl"
    qrels_path = resolve_beir_qrels_path(dataset_dir)

    materialized_dir = dataset_work_dir(config, resolved_dataset) / "materialized_docs"
    materialized_dir.mkdir(parents=True, exist_ok=True)

    corpus: dict[str, dict[str, str]] = {}
    for row in _read_jsonl(corpus_path):
        doc_id = str(row.get("_id", "")).strip()
        if not doc_id:
            continue
        title = str(row.get("title", "")).strip()
        text = str(row.get("text", "")).strip()
        corpus[doc_id] = {"title": title, "text": text}
        materialized = materialized_dir / materialized_doc_filename(doc_id)
        payload = f"{title}\n\n{text}".strip() if title else text
        materialized.write_text(payload, encoding="utf-8")

    qrels = load_qrels_tsv(qrels_path)
    queries: list[BenchmarkQuery] = []
    for row in _read_jsonl(queries_path):
        qid = str(row.get("_id", "")).strip()
        question = str(row.get("text", "")).strip()
        relevant = sorted(qrels.get(qid, {}).keys())
        if not qid or not question or not relevant:
            continue
        primary = best_relevant_doc_id(qrels.get(qid, {}))
        ground_truth = corpus_text(corpus.get(primary, {}))
        queries.append(
            BenchmarkQuery(
                qid=qid,
                question=question,
                gold_kb_id=primary,
                ground_truth=ground_truth[:600],
                relevant_kb_ids=relevant,
                metadata={"dataset_name": resolved_dataset},
            )
        )

    kbs = [
        KnowledgeBase(
            kb_id=doc_id,
            source_path=(materialized_dir / materialized_doc_filename(doc_id)).as_posix(),
            dataset_name=resolved_dataset,
            build_scope="document",
            source_format="files",
            metadata={"source_dataset_dir": dataset_dir.as_posix(), "external_doc_id": doc_id},
        )
        for doc_id in sorted(corpus.keys())
    ]
    return DatasetBundle(dataset_name=resolved_dataset, kbs=kbs, queries=queries)


def load_kb_registry_dataset(config: Config) -> DatasetBundle:
    registry = config.benchmark.get("kb_registry", [])
    if not isinstance(registry, list) or not registry:
        raise ValueError("benchmark.kb_registry is required for registry-backed dataset builds.")
    dataset_name = str(config.benchmark.get("datasets", {}).get("dataset_name", "")).strip() or "multi-kb"

    kbs: list[KnowledgeBase] = []
    for idx, item in enumerate(registry):
        if not isinstance(item, dict):
            raise ValueError(f"benchmark.kb_registry[{idx}] must be an object.")
        kb_id = str(item.get("kb_id", "")).strip()
        source_dir = str(item.get("source_dir") or item.get("source_path") or "").strip()
        if not kb_id or not source_dir:
            raise ValueError(f"benchmark.kb_registry[{idx}] requires kb_id and source_dir.")
        build_scope = str(item.get("build_scope", "document")).strip().lower() or "document"
        source_format = str(item.get("source_format", "files")).strip().lower() or "files"
        glob_patterns = [str(pattern).strip() for pattern in item.get("glob_patterns", ["**/*.pdf", "**/*.txt"]) if str(pattern).strip()]
        metadata = {
            key: value
            for key, value in item.items()
            if key not in {"kb_id", "source_dir", "source_path", "build_scope", "glob_patterns", "source_format"}
        }
        kbs.append(
            KnowledgeBase(
                kb_id=kb_id,
                source_path=Path(source_dir).resolve().as_posix(),
                dataset_name=str(item.get("dataset_name", kb_id)).strip() or kb_id,
                build_scope=build_scope,
                source_format=source_format,
                glob_patterns=[pattern for pattern in glob_patterns if pattern],
                metadata=metadata,
            )
        )

    queries = load_generic_queries(config)
    return DatasetBundle(dataset_name=dataset_name, kbs=kbs, queries=queries)


def load_uda_dataset(config: Config, dataset_name: str | None = None) -> DatasetBundle:
    datasets_cfg = dict(config.benchmark.get("datasets", {}))
    resolved_dataset = (dataset_name or str(datasets_cfg.get("uda_dataset", "fin"))).strip() or "fin"
    uda_root = Path(str(datasets_cfg.get("uda_root_dir", "rag_eval_UAD/UDA_code"))).resolve()
    use_example_docs = bool(datasets_cfg.get("uda_use_example_docs", True))

    csv_path = uda_root / "dataset" / "qa" / f"{resolved_dataset}_qa.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"UDA QA file not found: {csv_path}")

    with _temporary_sys_path(uda_root):
        import pandas as pd
        from uda.utils import preprocess as uda_preprocess

        df = pd.read_csv(csv_path, sep="|", na_filter=False, dtype={"doc_name": str})
        qas = uda_preprocess.qa_df_to_dict(resolved_dataset, df)
        meta = dict(uda_preprocess.meta_data.get(resolved_dataset, {}))

    pdf_rel = meta.get("example_pdf_dir") if use_example_docs else meta.get("pdf_dir")
    if not isinstance(pdf_rel, str) or not pdf_rel.strip():
        raise ValueError(f"Unsupported UDA dataset: {resolved_dataset}")
    docs_dir = (uda_root / pdf_rel).resolve()

    kbs: list[KnowledgeBase] = []
    queries: list[BenchmarkQuery] = []
    for doc_name, qa_list in sorted(qas.items()):
        source_path = docs_dir / f"{doc_name}.pdf"
        if not source_path.exists():
            continue
        kbs.append(KnowledgeBase(kb_id=doc_name, source_path=source_path.as_posix(), dataset_name=resolved_dataset))
        for qa_item in qa_list:
            qid = str(qa_item.get("q_uid", "")).strip()
            question = str(qa_item.get("question", "")).strip()
            if not qid or not question:
                continue
            queries.append(
                BenchmarkQuery(
                    qid=qid,
                    question=question,
                    gold_kb_id=doc_name,
                    answers=qa_item.get("answers"),
                    relevant_kb_ids=[doc_name],
                    metadata={"dataset_name": resolved_dataset, "doc_name": doc_name, "q_uid": qid},
                )
            )
    return DatasetBundle(dataset_name=resolved_dataset, kbs=kbs, queries=queries)


def cli_dataset_name(config: Config) -> str:
    datasets_cfg = dict(config.benchmark.get("datasets", {}))
    return (
        str(
            datasets_cfg.get("dataset_name")
            or datasets_cfg.get("beir_dataset")
            or datasets_cfg.get("uda_dataset")
            or "scifact"
        ).strip()
        or "scifact"
    )


def resolve_beir_dataset_dir(config: Config, dataset_name: str) -> Path:
    datasets_cfg = dict(config.benchmark.get("datasets", {}))
    explicit = str(datasets_cfg.get("beir_dataset_dir", "")).strip()
    if explicit:
        path = Path(explicit).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Configured benchmark.datasets.beir_dataset_dir not found: {path}")
        return path

    candidates = [
        Path(str(datasets_cfg.get("scifact_dir", ""))).resolve() if dataset_name == "scifact" else None,
        (Path(str(datasets_cfg.get("beir_root_dir", "."))).resolve() / dataset_name),
        Path(dataset_name).resolve(),
    ]
    for candidate in candidates:
        if candidate is not None and candidate.exists():
            return candidate
    tried = [candidate.as_posix() for candidate in candidates if candidate is not None]
    raise FileNotFoundError(f"Unable to locate BEIR dataset '{dataset_name}'. Tried: {tried}")


def resolve_beir_qrels_path(dataset_dir: Path) -> Path:
    candidates = [
        dataset_dir / "qrels" / "test.tsv",
        dataset_dir / "qrels" / "dev.tsv",
        dataset_dir / "qrels" / "train.tsv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No qrels TSV found under {dataset_dir / 'qrels'}")


def is_beir_dataset(config: Config, dataset_name: str) -> bool:
    try:
        dataset_dir = resolve_beir_dataset_dir(config, dataset_name)
    except FileNotFoundError:
        return False
    return (dataset_dir / "corpus.jsonl").exists() and (dataset_dir / "queries.jsonl").exists()


def dataset_work_dir(config: Config, dataset_name: str) -> Path:
    work_dir = Path(str(config.benchmark.get("work_dir", "benchmark_out"))).resolve()
    target = work_dir / safe_filename(dataset_name)
    target.mkdir(parents=True, exist_ok=True)
    return target


def load_generic_queries(config: Config) -> list[BenchmarkQuery]:
    query_file = str(config.benchmark.get("query_file", "")).strip()
    if not query_file:
        return []
    path = Path(query_file).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Benchmark query file not found: {path}")
    queries: list[BenchmarkQuery] = []
    for row in _read_jsonl(path):
        qid = str(row.get("qid", "")).strip()
        question = str(row.get("question", "")).strip()
        if not qid or not question:
            continue
        gold_kb_id = str(row.get("gold_kb_id", "")).strip()
        relevant = [str(item).strip() for item in row.get("relevant_kb_ids", []) if str(item).strip()]
        queries.append(
            BenchmarkQuery(
                qid=qid,
                question=question,
                gold_kb_id=gold_kb_id,
                ground_truth=str(row.get("ground_truth", "")).strip(),
                relevant_kb_ids=relevant,
                metadata={
                    key: value
                    for key, value in row.items()
                    if key not in {"qid", "question", "gold_kb_id", "relevant_kb_ids", "ground_truth"}
                },
            )
        )
    return queries


def best_relevant_doc_id(scores: dict[str, int]) -> str:
    ranked = sorted(scores.items(), key=lambda item: (-int(item[1]), item[0]))
    return ranked[0][0] if ranked else ""


def load_qrels_tsv(path: Path) -> dict[str, dict[str, int]]:
    rows = path.read_text(encoding="utf-8").splitlines()
    parsed: dict[str, dict[str, int]] = {}
    for raw in rows[1:]:
        parts = raw.strip().split("\t")
        if len(parts) < 3:
            continue
        qid, doc_id, score = parts[0].strip(), parts[1].strip(), parts[2].strip()
        if not qid or not doc_id:
            continue
        parsed.setdefault(qid, {})[doc_id] = int(score or 0)
    return parsed


def corpus_text(row: dict[str, str]) -> str:
    return f"{row.get('title', '').strip()}\n\n{row.get('text', '').strip()}".strip()


def safe_filename(value: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "-" for ch in value.strip().lower())
    while "--" in cleaned:
        cleaned = cleaned.replace("--", "-")
    return cleaned.strip("-") or "item"


def materialized_doc_filename(doc_id: str) -> str:
    digest = hashlib.sha1(doc_id.encode("utf-8")).hexdigest()[:10]
    return f"{safe_filename(doc_id)}-{digest}.txt"


@contextlib.contextmanager
def _temporary_sys_path(path: Path):
    sys.path.insert(0, path.as_posix())
    try:
        yield
    finally:
        with contextlib.suppress(ValueError):
            sys.path.remove(path.as_posix())


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        payload = json.loads(raw)
        if isinstance(payload, dict):
            rows.append(payload)
    return rows
