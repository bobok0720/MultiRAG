from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def _resolve_qrels_path(dataset_dir: Path) -> Path:
    for candidate in ("test.tsv", "dev.tsv", "train.tsv"):
        path = dataset_dir / "qrels" / candidate
        if path.exists():
            return path
    raise FileNotFoundError(f"No qrels TSV found under {dataset_dir / 'qrels'}")


def _load_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            qid = str(row.get("query-id", "")).strip()
            doc_id = str(row.get("corpus-id", "")).strip()
            if not qid or not doc_id:
                continue
            qrels.setdefault(qid, {})[doc_id] = int(row.get("score", 0))
    return qrels


def _load_queries(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            raw = line.strip()
            if not raw:
                continue
            row = json.loads(raw)
            if not isinstance(row, dict):
                continue
            qid = str(row.get("_id", "")).strip()
            text = str(row.get("text", "")).strip()
            if qid and text:
                rows.append({"qid": qid, "question": text})
    return rows


def _emit_rows(dataset_name: str, kb_id: str, dataset_dir: Path, limit: int) -> list[dict[str, object]]:
    queries = _load_queries(dataset_dir / "queries.jsonl")
    qrels = _load_qrels(_resolve_qrels_path(dataset_dir))
    out: list[dict[str, object]] = []
    for row in queries:
        qid = row["qid"]
        if qid not in qrels:
            continue
        out.append(
            {
                "qid": f"{kb_id}:{qid}",
                "question": row["question"],
                "gold_kb_id": kb_id,
                "relevant_kb_ids": [kb_id],
                "metadata": {
                    "source_dataset": dataset_name,
                    "source_qid": qid,
                    "qrels_doc_count": len(qrels[qid]),
                },
            }
        )
        if len(out) >= limit:
            break
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a multi-KB routing query file from BEIR-style datasets.")
    parser.add_argument("--workspace", default="/Users/bobuk/Desktop/MULTIRAG", help="Workspace root containing dataset folders.")
    parser.add_argument(
        "--out",
        default="/Users/bobuk/Desktop/MULTIRAG/profile/configs/scifact-nfcorpus-routing-queries.jsonl",
        help="Output JSONL path.",
    )
    parser.add_argument("--limit-per-kb", type=int, default=100, help="Maximum number of queries to keep per KB.")
    args = parser.parse_args()

    workspace = Path(args.workspace).resolve()
    output_path = Path(args.out).resolve()
    dataset_specs = [
        ("scifact", "scifact-kb"),
        ("nfcorpus", "nfcorpus-kb"),
    ]

    rows: list[dict[str, object]] = []
    for dataset_name, kb_id in dataset_specs:
        dataset_dir = workspace / dataset_name
        rows.extend(_emit_rows(dataset_name, kb_id, dataset_dir, args.limit_per_kb))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(json.dumps({"out": output_path.as_posix(), "rows": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
