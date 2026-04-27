from __future__ import annotations

import json
from pathlib import Path

from kb_tree_profiler.config import load_config
from kb_tree_profiler.ingest import ingest_documents
from kb_tree_profiler.parser import parse_documents
from kb_tree_profiler.pipeline import run_pipeline


def test_run_pipeline_supports_jsonl_corpus_input(tmp_path: Path) -> None:
    corpus_path = tmp_path / "corpus.jsonl"
    long_text = " ".join(["Cats purr softly and climb trees."] * 80)
    rows = [
        {"_id": "doc-a", "title": "Alpha", "text": long_text},
        {"_id": "doc-b", "title": "Beta", "text": long_text.replace("Cats", "Dogs").replace("purr", "bark")},
        {"_id": "doc-c", "title": "Gamma", "text": long_text.replace("Cats", "Stars").replace("climb trees", "fill the galaxy")},
    ]
    corpus_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    out_dir = tmp_path / "out"
    runs_dir = out_dir / "runs"
    latest_file = out_dir / "latest_run.json"

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        """
input:
  source_dir: "{source}"
  glob_patterns: []
  source_format: "beir_jsonl"
  jsonl_path: "{source}"
output:
  dir: "{out}"
  runs_dir: "{runs}"
  latest_pointer_file: "{latest}"
  corpus:
    enabled: true
""".format(
            source=corpus_path.as_posix(),
            out=out_dir.as_posix(),
            runs=runs_dir.as_posix(),
            latest=latest_file.as_posix(),
        ),
        encoding="utf-8",
    )

    result = run_pipeline(load_config(cfg_path))

    success_runs = [run for run in result["runs"] if run.get("status") == "success"]
    assert len(success_runs) == 4

    document_runs = [run for run in success_runs if run.get("report").run_type == "document"]
    assert len(document_runs) == 3
    assert all(run["report"].chunk_count == 1 for run in document_runs)
    assert all(run["report"].integrity_checks["chunk_integrity"] is True for run in document_runs)

    corpus_runs = [run for run in success_runs if run.get("report").run_type == "corpus"]
    assert len(corpus_runs) == 1
    corpus_report = corpus_runs[0]["report"]
    assert corpus_report.document_count == 3
    assert corpus_report.source_path == corpus_path.resolve().as_posix()
    assert corpus_report.chunk_count == 3


def test_jsonl_documents_are_kept_as_single_title_prefixed_chunks(tmp_path: Path) -> None:
    corpus_path = tmp_path / "corpus.jsonl"
    row = {
        "_id": "doc-a",
        "title": "Alpha",
        "text": "Sentence one. Sentence two. Sentence three. Sentence four. Sentence five.",
    }
    corpus_path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    docs = ingest_documents(
        source_dir=corpus_path.as_posix(),
        glob_patterns=[],
        source_format="beir_jsonl",
        jsonl_path=corpus_path.as_posix(),
    )
    spans = parse_documents(docs)

    assert len(spans) == 1
    assert spans[0].doc_title == "Alpha"
    assert spans[0].text == "Alpha\n\nSentence one. Sentence two. Sentence three. Sentence four. Sentence five."
