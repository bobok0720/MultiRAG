from __future__ import annotations

import json
from pathlib import Path

import pytest

from kb_tree_profiler.config import load_config
from kb_tree_profiler.pipeline import run_pipeline


def test_skip_existing_successful_runs(tmp_path: Path) -> None:
    source_dir = tmp_path / "docs"
    source_dir.mkdir(parents=True, exist_ok=True)
    (source_dir / "paper.txt").write_text("Abstract\n\nMethods and experiments.", encoding="utf-8")

    out_dir = tmp_path / "out"
    runs_dir = out_dir / "runs"
    latest_file = out_dir / "latest_run.json"

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        """
input:
  source_dir: "{source}"
  glob_patterns: ["**/*.txt"]
output:
  dir: "{out}"
  runs_dir: "{runs}"
  latest_pointer_file: "{latest}"
  skip_existing: true
""".format(
            source=source_dir.as_posix(),
            out=out_dir.as_posix(),
            runs=runs_dir.as_posix(),
            latest=latest_file.as_posix(),
        ),
        encoding="utf-8",
    )

    cfg = load_config(cfg_path)
    first = run_pipeline(cfg)
    assert first["summary"]["runs_succeeded"] == 1
    assert first["summary"]["runs_skipped"] == 0

    second = run_pipeline(cfg)
    assert second["summary"]["runs_succeeded"] == 0
    assert second["summary"]["runs_failed"] == 0
    assert second["summary"]["runs_skipped"] == 1
    assert second["runs"][0]["status"] == "skipped"
    assert second["runs"][0]["reason"] == "already_generated"

    index_file = runs_dir / "index.json"
    records = json.loads(index_file.read_text(encoding="utf-8"))
    success_records = [r for r in records if r.get("status") == "success"]
    assert len(success_records) == 1


def test_skip_existing_is_model_aware(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        "kb_tree_profiler.embedder.SentenceTransformersEmbedder.embed_texts",
        lambda self, texts: [[0.1] * 16 for _ in texts],
    )

    source_dir = tmp_path / "docs"
    source_dir.mkdir(parents=True, exist_ok=True)
    (source_dir / "paper.txt").write_text("Abstract\n\nMethods and experiments.", encoding="utf-8")

    out_dir = tmp_path / "out"
    runs_dir = out_dir / "runs"
    latest_file = out_dir / "latest_run.json"

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        """
input:
  source_dir: "{source}"
  glob_patterns: ["**/*.txt"]
embedding:
  model_name: "BAAI/bge-large-en-v1.5"
output:
  dir: "{out}"
  runs_dir: "{runs}"
  latest_pointer_file: "{latest}"
  skip_existing: true
""".format(
            source=source_dir.as_posix(),
            out=out_dir.as_posix(),
            runs=runs_dir.as_posix(),
            latest=latest_file.as_posix(),
        ),
        encoding="utf-8",
    )

    first_cfg = load_config(cfg_path)
    first = run_pipeline(first_cfg)
    assert first["summary"]["runs_succeeded"] == 1
    assert first["summary"]["runs_skipped"] == 0

    cfg_path.write_text(
        """
input:
  source_dir: "{source}"
  glob_patterns: ["**/*.txt"]
embedding:
  model_name: "test/model-b"
output:
  dir: "{out}"
  runs_dir: "{runs}"
  latest_pointer_file: "{latest}"
  skip_existing: true
""".format(
            source=source_dir.as_posix(),
            out=out_dir.as_posix(),
            runs=runs_dir.as_posix(),
            latest=latest_file.as_posix(),
        ),
        encoding="utf-8",
    )

    second_cfg = load_config(cfg_path)
    second = run_pipeline(second_cfg)
    assert second["summary"]["runs_succeeded"] == 1
    assert second["summary"]["runs_skipped"] == 0

    records = json.loads((runs_dir / "index.json").read_text(encoding="utf-8"))
    success_records = [r for r in records if r.get("status") == "success"]
    assert len(success_records) == 2
    models = {str(r.get("embedding_model")) for r in success_records}
    assert "BAAI/bge-large-en-v1.5" in models
    assert "test/model-b" in models


def test_skip_existing_corpus_run_uses_doc_set_fingerprint(tmp_path: Path) -> None:
    source_dir = tmp_path / "docs"
    source_dir.mkdir(parents=True, exist_ok=True)
    (source_dir / "paper_a.txt").write_text("Abstract\n\nShared concepts.", encoding="utf-8")
    (source_dir / "paper_b.txt").write_text("Methods\n\nShared concepts expanded.", encoding="utf-8")

    out_dir = tmp_path / "out"
    runs_dir = out_dir / "runs"
    latest_file = out_dir / "latest_run.json"

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        """
input:
  source_dir: "{source}"
  glob_patterns: ["**/*.txt"]
output:
  dir: "{out}"
  runs_dir: "{runs}"
  latest_pointer_file: "{latest}"
  skip_existing: true
  corpus:
    enabled: true
""".format(
            source=source_dir.as_posix(),
            out=out_dir.as_posix(),
            runs=runs_dir.as_posix(),
            latest=latest_file.as_posix(),
        ),
        encoding="utf-8",
    )

    cfg = load_config(cfg_path)
    first = run_pipeline(cfg)
    assert first["summary"]["runs_succeeded"] == 3
    assert first["summary"]["runs_skipped"] == 0

    second = run_pipeline(cfg)
    assert second["summary"]["runs_succeeded"] == 0
    assert second["summary"]["runs_failed"] == 0
    assert second["summary"]["runs_skipped"] == 3
    skipped_run_types = {run.get("run_type") for run in second["runs"]}
    assert skipped_run_types == {"document", "corpus"}

    (source_dir / "paper_c.txt").write_text("Results\n\nA new document joins the corpus.", encoding="utf-8")

    third = run_pipeline(cfg)
    assert third["summary"]["runs_succeeded"] == 2
    assert third["summary"]["runs_skipped"] == 2
    success_run_types = sorted(run.get("report").run_type for run in third["runs"] if run.get("status") == "success")
    assert success_run_types == ["corpus", "document"]

    records = json.loads((runs_dir / "index.json").read_text(encoding="utf-8"))
    success_corpus_records = [r for r in records if r.get("status") == "success" and r.get("run_type") == "corpus"]
    assert len(success_corpus_records) == 2
    fingerprints = {str(r.get("input_fingerprint")) for r in success_corpus_records}
    assert len(fingerprints) == 2
