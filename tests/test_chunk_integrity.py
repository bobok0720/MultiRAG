from __future__ import annotations

from pathlib import Path

from kb_tree_profiler.config import load_config
from kb_tree_profiler.pipeline import run_pipeline


def test_chunk_integrity(tmp_path: Path) -> None:
    source_dir = tmp_path / "docs"
    source_dir.mkdir(parents=True, exist_ok=True)
    (source_dir / "paper_a.txt").write_text("Intro\n\nMethods connect ideas.", encoding="utf-8")
    (source_dir / "paper_b.txt").write_text("Abstract\n\nResults validate ideas.", encoding="utf-8")

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        """
input:
  source_dir: "{source}"
  glob_patterns: ["**/*.txt"]
chunking:
  max_tokens_per_chunk: 60
  prose_target_max_tokens: 60
  table_max_tokens: 60
  caption_max_tokens: 60
  reference_max_tokens: 60
  code_max_tokens: 60
  heading_max_tokens: 60
output:
  dir: "{out}"
  runs_dir: "{runs}"
  latest_pointer_file: "{latest}"
""".format(
            source=source_dir.as_posix(),
            out=(tmp_path / "out").as_posix(),
            runs=(tmp_path / "out" / "runs").as_posix(),
            latest=(tmp_path / "out" / "latest_run.json").as_posix(),
        ),
        encoding="utf-8",
    )

    cfg = load_config(cfg_path)
    result = run_pipeline(cfg)

    success_runs = [run for run in result["runs"] if run.get("status") == "success"]
    assert success_runs

    for run in success_runs:
        report = run["report"]
        assert report.integrity_checks["chunk_integrity"] is True

        by_doc: dict[str, list] = {}
        for chunk in run["chunks"]:
            by_doc.setdefault(chunk.doc_id, []).append(chunk)
            assert chunk.section_path
            assert chunk.doc_title
            assert chunk.major_section
            assert chunk.subsection
            assert chunk.chunk_type

        for seq in by_doc.values():
            seq = sorted(seq, key=lambda c: c.chunk_index)
            for i, chunk in enumerate(seq):
                assert chunk.chunk_index == i
                assert (chunk.prev_chunk_id == seq[i - 1].chunk_id) if i > 0 else (chunk.prev_chunk_id is None)
                assert (chunk.next_chunk_id == seq[i + 1].chunk_id) if i < len(seq) - 1 else (chunk.next_chunk_id is None)
