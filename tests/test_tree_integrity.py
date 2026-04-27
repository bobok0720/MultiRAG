from __future__ import annotations

from pathlib import Path

from kb_tree_profiler.config import load_config
from kb_tree_profiler.pipeline import run_pipeline


def test_tree_integrity(tmp_path: Path) -> None:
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
output:
  dir: "{out}"
  runs_dir: "{runs}"
  latest_pointer_file: "{latest}"
embedding:
  model_name: "BAAI/bge-large-en-v1.5"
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
        nodes = run["nodes"]
        roots = [n for n in nodes if n.parent_id is None]
        assert len(roots) == 1

        node_map = {n.node_id: n for n in nodes}
        for node in nodes:
            if node.parent_id:
                assert node.parent_id in node_map
            assert isinstance(node.children_ids, list)
            assert node.chunk_count >= 0
            assert node.doc_count >= 0
            assert node.centroid_vector
            assert node.prototype_summary
            assert node.prototype_keywords
            assert node.prototype_embedding
            assert node.prototype_chunk_ids
            assert node.representative_chunk_ids == node.prototype_chunk_ids

        assert run["report"].integrity_checks["tree_integrity"] is True
