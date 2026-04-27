from __future__ import annotations

import json
from pathlib import Path

from kb_tree_profiler.config import load_config
from kb_tree_profiler.pipeline import run_pipeline


def test_end_to_end_outputs(tmp_path: Path) -> None:
    source_dir = tmp_path / "docs"
    source_dir.mkdir(parents=True, exist_ok=True)
    (source_dir / "paper_a.txt").write_text("Intro\n\nMethod section with key findings.", encoding="utf-8")
    (source_dir / "paper_b.txt").write_text("Abstract\n\nExperiments show stable behavior.", encoding="utf-8")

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
""".format(
            source=source_dir.as_posix(),
            out=out_dir.as_posix(),
            runs=runs_dir.as_posix(),
            latest=latest_file.as_posix(),
        ),
        encoding="utf-8",
    )

    cfg = load_config(cfg_path)
    result = run_pipeline(cfg)

    success_runs = [run for run in result["runs"] if run.get("status") == "success"]
    assert len(success_runs) == 2

    run_ids = {run["run_id"] for run in success_runs}
    assert len(run_ids) == 2

    for run in success_runs:
        run_output = Path(run["output_dir"])
        chunks_file = run_output / "chunks.jsonl"
        leaf_file = run_output / "leaf_nodes.json"
        tree_file = run_output / "tree_profile.json"
        report_file = run_output / "build_report.json"
        embeddings_file = run_output / "embeddings.json"
        vector_clusters_file = run_output / "vector_clusters.json"
        cluster_keywords_file = run_output / "cluster_keywords.json"

        assert chunks_file.exists()
        assert leaf_file.exists()
        assert tree_file.exists()
        assert report_file.exists()
        assert embeddings_file.exists()
        assert vector_clusters_file.exists()
        assert cluster_keywords_file.exists()

        first_chunk = json.loads(chunks_file.read_text(encoding="utf-8").splitlines()[0])
        assert "doc_id" in first_chunk
        assert "doc_source_path" in first_chunk
        assert "section_path" in first_chunk
        assert "chunk_index" in first_chunk
        assert "token_count" in first_chunk
        assert "prev_chunk_id" in first_chunk
        assert "next_chunk_id" in first_chunk
        assert "doc_title" in first_chunk
        assert "major_section" in first_chunk
        assert "subsection" in first_chunk
        assert "chunk_type" in first_chunk
        assert "is_appendix" in first_chunk
        assert "is_reference" in first_chunk
        assert "is_heading" in first_chunk

        tree = json.loads(tree_file.read_text(encoding="utf-8"))
        assert "root_node_id" in tree
        assert "nodes" in tree

        report = json.loads(report_file.read_text(encoding="utf-8"))
        for key in [
            "document_count",
            "chunk_count",
            "embedding_count",
            "embedding_dimensions",
            "leaf_count",
            "node_count",
            "bertopic_stats",
            "leaf_size_distribution",
            "integrity_checks",
            "run_id",
            "paper_slug",
            "source_path",
            "run_type",
            "embedding_model",
            "created_at",
        ]:
            assert key in report
        assert report["run_type"] == "document"
        assert report["document_count"] == 1

        embeddings_payload = json.loads(embeddings_file.read_text(encoding="utf-8"))
        assert isinstance(embeddings_payload, list)
        assert len(embeddings_payload) == int(report["embedding_count"])
        first_embedding = embeddings_payload[0]
        for key in ["embedding_index", "chunk_id", "topic_id", "vector"]:
            assert key in first_embedding
        assert isinstance(first_embedding["vector"], list)
        assert len(first_embedding["vector"]) == int(report["embedding_dimensions"])

        vector_payload = json.loads(vector_clusters_file.read_text(encoding="utf-8"))
        assert isinstance(vector_payload, list)
        assert len(vector_payload) == int(report["bertopic_stats"]["profile_chunk_count"])
        first_vector = vector_payload[0]
        for key in ["vector_id", "topic_id", "x", "y", "embedding_index"]:
            assert key in first_vector
        assert "leaf_node_id" in first_vector
        assert "doc_id" in first_vector
        assert "doc_title" in first_vector
        assert "doc_source_path" in first_vector

        cluster_keyword_payload = json.loads(cluster_keywords_file.read_text(encoding="utf-8"))
        assert isinstance(cluster_keyword_payload, list)
        assert cluster_keyword_payload
        first_profile = cluster_keyword_payload[0]
        for key in ["cluster_id", "level", "label", "top_keyphrases", "top_keywords", "top_entities", "diagnostics"]:
            assert key in first_profile

    index_file = runs_dir / "index.json"
    assert index_file.exists()
    index_payload = json.loads(index_file.read_text(encoding="utf-8"))
    assert isinstance(index_payload, list)
    success_records = [record for record in index_payload if record.get("status") == "success"]
    assert len(success_records) >= 2
    assert all(isinstance(record.get("embedding_model"), str) and record.get("embedding_model") for record in success_records)
    assert all(record.get("run_type") == "document" for record in success_records)
    assert all(record.get("document_count") == 1 for record in success_records)

    assert latest_file.exists()
    latest_payload = json.loads(latest_file.read_text(encoding="utf-8"))
    assert latest_payload.get("status") == "success"
    assert latest_payload.get("run_id") in run_ids


def test_end_to_end_outputs_with_corpus_run(tmp_path: Path) -> None:
    source_dir = tmp_path / "docs"
    source_dir.mkdir(parents=True, exist_ok=True)
    (source_dir / "paper_a.txt").write_text("Intro\n\nMethod section with shared theory.", encoding="utf-8")
    (source_dir / "paper_b.txt").write_text("Abstract\n\nExperiments confirm the same theory.", encoding="utf-8")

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
    result = run_pipeline(cfg)

    success_runs = [run for run in result["runs"] if run.get("status") == "success"]
    assert len(success_runs) == 3

    document_runs = [run for run in success_runs if run.get("report").run_type == "document"]
    corpus_runs = [run for run in success_runs if run.get("report").run_type == "corpus"]
    assert len(document_runs) == 2
    assert len(corpus_runs) == 1

    corpus_run = corpus_runs[0]
    assert corpus_run["report"].document_count == 2
    assert corpus_run["report"].source_path == source_dir.resolve().as_posix()
    assert corpus_run["report"].bertopic_stats["leaf_assignment_type"] == "global_chunk_cluster"
    assert corpus_run["tree_profile"].stats["document_count"] == 2

    roots = [node for node in corpus_run["nodes"] if node.parent_id is None]
    assert len(roots) == 1
    assert roots[0].doc_count > 1

    corpus_output = Path(corpus_run["output_dir"])
    for filename in [
        "chunks.jsonl",
        "leaf_nodes.json",
        "tree_profile.json",
        "build_report.json",
        "embeddings.json",
        "cluster_points.json",
        "vector_clusters.json",
        "cluster_keywords.json",
    ]:
        assert (corpus_output / filename).exists()

    cluster_points = json.loads((corpus_output / "cluster_points.json").read_text(encoding="utf-8"))
    assert cluster_points
    assert all(isinstance(point.get("doc_source_path"), str) and point["doc_source_path"] for point in cluster_points)

    vector_points = json.loads((corpus_output / "vector_clusters.json").read_text(encoding="utf-8"))
    assert vector_points
    assert all(isinstance(point.get("leaf_node_id"), str) and point["leaf_node_id"] for point in vector_points)
    assert all(isinstance(point.get("doc_source_path"), str) and point["doc_source_path"] for point in vector_points)

    embeddings_payload = json.loads((corpus_output / "embeddings.json").read_text(encoding="utf-8"))
    assert embeddings_payload
    assert all(isinstance(row.get("vector"), list) and row["vector"] for row in embeddings_payload)

    index_payload = json.loads((runs_dir / "index.json").read_text(encoding="utf-8"))
    corpus_records = [record for record in index_payload if record.get("run_type") == "corpus" and record.get("status") == "success"]
    assert len(corpus_records) == 1
    assert corpus_records[0]["document_count"] == 2
    assert isinstance(corpus_records[0].get("input_fingerprint"), str) and corpus_records[0]["input_fingerprint"]


def test_end_to_end_outputs_with_global_corpus_leaf_cluster(tmp_path: Path) -> None:
    source_dir = tmp_path / "docs"
    source_dir.mkdir(parents=True, exist_ok=True)
    (source_dir / "paper_a.txt").write_text("Shared topic alpha.\n\nTheory and evidence stay aligned.", encoding="utf-8")
    (source_dir / "paper_b.txt").write_text("Shared topic beta.\n\nTheory and evidence stay aligned.", encoding="utf-8")
    (source_dir / "paper_c.txt").write_text("Shared topic gamma.\n\nTheory and evidence stay aligned.", encoding="utf-8")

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
    result = run_pipeline(cfg)

    success_runs = [run for run in result["runs"] if run.get("status") == "success"]
    corpus_runs = [run for run in success_runs if run.get("report").run_type == "corpus"]
    assert len(corpus_runs) == 1

    corpus_run = corpus_runs[0]
    assert corpus_run["report"].bertopic_stats["leaf_assignment_type"] == "global_chunk_cluster"
    assert corpus_run["report"].document_count == 3

    chunk_by_id = {chunk.chunk_id: chunk for chunk in corpus_run["chunks"]}
    multi_doc_leafs = []
    for leaf in corpus_run["leaf_nodes"]:
        leaf_doc_ids = {chunk_by_id[chunk_id].doc_id for chunk_id in leaf.children_ids}
        if len(leaf_doc_ids) > 1:
            multi_doc_leafs.append(leaf)

    assert multi_doc_leafs
    assert corpus_run["report"].leaf_count < corpus_run["report"].document_count
