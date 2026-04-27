from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from kb_tree_profiler.exporters import append_run_index, read_run_index, update_latest_pointer
from kb_tree_profiler.pipeline import _make_run_id, _slugify


def test_slugify_and_run_id_uniqueness(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    slug = _slugify("Paper: A/B Testing 2026!!")
    assert slug == "paper-a-b-testing-2026"

    seen: set[str] = set()
    created = datetime(2026, 3, 8, 10, 0, 0, tzinfo=timezone.utc)
    run_id_1 = _make_run_id(slug, created, runs_dir, seen, source_path="/tmp/a.pdf")
    assert run_id_1.startswith("20260308-100000--paper-a-b-testing-2026")

    # Simulate an existing directory collision for same timestamp + slug.
    (runs_dir / run_id_1).mkdir(parents=True, exist_ok=True)
    run_id_2 = _make_run_id(slug, created, runs_dir, seen, source_path="/tmp/a.pdf")
    assert run_id_2 != run_id_1


def test_manifest_append_and_latest_pointer(tmp_path: Path) -> None:
    index_path = tmp_path / "runs" / "index.json"
    latest_path = tmp_path / "latest_run.json"

    record_1 = {
        "run_id": "20260308-100000--paper-a",
        "paper_slug": "paper-a",
        "source_path": "/tmp/paper-a.pdf",
        "output_dir": "/tmp/out/runs/20260308-100000--paper-a",
        "created_at": "2026-03-08T10:00:00+00:00",
        "status": "success",
    }
    record_2 = {
        "run_id": "20260308-100100--paper-b",
        "paper_slug": "paper-b",
        "source_path": "/tmp/paper-b.pdf",
        "output_dir": "/tmp/out/runs/20260308-100100--paper-b",
        "created_at": "2026-03-08T10:01:00+00:00",
        "status": "success",
    }

    append_run_index(index_path, record_1)
    append_run_index(index_path, record_2)

    payload = read_run_index(index_path)
    assert len(payload) == 2
    assert payload[0]["run_id"] == record_1["run_id"]
    assert payload[1]["run_id"] == record_2["run_id"]

    update_latest_pointer(latest_path, record_2)
    latest = json.loads(latest_path.read_text(encoding="utf-8"))
    assert latest["run_id"] == record_2["run_id"]
