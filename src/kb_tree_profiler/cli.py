from __future__ import annotations

import argparse
import json

from .benchmark import run_benchmark_cli
from .config import load_config
from .pipeline import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(prog="kb-profile")
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="Build the knowledge-base tree profile")
    build.add_argument("--config", required=True, help="Path to YAML config")

    benchmark = sub.add_parser("benchmark", help="Run the multi-KB benchmark adapter")
    benchmark.add_argument("--config", required=True, help="Path to YAML config")
    benchmark.add_argument(
        "--mode",
        required=True,
        choices=["build-kbs", "eval-routing"],
        help="Benchmark mode to run",
    )

    args = parser.parse_args()

    if args.command == "build":
        cfg = load_config(args.config)
        result = run_pipeline(cfg)

        run_summaries = [
            {
                "run_id": run.get("run_id"),
                "paper_slug": run.get("paper_slug"),
                "source_path": run.get("source_path"),
                "output_dir": run.get("output_dir"),
                "run_type": (
                    getattr(run.get("report"), "run_type", None)
                    if run.get("status") == "success"
                    else run.get("run_type")
                ),
                "status": run.get("status"),
                "embedding_model": (
                    getattr(run.get("report"), "embedding_model", None)
                    if run.get("status") == "success"
                    else run.get("embedding_model")
                ),
                "document_count": run.get("report").document_count if run.get("status") == "success" else run.get("document_count"),
                "chunk_count": run.get("report").chunk_count if run.get("status") == "success" else None,
                "node_count": run.get("report").node_count if run.get("status") == "success" else None,
                "existing_run_id": run.get("existing_run_id"),
                "reason": run.get("reason"),
                "error": run.get("error"),
            }
            for run in result.get("runs", [])
        ]

        print(
            json.dumps(
                {
                    "summary": result.get("summary", {}),
                    "runs": run_summaries,
                },
                indent=2,
            )
        )
    elif args.command == "benchmark":
        cfg = load_config(args.config)
        print(json.dumps(run_benchmark_cli(cfg, args.mode), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
