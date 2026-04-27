# KB Tree Profiler

Build and benchmark tree-structured knowledge profiles for retrieval and routing.

## Setup

```bash
cd /Users/bobuk/Desktop/MULTIRAG/profile
python3 -m venv .venv
source .venv/bin/activate
pip install -e .[dev]
```

Run tests:

```bash
pytest
```

## Retrieval Testing

The common workflow is:

1. Build the profile for the dataset.
2. Run retrieval evaluation against that built profile.
3. Inspect results in `benchmark_out/<dataset>/benchmark_summary.json`.

### SciFact

```bash
cd /Users/bobuk/Desktop/MULTIRAG/profile
source .venv/bin/activate
rm -rf benchmark_out/scifact
python -m kb_tree_profiler.cli benchmark --config configs/benchmark-scifact-corpus.yaml --mode build-kbs
python -m kb_tree_profiler.cli benchmark --config configs/benchmark-scifact-corpus.yaml --mode eval-routing
```

### NFCorpus

```bash
cd /Users/bobuk/Desktop/MULTIRAG/profile
source .venv/bin/activate
rm -rf benchmark_out/nfcorpus
python -m kb_tree_profiler.cli benchmark --config configs/benchmark-nfcorpus-corpus.yaml --mode build-kbs
python -m kb_tree_profiler.cli benchmark --config configs/benchmark-nfcorpus-corpus.yaml --mode eval-routing
```

These corpus benchmark configs currently evaluate:
- `raw-hybrid-global`
- `profile-route+raw-within-kb`
- `profile-route+tree-guided-within-kb`

Tree-guided routing ablation modes:
- `prototype_only`
- `prototype_chunks`
- `medoid_plus_prototype`
- `prototype_plus_keywords`
- `medoid_plus_prototype_plus_keywords`

Additional routing strategy experiment for over-pruning:
- `parent_only_descendants`

Set them with `benchmark.routing.mode` in your benchmark config. The default remains `legacy` so existing configs keep the current behavior until you switch modes explicitly.

Important output files:
- `benchmark_out/<dataset>/benchmark_summary.json`
- `benchmark_out/<dataset>/<system>/retrieval_run.jsonl`
- `benchmark_out/<dataset>/<system>/routing_run.jsonl`
- `benchmark_out/<dataset>/profile_builds/.../tree_profile.json`

## Benchmark Automation

One-command benchmark runner:

```bash
cd /Users/bobuk/Desktop/MULTIRAG/profile
./scripts/run_benchmark_suite.sh
```

What it does:
- builds KB artifacts
- runs retrieval evaluation
- writes artifacts to `benchmark_out/`

Ready presets:
- `configs/benchmark-scifact-corpus.yaml`
- `configs/benchmark-nfcorpus-corpus.yaml`
- `configs/benchmark-multi-kb.yaml`

Direct CLI examples:

```bash
kb-profile benchmark --config configs/benchmark-scifact-corpus.yaml --mode build-kbs
kb-profile benchmark --config configs/benchmark-scifact-corpus.yaml --mode eval-routing
```

Routing ablation helper:

```bash
cd /Users/bobuk/Desktop/MULTIRAG/profile
./scripts/run_routing_ablation.sh configs/benchmark-nfcorpus-corpus.yaml eval-routing
```

The ablation runner reuses the same built hierarchy, runs all five routing modes above, and writes a consolidated CSV under `benchmark_out/<dataset>/routing_ablation.csv`.

Multi-dataset KB routing:

```bash
kb-profile benchmark --config configs/benchmark-multi-kb.yaml --mode build-kbs
kb-profile benchmark --config configs/benchmark-multi-kb.yaml --mode eval-routing
```

For `benchmark-multi-kb.yaml`, each `benchmark.kb_registry` entry is one knowledge base. Use `build_scope: "corpus"` when one whole dataset should become one hierarchical KB profile.

## Outputs

- Per-paper runs are written to `out/runs/<timestamp--paper-slug>/`:
  - `chunks.jsonl`
  - `leaf_nodes.json`
  - `tree_profile.json`
  - `build_report.json`
  - `cluster_points.json` (exact embedded chunks projected to 2D with leaf-cluster assignment)
  - `vector_clusters.json` (raw embedding vectors with BERTopic topic IDs and UMAP-2D coordinates)
- Shared run metadata:
  - `out/runs/index.json`
  - `out/latest_run.json`
- Re-run behavior:
  - By default, already-generated source files are skipped (`output.skip_existing: true`).
  - Set `output.skip_existing: false` if you want to force regeneration.

## Notes

- PDF parsing is handled via `docling`. Ensure it is installed and importable in your environment.
- Default profile building is non-LLM. Prototypes and summaries are generated with the local extractive summarizer.
- Default retrieval benchmarks use local embedding models. The current default embedding config may download models from Hugging Face on first use and then cache them locally.
