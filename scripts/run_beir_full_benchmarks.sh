#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROFILE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE_DIR="$(cd "${PROFILE_DIR}/.." && pwd)"
PYTHON_BIN="${PROFILE_DIR}/.venv/bin/python3.14"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="python3"
fi

BUILD_ONLY=0
DATASETS=()
for arg in "$@"; do
  if [[ "${arg}" == "--build-only" ]]; then
    BUILD_ONLY=1
  else
    DATASETS+=("${arg}")
  fi
done

if [[ "${#DATASETS[@]}" -gt 0 ]]; then
  :
else
  DATASETS=(scifact fever fiqa hotpotqa nfcorpus)
fi

for dataset in "${DATASETS[@]}"; do
  CONFIG_PATH="$(mktemp "${PROFILE_DIR}/benchmark-${dataset}.XXXXXX")"
  trap 'rm -f "${CONFIG_PATH}"' EXIT

  cat > "${CONFIG_PATH}" <<EOF
input:
  source_dir: "${WORKSPACE_DIR}/${dataset}/corpus.jsonl"
  glob_patterns: []
  source_format: "beir_jsonl"
  jsonl_path: "${WORKSPACE_DIR}/${dataset}/corpus.jsonl"
  jsonl_id_field: "_id"
  jsonl_title_field: "title"
  jsonl_text_field: "text"

output:
  dir: "${PROFILE_DIR}/out"
  runs_dir: "${PROFILE_DIR}/out/runs"
  latest_pointer_file: "${PROFILE_DIR}/out/latest_run.json"
  skip_existing: false

benchmark:
  work_dir: "${PROFILE_DIR}/benchmark_out"
  skip_existing_builds: false
  systems:
    - "profile-route+raw-within-kb"
    - "profile-route+tree-guided-within-kb"
  route_top_k: 3
  branch_top_k: 2
  chunk_top_k: 8
  datasets:
    dataset_name: "${dataset}"
    scifact_dir: "${WORKSPACE_DIR}/scifact"
    beir_root_dir: "${WORKSPACE_DIR}"

bertopic:
  umap:
    enabled: false
EOF

  echo "==> Building corpus profile for ${dataset}"
  (
    cd "${PROFILE_DIR}"
    PYTHONPATH="${PROFILE_DIR}/src" "${PYTHON_BIN}" -m kb_tree_profiler.cli benchmark --config "${CONFIG_PATH}" --mode build-kbs
  )

  if [[ "${BUILD_ONLY}" -eq 0 ]]; then
    echo "==> Running corpus retrieval benchmark for ${dataset}"
    (
      cd "${PROFILE_DIR}"
      PYTHONPATH="${PROFILE_DIR}/src" "${PYTHON_BIN}" -m kb_tree_profiler.cli benchmark --config "${CONFIG_PATH}" --mode eval-routing
    )
  fi

  rm -f "${CONFIG_PATH}"
  trap - EXIT
done
