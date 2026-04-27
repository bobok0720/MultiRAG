#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROFILE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PROFILE_DIR}/.venv/bin/python"
BASE_CONFIG="${1:-}"
BENCHMARK_MODE="${2:-eval-routing}"
LABEL="${3:-routing_ablation}"

if [[ -z "${BASE_CONFIG}" ]]; then
  echo "Usage: $0 <base-config.yaml> [eval-routing] [label]" >&2
  exit 1
fi

if [[ "${BENCHMARK_MODE}" != "eval-routing" ]]; then
  echo "Only eval-routing is supported." >&2
  exit 1
fi

if [[ ! -f "${BASE_CONFIG}" ]]; then
  echo "Config not found: ${BASE_CONFIG}" >&2
  exit 1
fi

if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="python3"
fi

MODES=(
  "prototype_only"
  "prototype_chunks"
  "medoid_plus_prototype"
  "prototype_plus_keywords"
  "medoid_plus_prototype_plus_keywords"
)

WORK_DIR_AND_DATASET="$("${PYTHON_BIN}" - <<'PY' "${BASE_CONFIG}" "${PROFILE_DIR}"
import sys
from pathlib import Path
import yaml

config_path = Path(sys.argv[1]).resolve()
profile_dir = Path(sys.argv[2]).resolve()
cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
benchmark = cfg.get("benchmark", {}) if isinstance(cfg, dict) else {}
datasets = benchmark.get("datasets", {}) if isinstance(benchmark, dict) else {}
name = str(datasets.get("dataset_name") or datasets.get("uda_dataset") or "dataset").strip() or "dataset"
work_dir = Path(str(benchmark.get("work_dir", profile_dir / "benchmark_out"))).expanduser()
if not work_dir.is_absolute():
    work_dir = (config_path.parent / work_dir).resolve()
print(f"{work_dir}\t{name}")
PY
)"

WORK_DIR="${WORK_DIR_AND_DATASET%%$'\t'*}"
DATASET_NAME="${WORK_DIR_AND_DATASET#*$'\t'}"
OUTPUT_DIR="${WORK_DIR}/${DATASET_NAME}"
SUMMARY_CSV="${OUTPUT_DIR}/${LABEL}.csv"

echo "==> Building KB artifacts once from ${BASE_CONFIG}"
(
  cd "${PROFILE_DIR}"
  PYTHONPATH="${PROFILE_DIR}/src" "${PYTHON_BIN}" -m kb_tree_profiler.cli benchmark --config "${BASE_CONFIG}" --mode build-kbs >/dev/null
)

SUMMARY_FILES=()
cleanup() {
  for path in "${SUMMARY_FILES[@]}"; do
    rm -f "${path}"
  done
}
trap cleanup EXIT

for mode in "${MODES[@]}"; do
  TMP_CONFIG="$(mktemp "${PROFILE_DIR}/ablation-${mode}.XXXXXX.yaml")"
  TMP_SUMMARY="$(mktemp "${PROFILE_DIR}/ablation-summary-${mode}.XXXXXX.json")"
  SUMMARY_FILES+=("${TMP_CONFIG}" "${TMP_SUMMARY}")

  "${PYTHON_BIN}" - <<'PY' "${BASE_CONFIG}" "${TMP_CONFIG}" "${mode}"
import sys
from pathlib import Path
import yaml

base_path = Path(sys.argv[1])
out_path = Path(sys.argv[2])
mode = sys.argv[3]
cfg = yaml.safe_load(base_path.read_text(encoding="utf-8")) or {}
benchmark = cfg.setdefault("benchmark", {})
routing = benchmark.setdefault("routing", {})
routing["mode"] = mode
benchmark["active_system"] = "profile-route+tree-guided-within-kb"
benchmark["systems"] = ["profile-route+tree-guided-within-kb"]
files = benchmark.setdefault("files", {})
defaults = {
    "routing_run": "routing_run.jsonl",
    "retrieval_run": "retrieval_run.jsonl",
    "comparison": "comparison.json",
    "comparison_csv": "comparison.csv",
    "summary": "benchmark_summary.json",
}
for key, default_name in defaults.items():
    value = str(files.get(key, default_name)).strip() or default_name
    suffix = "".join(Path(value).suffixes)
    stem = value[:-len(suffix)] if suffix else value
    suffix = suffix or ".json"
    files[key] = f"{stem}.{mode}{suffix}"
out_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
PY

  echo "==> Running ${BENCHMARK_MODE} with routing mode ${mode}"
  (
    cd "${PROFILE_DIR}"
    PYTHONPATH="${PROFILE_DIR}/src" "${PYTHON_BIN}" -m kb_tree_profiler.cli benchmark --config "${TMP_CONFIG}" --mode "${BENCHMARK_MODE}"
  ) | tee "${TMP_SUMMARY}" >/dev/null
done

"${PYTHON_BIN}" - <<'PY' "${SUMMARY_CSV}" "${SUMMARY_FILES[@]}"
import csv
import json
import sys
from pathlib import Path

csv_path = Path(sys.argv[1])
summary_paths = [Path(arg) for arg in sys.argv[2:] if arg.endswith(".json")]
rows = []
for path in summary_paths:
    payload = json.loads(path.read_text(encoding="utf-8"))
    for row in payload.get("systems", []):
        if isinstance(row, dict):
            rows.append(row)

if not rows:
    raise SystemExit("No ablation rows were produced.")

header = []
for row in rows:
    for key in row.keys():
        if key not in header:
            header.append(key)

csv_path.parent.mkdir(parents=True, exist_ok=True)
with csv_path.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=header)
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                key: json.dumps(value, ensure_ascii=False)
                if isinstance(value, (dict, list))
                else value
                for key, value in row.items()
            }
        )

print(csv_path)
PY

echo "Ablation summary written to ${SUMMARY_CSV}"
