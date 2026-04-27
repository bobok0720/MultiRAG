#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROFILE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${PROFILE_DIR}/.venv"
DEFAULT_CONFIG="${PROFILE_DIR}/configs/benchmark-suite.yaml"
if [[ ! -f "${DEFAULT_CONFIG}" ]]; then
  DEFAULT_CONFIG="${PROFILE_DIR}/configs/benchmark-scifact-corpus.yaml"
fi
CONFIG_PATH="${1:-${DEFAULT_CONFIG}}"

if [[ ! -f "${CONFIG_PATH}" ]]; then
  echo "Config not found: ${CONFIG_PATH}" >&2
  exit 1
fi

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  python3 -m venv "${VENV_DIR}"
fi

source "${VENV_DIR}/bin/activate"

python -m pip install --upgrade pip >/dev/null
python -m pip install -e "${PROFILE_DIR}[dev]" >/dev/null

cd "${PROFILE_DIR}"

echo "Building KB artifacts..."
kb-profile benchmark --config "${CONFIG_PATH}" --mode build-kbs

echo "Running retrieval benchmark..."
kb-profile benchmark --config "${CONFIG_PATH}" --mode eval-routing

echo "Benchmark artifacts written under ${PROFILE_DIR}/benchmark_out"
