#!/usr/bin/env bash
# Device-independent checks for the vendored arch22 MegaMoE migration.
# Set CLANG_FORMAT to the pre-commit clang-format binary when it is not on PATH.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORKSPACE="$(cd "${ROOT}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
UPSTREAM="${UPSTREAM:-${WORKSPACE}/ops-transformer}"
PKG="${ROOT}/csrc/moe/mega_moe_arch22"

echo "==> [1/4] Verify vendored sources against upstream ops-transformer"
"${PYTHON_BIN}" "${ROOT}/scripts/mega_moe_arch22/sync_from_upstream.py" --verify --upstream "${UPSTREAM}"

echo "==> [2/4] Build and run C++ layout/window parity test"
TMP_BIN="$(mktemp /tmp/sgl_mega_moe_layout.XXXXXX)"
trap 'rm -f "${TMP_BIN}"' EXIT
clang++ -std=c++17 -Wno-logical-op-parentheses \
    -I"${PKG}/op_kernel/arch22" \
    "${ROOT}/tests/csrc/mega_moe_arch22/test_layout.cpp" \
    -o "${TMP_BIN}"
"${TMP_BIN}"

echo "==> [3/4] Run CPU-only pytest suite"
cd "${ROOT}"
"${PYTHON_BIN}" -m pytest -q tests/python/sgl_kernel_npu/test_mega_moe_arch22_cpu.py

echo "==> [4/4] Collect NPU accuracy/performance matrix"
PYTHONPATH="${ROOT}/python/sgl_kernel_npu:${PYTHONPATH:-}" "${PYTHON_BIN}" -m pytest \
    --collect-only -q -m extra_checks tests/python/operators/moe/test_mega_moe_arch22.py

echo "All local checks passed."
