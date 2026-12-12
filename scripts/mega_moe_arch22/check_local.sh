#!/usr/bin/env bash
# Device-independent checks for the vendored arch22 MegaMoE migration.
# Set CLANG_FORMAT to the pre-commit clang-format binary when it is not on PATH.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORKSPACE="$(cd "${ROOT}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
UPSTREAM="${UPSTREAM:-${WORKSPACE}/ops-transformer}"
PKG="${ROOT}/csrc/moe/mega_moe_arch22"
MOCK_ACL="${ROOT}/tests/csrc/mega_moe_arch22/mock_acl"

echo "==> [1/5] Verify vendored sources against upstream ops-transformer"
"${PYTHON_BIN}" "${ROOT}/scripts/mega_moe_arch22/sync_from_upstream.py" --verify --upstream "${UPSTREAM}"

TMP_DIR="$(mktemp -d /tmp/sgl_mega_moe_cpp.XXXXXX)"
trap 'rm -rf "${TMP_DIR}"' EXIT

echo "==> [2/5] Build and run C++ layout/window parity test"
clang++ -std=c++17 -Wno-logical-op-parentheses \
    -I"${PKG}/op_kernel/arch22" \
    "${ROOT}/tests/csrc/mega_moe_arch22/test_layout.cpp" \
    -o "${TMP_DIR}/test_layout"
"${TMP_DIR}/test_layout"

echo "==> [3/5] Build and run C++ deferred-launch lifetime test"
read -r -a TORCH_INCLUDES <<< "$("${PYTHON_BIN}" -c 'from torch.utils import cpp_extension; print(" ".join("-I" + p for p in cpp_extension.include_paths()))')"
TORCH_LIB="$("${PYTHON_BIN}" -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).resolve().parent / "lib")')"
clang++ -std=c++17 -Wno-deprecated-declarations \
    -I"${PKG}" \
    -I"${MOCK_ACL}" \
    "${TORCH_INCLUDES[@]}" \
    "${ROOT}/tests/csrc/mega_moe_arch22/test_acl_holders.cpp" \
    -L"${TORCH_LIB}" -Wl,-rpath,"${TORCH_LIB}" -lc10 -ltorch_cpu \
    -o "${TMP_DIR}/test_acl_holders"
"${TMP_DIR}/test_acl_holders"

echo "==> [4/5] Run CPU-only pytest suite"
cd "${ROOT}"
"${PYTHON_BIN}" -m pytest -q tests/python/sgl_kernel_npu/test_mega_moe_arch22_cpu.py

echo "==> [5/5] Collect NPU accuracy/performance matrix"
PYTHONPATH="${ROOT}/python/sgl_kernel_npu:${PYTHONPATH:-}" "${PYTHON_BIN}" -m pytest \
    --collect-only -q -m extra_checks tests/python/operators/moe/test_mega_moe_arch22.py

echo "All local checks passed."
