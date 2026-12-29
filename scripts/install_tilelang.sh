#!/usr/bin/env bash
set -euo pipefail

# Install TileLang for the Ascend 950 (arch35) test image.
#
# The PyPI wheel is a fat build that includes the Ascend backend, so no source
# build is needed. Pin the requested version and keep the already-installed
# torch/torch_npu versions fixed so dependency resolution cannot replace them.

TILELANG_VERSION="${1:-0.1.16}"
EXTRA_REQUIREMENTS=()
if [[ -n "${TILELANG_WHEEL:-}" ]]; then
    TILELANG_REQ="${TILELANG_WHEEL}"
    EXPECTED_TILELANG_VERSION="custom"
else
    TILELANG_REQ="tilelang==${TILELANG_VERSION}"
    EXPECTED_TILELANG_VERSION="${TILELANG_VERSION}"
    # TileLang 0.1.15 requires apache-tvm-ffi >=0.1.11,<0.1.13.
    if [[ "${TILELANG_VERSION}" == 0.1.15 ]]; then
        EXTRA_REQUIREMENTS+=("apache-tvm-ffi==0.1.12")
    fi
fi

CONSTRAINTS="$(mktemp)"
trap 'rm -f "${CONSTRAINTS}"' EXIT

python3 - "${CONSTRAINTS}" <<'PY'
import sys
from importlib.metadata import PackageNotFoundError, version

names = {
    "torch": ("torch",),
    "torch-npu": ("torch-npu", "torch_npu"),
}
with open(sys.argv[1], "w", encoding="utf-8") as f:
    for display, candidates in names.items():
        for candidate in candidates:
            try:
                installed = version(candidate)
            except PackageNotFoundError:
                continue
            f.write(f"{display}=={installed}\n")
            print(f"constraining {display}=={installed}")
            break
        else:
            print(f"warning: {display} is not installed; no constraint written", file=sys.stderr)
PY

EXPECTED_TORCH="$(python3 -c 'from importlib.metadata import version; print(version("torch"))')"

if [[ -n "${TILELANG_WHEEL:-}" ]]; then
    echo "Installing TileLang from override: ${TILELANG_WHEEL}"
fi

python3 -m pip install --no-cache-dir \
    --constraint "${CONSTRAINTS}" \
    --only-binary=:all: \
    "${TILELANG_REQ}" "${EXTRA_REQUIREMENTS[@]}"

python3 - <<PY
from importlib.metadata import version

import tilelang

actual = version("tilelang")
expected = "${EXPECTED_TILELANG_VERSION}"
if expected != "custom" and actual != expected:
    raise SystemExit(f"TileLang version mismatch: expected {expected}, got {actual}")
print(f"Installed TileLang {actual} (module {tilelang.__version__})")
PY

ACTUAL_TORCH="$(python3 -c 'from importlib.metadata import version; print(version("torch"))')"
if [[ "${ACTUAL_TORCH}" != "${EXPECTED_TORCH}" ]]; then
    echo "torch version changed while installing TileLang: ${EXPECTED_TORCH} -> ${ACTUAL_TORCH}" >&2
    exit 1
fi

# A source-only image build has no NPU. The CI test job always runs this check.
if [[ -n "${GITHUB_ACTIONS:-}" || -e /dev/davinci_manager ]]; then
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    echo "Running TileLang add-kernel smoke test"
    python3 "${SCRIPT_DIR}/smoke_test_tilelang_add.py"
fi
