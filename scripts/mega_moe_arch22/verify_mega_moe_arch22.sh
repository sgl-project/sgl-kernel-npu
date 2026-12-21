#!/usr/bin/env bash
# Verify the single mega_moe_arch22 operator on an Ascend A3 host:
# build only this operator, install the wheel, then run CPU contract tests and
# the NPU accuracy matrix.
#
# Usage:
#   bash scripts/mega_moe_arch22/verify_mega_moe_arch22.sh [--skip-build]
#
# Options:
#   --skip-build          reuse the already-installed sgl-kernel-npu wheel
#   -h, --help            show this help
#
# Environment:
#   CANN_HOME             CANN install path (auto-detected if unset)
#   VERIFY_RESULTS_DIR    log directory (default: <repo>/mega_moe_arch22_verify_results)
#   VERIFY_MAKE_CLEAN     default 1; set 0 to reuse build intermediates
#   VERIFY_ACCURACY_K     pytest -k expression for the accuracy matrix (default: accuracy)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SKIP_BUILD="${SGL_MEGA_MOE_SKIP_BUILD:-0}"

usage() {
    sed -n '2,17p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

for arg in "$@"; do
    case "${arg}" in
        --skip-build)
            SKIP_BUILD=1
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument: ${arg}" >&2
            usage >&2
            exit 2
            ;;
    esac
done

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY || true

# Vendor set_env.sh scripts reference unset vars (e.g. ZSH_VERSION).
set +u
export ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"
if [[ -f "${ASCEND_HOME_PATH}/set_env.sh" ]]; then
    # shellcheck disable=SC1091
    source "${ASCEND_HOME_PATH}/set_env.sh"
fi
if [[ -z "${CANN_HOME:-}" ]]; then
    for candidate in /usr/local/Ascend/cann-9.3.0 /usr/local/Ascend/cann-9.2.0 /usr/local/Ascend/cann; do
        if [[ -f "${candidate}/set_env.sh" ]]; then
            CANN_HOME="${candidate}"
            break
        fi
    done
fi
if [[ -n "${CANN_HOME:-}" && -f "${CANN_HOME}/set_env.sh" ]]; then
    # shellcheck disable=SC1091
    source "${CANN_HOME}/set_env.sh"
fi
if [[ -f /usr/local/Ascend/nnal/atb/set_env.sh ]]; then
    # shellcheck disable=SC1091
    source /usr/local/Ascend/nnal/atb/set_env.sh || true
fi
set -u

if [[ -z "${ASCEND_HOME_PATH:-}" || ! -d "${ASCEND_HOME_PATH}" ]]; then
    echo "ERROR: CANN is not initialized. Source the CANN set_env.sh or set CANN_HOME." >&2
    exit 1
fi

if ! command -v python3 >/dev/null 2>&1; then
    echo "ERROR: python3 is required" >&2
    exit 1
fi

RESULTS="${VERIFY_RESULTS_DIR:-${ROOT}/mega_moe_arch22_verify_results}"
mkdir -p "${RESULTS}"
cd "${ROOT}"

export PYTHONDONTWRITEBYTECODE=1
export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-1200}"
export MOE_EXPERT_TOKEN_NUMS_TYPE=1

echo "==> [1/4] Preflight (CANN=${ASCEND_HOME_PATH})"
python3 - <<'PY'
try:
    import torch
    import torch_npu
    import cann_ops_transformer
except Exception as exc:
    raise SystemExit(
        "ERROR: activate the NPU Python environment first; importing torch, "
        f"torch_npu and cann_ops_transformer failed: {type(exc).__name__}: {exc}"
    )
print(f"python environment OK (torch {torch.__version__})")
PY

if [[ "${SKIP_BUILD}" != "1" ]]; then
    echo "==> [2/4] Build only mega_moe_arch22 and install wheel"
    if [[ ! -f third_party/catlass/include/catlass/catlass.hpp ]]; then
        if [[ -d "${ROOT}/.git" ]]; then
            git -C "${ROOT}" submodule update --init third_party/catlass || {
                echo "ERROR: failed to initialize third_party/catlass." >&2
                echo "       Need catlass commit 70eda02b1271ff0e8c47db94469fae576feba97b;" >&2
                echo "       on an offline host copy catlass into ${ROOT}/third_party/catlass." >&2
                exit 1
            }
        else
            echo "ERROR: third_party/catlass is missing; copy catlass into ${ROOT}/third_party/catlass." >&2
            exit 1
        fi
    fi

    if [[ "${VERIFY_MAKE_CLEAN:-1}" == "1" ]]; then
        python3 setup.py --arch-version 2201 --make-clean --ops mega_moe_arch22 \
            --without-third-party -j "$(nproc)" 2>&1 | tee "${RESULTS}/build.log"
    else
        python3 setup.py --arch-version 2201 --ops mega_moe_arch22 \
            --without-third-party -j "$(nproc)" 2>&1 | tee "${RESULTS}/build.log"
    fi

    WHEEL="$(ls -t "${ROOT}"/output/sgl_kernel_npu-*.whl 2>/dev/null | head -n 1 || true)"
    if [[ -z "${WHEEL}" ]]; then
        echo "ERROR: build finished without producing an sgl_kernel_npu wheel in ${ROOT}/output" >&2
        exit 1
    fi
    echo "Installing ${WHEEL}"
    python3 -m pip install --force-reinstall --no-deps "${WHEEL}" 2>&1 | tee "${RESULTS}/install.log"
else
    echo "==> [2/4] Skip build (reusing installed wheel)"
fi

echo "==> Checking installed operator and hardware"
python3 - <<'PY'
import torch
import torch_npu
import sgl_kernel_npu
from sgl_kernel_npu.operators.utils.generation import get_hardware

if not hasattr(torch.ops.npu, "sgl_mega_moe"):
    raise SystemExit("ERROR: installed wheel does not register torch.ops.npu.sgl_mega_moe")
generation = get_hardware().generation.value
if generation != "arch22":
    raise SystemExit(
        f"ERROR: mega_moe_arch22 verification requires arch22 (A3), detected {generation}"
    )
count = torch.npu.device_count()
print(f"hardware generation={generation}, visible NPU count={count}")
if count < 2:
    raise SystemExit(f"ERROR: at least 2 visible NPUs are required, got {count}")
PY

echo "==> [3/4] CPU contract tests"
python3 -m pytest -q -p no:cacheprovider \
    tests/python/sgl_kernel_npu/test_mega_moe_arch22_cpu.py \
    -k 'not vendored_sources_in_sync' 2>&1 | tee "${RESULTS}/cpu_pytest.log"

echo "==> [4/4] NPU accuracy matrix"
ACCURACY_K="${VERIFY_ACCURACY_K:-accuracy}"
python3 -m pytest -m extra_checks -k "${ACCURACY_K}" -v -s -p no:cacheprovider \
    tests/python/operators/moe/test_mega_moe_arch22.py 2>&1 | tee "${RESULTS}/npu_accuracy.log"

echo "==> PASS: mega_moe_arch22 build and accuracy verification succeeded"
echo "Logs: ${RESULTS}"
grep '\[ACC\]' "${RESULTS}/npu_accuracy.log" | tail -n 50 || true
