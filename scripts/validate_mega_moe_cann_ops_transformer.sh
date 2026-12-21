#!/usr/bin/env bash
# One-click build and single-operator validation for the bundled
# cann_ops_transformer MegaMoE provider (profile: ops_transformer_megamoe).
#
# Run this on an Ascend A3 (arch22) or A5 (arch35) host with CANN 9.2/9.3,
# matching torch/torch_npu, pytest, ninja, and at least 4 visible NPUs.
# The script auto-detects A3/A5, compiles only the pinned ops-transformer
# MegaMoE provider, installs the wheel, then runs the MegaMoE accuracy and
# performance test matrix.
#
# Usage:
#   bash scripts/validate_mega_moe_cann_ops_transformer.sh [options]
#
# Options:
#   --arch auto|a3|a5   Select target architecture (default: auto-detect)
#   --skip-build        Reuse the already-installed sgl-kernel-npu wheel
#   -h, --help          Show this help
#
# Environment:
#   ASCEND_HOME_PATH    CANN SDK path (auto-initialized from set_env.sh)
#   CANN_HOME           Optional CANN install root used to source set_env.sh
#   MEGA_MOE_RESULTS_DIR  Result/log directory (default: <repo>/mega_moe_cann_ops_transformer_results)
#   MEGA_MOE_ARCH       Same as --arch
#   MEGA_MOE_SKIP_BUILD Same effect as --skip-build (1/0)
#   MEGA_MOE_REFERENCE_SHIM  Set to 0 to disable the temporary reference shim
#                            used only when top-level cann_ops_transformer is absent.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARCH_ARG="${MEGA_MOE_ARCH:-auto}"
SKIP_BUILD="${MEGA_MOE_SKIP_BUILD:-0}"
# A minimal dual-arch host-only operator is selected solely because the wheel
# build requires at least one native operator; the only ops-transformer
# operator compiled here is sgl_mega_moe (isolated MegaMoE) from the
# ops_transformer_megamoe profile.
PACKAGING_ANCHOR="transfer_kv_dim_exchange"
PROFILE_NAME="ops_transformer_megamoe"

usage() {
    awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "${BASH_SOURCE[0]}"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --arch)
            [[ $# -ge 2 ]] || { echo "ERROR: --arch requires a value" >&2; exit 2; }
            ARCH_ARG="$2"
            shift 2
            ;;
        --arch=*)
            ARCH_ARG="${1#*=}"
            shift
            ;;
        --skip-build)
            SKIP_BUILD=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument: $1" >&2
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
    echo "ERROR: CANN is not initialized. Source the CANN set_env.sh or set ASCEND_HOME_PATH/CANN_HOME." >&2
    exit 1
fi
if ! command -v python3 >/dev/null 2>&1; then
    echo "ERROR: python3 is required" >&2
    exit 1
fi

echo "==> [1/5] Preflight and architecture detection"
python3 - <<'PY'
import importlib
import sys

missing = []
for name in ("torch", "torch_npu", "pytest", "ninja"):
    try:
        importlib.import_module(name)
    except Exception as exc:  # pragma: no cover - environment dependent
        missing.append(f"{name} ({exc})")
if missing:
    raise SystemExit(
        "ERROR: missing Python dependencies; activate the NPU test environment first:\n  "
        + "\n  ".join(missing)
    )
import torch
import torch_npu

print(f"python environment OK (torch {torch.__version__}, torch_npu {torch_npu.__version__})")
PY

detect_arch() {
    local detected=""
    detected="$(
        python3 - "$ROOT/python/sgl_kernel_npu/sgl_kernel_npu/operators/utils/generation.py" <<'PY' 2>/dev/null || true
import importlib.util
import sys

spec = importlib.util.spec_from_file_location("mega_moe_generation", sys.argv[1])
if spec is None or spec.loader is None:
    raise SystemExit(1)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
print(module.get_hardware().generation.value)
PY
    )"
    if [[ "${detected}" == "arch22" || "${detected}" == "arch35" ]]; then
        printf '%s\n' "${detected}"
        return 0
    fi
    local board=""
    board="$(npu-smi info -t board -i 0 2>/dev/null || true)"
    if [[ "${board,,}" == *950* ]]; then
        printf 'arch35\n'
        return 0
    fi
    if [[ "${board,,}" == *910* || "${board,,}" == *a3* ]]; then
        printf 'arch22\n'
        return 0
    fi
    return 1
}

if [[ "${ARCH_ARG}" == "auto" ]]; then
    if ! DETECTED_ARCH="$(detect_arch)"; then
        echo "ERROR: could not detect A3/A5 hardware; pass --arch a3 or --arch a5" >&2
        exit 1
    fi
else
    case "${ARCH_ARG,,}" in
        a3|arch22|910|2201) DETECTED_ARCH="arch22" ;;
        a5|arch35|950|3510) DETECTED_ARCH="arch35" ;;
        *)
            echo "ERROR: invalid --arch '${ARCH_ARG}' (expected auto, a3 or a5)" >&2
            exit 2
            ;;
    esac
fi

case "${DETECTED_ARCH}" in
    arch22)
        ARCH_VERSION="2201"
        ARCH_LABEL="A3 (arch22)"
        ;;
    arch35)
        ARCH_VERSION="3510"
        ARCH_LABEL="A5 (arch35)"
        ;;
    *)
        echo "ERROR: unsupported detected architecture: ${DETECTED_ARCH}" >&2
        exit 1
        ;;
esac

CARDS="$(python3 -c 'import torch, torch_npu; print(torch.npu.device_count())' 2>/dev/null || true)"
if [[ ! "${CARDS}" =~ ^[0-9]+$ || "${CARDS}" -lt 4 ]]; then
    echo "ERROR: at least 4 visible NPUs are required for MegaMoE tests (got '${CARDS:-unknown}')" >&2
    exit 1
fi

CANN_VERSION="$(
    python3 - "${ROOT}/python/sgl_kernel_npu" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from build_tools.third_party import detect_cann_version

print(detect_cann_version())
PY
)"
PROFILE_PATH="${ROOT}/third_party/profiles/cann-${CANN_VERSION}/${PROFILE_NAME}.json"
if [[ ! -f "${PROFILE_PATH}" ]]; then
    echo "ERROR: missing MegaMoE ops-transformer profile for CANN ${CANN_VERSION}: ${PROFILE_PATH}" >&2
    echo "       Supported profiles exist for CANN 9.2.0 and 9.3.0." >&2
    exit 1
fi
EXPECTED_COMMIT="$(
    python3 - "${PROFILE_PATH}" <<'PY'
import json
import sys

print(json.load(open(sys.argv[1]))["commit"])
PY
)"
echo "Detected ${ARCH_LABEL}: arch_version=${ARCH_VERSION}, CANN=${CANN_VERSION}, NPUs=${CARDS}"
echo "MegaMoE profile=${PROFILE_NAME}, pinned commit=${EXPECTED_COMMIT}"

RESULTS="${MEGA_MOE_RESULTS_DIR:-${ROOT}/mega_moe_cann_ops_transformer_results}"
mkdir -p "${RESULTS}"
cd "${ROOT}"

if [[ "${SKIP_BUILD}" == "1" ]]; then
    echo "==> [2/5] Skip build (reuse installed sgl-kernel-npu wheel)"
else
    echo "==> [2/5] Compile MegaMoE provider and build minimal validation wheel (${ARCH_VERSION})"
    python3 setup.py \
        --arch-version "${ARCH_VERSION}" \
        --make-clean \
        --ops "${PACKAGING_ANCHOR}" \
        --third-party "${PROFILE_NAME}" \
        -j "$(nproc)" \
        --artifact wheel \
        2>&1 | tee "${RESULTS}/build.log"
    WHEEL="$(ls -t "${ROOT}"/output/sgl_kernel_npu-*.whl 2>/dev/null | head -n 1 || true)"
    if [[ -z "${WHEEL}" || ! -f "${WHEEL}" ]]; then
        echo "ERROR: build finished without producing an sgl_kernel_npu wheel in ${ROOT}/output" >&2
        exit 1
    fi
    echo "Installing ${WHEEL}"
    python3 -m pip install --force-reinstall --no-deps "${WHEEL}" 2>&1 | tee "${RESULTS}/install.log"
fi

echo "==> [3/5] Verify bundled MegaMoE provider resolves from the pinned bundle"
python3 - "${EXPECTED_COMMIT}" <<'PY'
import importlib
import json
import pathlib
import sys

expected = sys.argv[1]
import sgl_kernel_npu

package_root = pathlib.Path(sgl_kernel_npu.__file__).resolve().parent
manifest_path = package_root / "_build_manifest.json"
if not manifest_path.is_file():
    raise SystemExit(f"ERROR: installed wheel has no build manifest: {manifest_path}")
manifest = json.loads(manifest_path.read_text())
entries = {item.get("name"): item for item in manifest.get("third_party", [])}
entry = entries.get("sgl_ops_transformer_megamoe")
if entry is None:
    raise SystemExit(
        "ERROR: installed wheel was not built with the ops_transformer_megamoe profile; "
        "rebuild without --skip-build or pass a wheel built from this branch"
    )
commit = entry.get("commit")
if commit != expected:
    raise SystemExit(
        f"ERROR: bundled MegaMoE provider commit {commit!r} != pinned profile commit {expected!r}"
    )
bundle_root = package_root / "_third_party" / "sgl_ops_transformer_megamoe"
pybind_classes = {
    "csrc/mc2/comm_context.cpp": (
        'py::class_<CommContextManager>(m, "CommContextManager", pybind11::module_local())',
    ),
    "csrc/mc2/comm_channel_builder_manager.cpp": (
        'py::class_<CommChannelBuilderManager>(m, "CommChannelBuilderManager", pybind11::module_local())',
    ),
    "csrc/mc2/elastic_buffer.cpp": (
        'pybind11::class_<OpApi::HostPinnedCounter>(m, "HostPinnedCounter", pybind11::module_local())',
        'pybind11::class_<Mc2Api::ElasticBuffer>(m, "ElasticBuffer", pybind11::module_local())',
    ),
}
for relative, needles in pybind_classes.items():
    path = bundle_root / relative
    if not path.is_file():
        raise SystemExit(f"ERROR: installed wheel is missing bundled provider source: {path}")
    text = path.read_text()
    for needle in needles:
        if needle not in text:
            raise SystemExit(
                f"ERROR: installed wheel lacks pybind11 isolation in {path}; "
                "the system cann_ops_transformer provider would collide with the "
                "bundled one. Rebuild without --skip-build."
            )
builder_path = bundle_root / "op_builder" / "builder.py"
builder_text = builder_path.read_text() if builder_path.is_file() else ""
if "sgl_ops_transformer_megamoe_" not in builder_text:
    raise SystemExit(
        f"ERROR: installed wheel lacks JIT extension isolation in {builder_path}; "
        "rebuild without --skip-build."
    )
if not (bundle_root / "ops" / "mc2" / "sgl_mega_moe" / "__init__.py").is_file():
    raise SystemExit(
        "ERROR: installed wheel still contains the non-isolated MegaMoE provider; "
        "the system cann_ops_transformer MegaMoE would share its ACLNN symbols and "
        "OPP type. Rebuild without --skip-build."
    )
module = importlib.import_module("sgl_kernel_npu.operators.moe.mega_moe")
mega_moe_fn, get_buffer_fn = module._load_backend()
for name, fn in (("mega_moe", mega_moe_fn), ("get_symm_buffer_for_mega_moe", get_buffer_fn)):
    origin = getattr(fn, "__module__", "")
    if "sgl_ops_transformer_megamoe" not in origin:
        raise SystemExit(
            f"ERROR: {name} resolved to {origin!r}, not the bundled sgl_ops_transformer_megamoe provider"
        )
print(f"bundled MegaMoE provider OK: commit={commit}")
print(f"  mega_moe -> {mega_moe_fn.__module__}")
print(f"  get_symm_buffer_for_mega_moe -> {get_buffer_fn.__module__}")
PY

echo "==> [4/5] Prepare provider reference for quantized interface tests"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
if python3 -c 'from cann_ops_transformer.ops import mega_moe, get_symm_buffer_for_mega_moe' 2>/dev/null; then
    echo "Using installed top-level cann_ops_transformer provider as reference"
elif [[ "${MEGA_MOE_REFERENCE_SHIM:-1}" == "1" ]]; then
    SHIM_DIR="${RESULTS}/reference_shim"
    mkdir -p "${SHIM_DIR}/cann_ops_transformer/ops"
    : > "${SHIM_DIR}/cann_ops_transformer/__init__.py"
    cat > "${SHIM_DIR}/cann_ops_transformer/ops/__init__.py" <<'PY'
from sgl_kernel_npu.operators.moe import (
    get_symm_buffer_for_mega_moe,
    mega_moe,
)

__all__ = ["get_symm_buffer_for_mega_moe", "mega_moe"]
PY
    export PYTHONPATH="${SHIM_DIR}:${PYTHONPATH}"
    echo "WARN: top-level cann_ops_transformer provider not found; using a temporary reference shim backed by the bundled provider."
    echo "      Independent accuracy tests (A3 BF16, A5 MXFP4) still run; install the reference provider for cross-version comparison."
else
    echo "WARN: top-level cann_ops_transformer provider not found; quantized interface comparison may fail."
fi

export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-4096}"
# Each test case launches a fresh torchrun/HCCL group on the same NPUs.
# The default fixed port 16666 is left bound between cases (EI0020); let the
# OS allocate an ephemeral HCCL socket port unless the caller set a range.
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-auto}"
export HCCL_HOST_SOCKET_PORT_RANGE="${HCCL_HOST_SOCKET_PORT_RANGE:-auto}"
export MOE_EXPERT_TOKEN_NUMS_TYPE=1

echo "==> [5/5] Run MegaMoE single-operator accuracy and performance tests (${ARCH_LABEL})"
set +e
python3 -m pytest -m extra_checks -v -s \
    tests/python/operators/moe/test_mega_moe.py \
    --enable-perf=true \
    2>&1 | tee "${RESULTS}/pytest.log"
PYTEST_RC=${PIPESTATUS[0]}
set -e

echo "==> Summary"
python3 - "${RESULTS}" <<'PY'
import sys
from pathlib import Path

results_dir = Path(sys.argv[1])
log_path = results_dir / "pytest.log"
if not log_path.is_file():
    raise SystemExit("ERROR: pytest log is missing")
text = log_path.read_text(errors="replace")
perf_lines = [line.strip() for line in text.splitlines() if "PERF " in line]
accuracy_lines = [
    line.strip()
    for line in text.splitlines()
    if ("relative_rms" in line or "PASS" in line) and "impl=" in line
]
summary = []
if accuracy_lines:
    summary.append("[ACC/INTERFACE]")
    summary.extend(f"  {line}" for line in accuracy_lines)
if perf_lines:
    summary.append("[PERF]")
    summary.extend(f"  {line}" for line in perf_lines[-20:])
if summary:
    (results_dir / "summary.txt").write_text("\n".join(summary) + "\n")
    print("\n".join(summary))
else:
    print("(no PERF/accuracy lines captured; see pytest.log)")
print(f"Logs: {results_dir}")
PY

if [[ "${PYTEST_RC}" -ne 0 ]]; then
    echo "FAIL: pytest exited with ${PYTEST_RC}; see ${RESULTS}/pytest.log" >&2
    exit "${PYTEST_RC}"
fi
echo "PASS: MegaMoE cann_ops_transformer build, accuracy, and performance validation succeeded."
