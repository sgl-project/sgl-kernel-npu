#!/usr/bin/env bash
# Build the migrated arch22 MegaMoE wheel on an Ascend A3/A2 host and validate
# accuracy and performance against the old cann_ops_transformer path.
#
# Usage:
#   bash scripts/mega_moe_arch22/validate.sh [num_cards] [--skip-build]
# Options:
#   --skip-build               reuse the already-installed sgl-kernel-npu wheel and only run tests
# Environment:
#   CANN_HOME                  CANN 9.2 install path (default: /usr/local/Ascend/cann-9.2.0 if present)
#   SGL_MEGA_MOE_MIN_SPEEDUP   minimum median speedup gate for perf cases (default: 0 = report only)
#   SGL_MEGA_MOE_ITERS         timed iterations per perf case (default: 50)
#   SGL_MEGA_MOE_FULL_WHEEL=1  keep default third-party profiles so the wheel can also run sglang e2e
#   SGL_MEGA_MOE_SKIP_BUILD=1  same as --skip-build
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

CARDS=""
SKIP_BUILD="${SGL_MEGA_MOE_SKIP_BUILD:-0}"
for arg in "$@"; do
    case "${arg}" in
        --skip-build)
            SKIP_BUILD=1
            ;;
        -h|--help)
            echo "Usage: bash $0 [num_cards] [--skip-build]"
            echo "  --skip-build  skip wheel rebuild/reinstall and run smoke + accuracy/perf tests directly"
            exit 0
            ;;
        *)
            if [[ -n "${CARDS}" ]]; then
                echo "ERROR: unexpected argument: ${arg}" >&2
                echo "Usage: bash $0 [num_cards] [--skip-build]" >&2
                exit 1
            fi
            CARDS="${arg}"
            ;;
    esac
done

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY || true

# Vendor set_env.sh scripts reference unset vars (e.g. ZSH_VERSION), so relax
# nounset while sourcing them.
set +u
export ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"
if [[ -f "${ASCEND_HOME_PATH}/set_env.sh" ]]; then
    # shellcheck disable=SC1091
    source "${ASCEND_HOME_PATH}/set_env.sh"
fi
CANN_HOME="${CANN_HOME:-/usr/local/Ascend/cann-9.2.0}"
if [[ -f "${CANN_HOME}/set_env.sh" ]]; then
    # shellcheck disable=SC1091
    source "${CANN_HOME}/set_env.sh"
fi
if [[ -f /usr/local/Ascend/nnal/atb/set_env.sh ]]; then
    # shellcheck disable=SC1091
    source /usr/local/Ascend/nnal/atb/set_env.sh || true
fi
set -u

if [[ -z "${CARDS}" ]]; then
    CARDS="$(python3 -c 'import torch, torch_npu; print(torch.npu.device_count())' 2>/dev/null || true)"
    if [[ ! "${CARDS}" =~ ^[0-9]+$ || "${CARDS}" -lt 1 ]]; then
        CARDS="$(npu-smi info -l 2>/dev/null | awk '/^Total Count/ {print $NF; exit}' || true)"
    fi
    CARDS="${CARDS:-8}"
fi
if [[ ! "${CARDS}" =~ ^[0-9]+$ ]]; then
    echo "ERROR: invalid card count: ${CARDS}" >&2
    exit 1
fi
if [[ "${CARDS}" -gt 16 ]]; then CARDS=16; fi
if [[ "${CARDS}" -lt 2 ]]; then
    echo "ERROR: at least 2 visible NPUs are required (got ${CARDS})" >&2
    exit 1
fi

python3 -c 'import cann_ops_transformer' 2>/dev/null || {
    echo "ERROR: cann_ops_transformer is required as the old-path baseline" >&2
    exit 1
}

export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-1200}"
export MOE_EXPERT_TOKEN_NUMS_TYPE=1
export SGL_MEGA_MOE_MIN_SPEEDUP="${SGL_MEGA_MOE_MIN_SPEEDUP:-0}"
export SGL_MEGA_MOE_ITERS="${SGL_MEGA_MOE_ITERS:-50}"

RESULTS="${ROOT}/mega_moe_arch22_results"
mkdir -p "${RESULTS}"
cd "${ROOT}"

if [[ "${SKIP_BUILD}" == "1" ]]; then
    python3 -c 'import sgl_kernel_npu, torch; assert hasattr(torch.ops.npu, "sgl_mega_moe"), "installed wheel lacks torch.ops.npu.sgl_mega_moe"' || {
        echo "ERROR: --skip-build requires an sgl-kernel-npu wheel built with mega_moe_arch22; run once without --skip-build." >&2
        exit 1
    }
    TOTAL_STEPS=2
else
    TOTAL_STEPS=4
    echo "==> [1/${TOTAL_STEPS}] Ensure Catlass submodule is initialized"
    if [[ ! -f third_party/catlass/include/catlass/catlass.hpp ]]; then
        git submodule update --init third_party/catlass || {
            echo "ERROR: failed to fetch third_party/catlass (need commit 70eda02b1271ff0e8c47db94469fae576feba97b)." >&2
            echo "       On an offline host, copy catlass into ${ROOT}/third_party/catlass and re-run." >&2
            exit 1
        }
    fi

    echo "==> [2/${TOTAL_STEPS}] Build sgl-kernel-npu wheel (arch 2201, mega_moe_arch22, cards=${CARDS})"
    TP_ARGS=(--without-third-party)
    if [[ "${SGL_MEGA_MOE_FULL_WHEEL:-0}" == "1" ]]; then
        TP_ARGS=()
    fi
    python3 setup.py --arch-version 2201 --make-clean --ops mega_moe_arch22 "${TP_ARGS[@]}" -j "$(nproc)" \
        2>&1 | tee "${RESULTS}/build.log"
    WHEEL="$(ls -t output/sgl_kernel_npu-*.whl | head -1)"
    python3 -m pip install --force-reinstall --no-deps "${WHEEL}"
fi

SMOKE_STEP=$(( TOTAL_STEPS - 1 ))
echo "==> [${SMOKE_STEP}/${TOTAL_STEPS}] Smoke test (GLM-5.3-Flash W8A8 decode shape, 1 token)"
SMOKE_CARDS=$(( CARDS < 4 ? CARDS : 4 ))
python3 -m torch.distributed.run --nnodes=1 --nproc-per-node="${SMOKE_CARDS}" \
    --rdzv-backend=c10d --rdzv-endpoint=127.0.0.1:0 \
    tests/python/operators/moe/mega_moe_arch22_worker.py \
    --tokens 1 --capacity 96 --hidden 4096 --intermediate 2048 \
    --num-experts 288 --topk 8 --quant-mode w8a8 \
    --timing --iters 10 \
    --output-json "${RESULTS}/smoke.json" \
    2>&1 | tee "${RESULTS}/smoke.log"

echo "==> [${TOTAL_STEPS}/${TOTAL_STEPS}] Full accuracy + performance matrix (EP up to ${CARDS})"
set +e
python3 -m pytest -m extra_checks -v -s \
    tests/python/operators/moe/test_mega_moe_arch22.py \
    2>&1 | tee "${RESULTS}/pytest.log"
PYTEST_RC=${PIPESTATUS[0]}
set -e

echo "==> Summary"
python3 - "${RESULTS}" <<'PY'
import csv, json, sys
from pathlib import Path

results_dir = Path(sys.argv[1])
log = (results_dir / "pytest.log").read_text(errors="replace")
lines = []
csv_rows = []
for line in log.splitlines():
    if "MEGA_MOE_ARCH22_RESULT " in line:
        data = json.loads(line.split("MEGA_MOE_ARCH22_RESULT ", 1)[1].strip())
        case = data["case"]
        old_perf = data.get("provider_perf", {})
        new_perf = data.get("ascendc_perf", {})
        acc = data.get("provider_vs_ascendc", {})
        csv_rows.append({
            "ep": data["world_size"],
            "tokens": case["tokens"],
            "capacity": case["capacity"],
            "hidden": case["hidden"],
            "intermediate": case["intermediate"],
            "quant_mode": case["quant_mode"],
            "activation": case["activation"],
            "uneven_bs": case["uneven_bs"],
            "compact_index": data["compact_index_eligible"],
            "provider_median_us": round(old_perf.get("median_us", 0.0), 3),
            "ascendc_median_us": round(new_perf.get("median_us", 0.0), 3),
            "speedup_median": round(data.get("speedup_median", 0.0), 4),
            "rel_rms": round(acc.get("rel_rms", 0.0), 6),
            "max_abs": round(acc.get("max_abs", 0.0), 6),
        })
    if line.startswith(("[PERF]", "[PERF uneven-bs]", "[ACC]")):
        print(" ", line)
        lines.append(line)

(results_dir / "summary.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
if csv_rows:
    with (results_dir / "summary.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"Wrote {len(csv_rows)} case results to {results_dir / 'summary.csv'}")
PY

if [[ "${PYTEST_RC}" -ne 0 ]]; then
    echo "FAIL: pytest exited with ${PYTEST_RC}; see ${RESULTS}/pytest.log" >&2
    exit "${PYTEST_RC}"
fi
echo "PASS: all accuracy and performance cases passed. Results in ${RESULTS}"
