#!/bin/bash
# Device validation of the native A3 MegaMoE kernel (run on the A3 host).
#
#   1. build a wheel that contains only mega_moe_a3 and install it
#   2. smoke-run one configuration through the worker, for fast feedback
#   3. run the pytest matrix, which compares every case against the provider
#
# Usage: scripts/mega_moe_a3/validate.sh [NPU_PER_NODE] [OUT_DIR]
#
# The tolerances and the case list live in the test file only; this script does
# not restate them. Results land in $OUT_DIR: the pytest CSV, the smoke-run JSON
# and every log.
set -euo pipefail
cd "$(dirname "$0")/../.."
NPROC="${1:-8}"
OUT_DIR="${2:-mega_moe_a3_results}"
mkdir -p "$OUT_DIR"

# Build a wheel that contains only mega_moe_a3. For an sglang deployment, add
# mega_moe_a3 to the operator list of the regular full build instead.
marker="$(mktemp)"
python setup.py --arch-version 2201 --ops mega_moe_a3 --without-third-party
wheel=$(find output -name 'sgl_kernel_npu-*.whl' -newer "$marker" | head -1)
rm -f "$marker"
if [ -z "$wheel" ]; then
  echo "no new wheel was produced in output/" >&2
  exit 1
fi
echo "installing $wheel"
pip install --force-reinstall --no-deps "$wheel"

# Smoke run: one decoded token on $NPROC ranks. A structural problem shows up
# here in seconds instead of after the full matrix.
echo "=== smoke: one token on ${NPROC} ranks"
HCCL_BUFFSIZE=512 torchrun --standalone --nnodes=1 --nproc-per-node="${NPROC}" \
  tests/python/operators/moe/mega_moe_a3_worker.py \
  --tokens 1 --iters 20 --label smoke-t1 \
  --rtol 1e-2 --atol-rms 5e-2 \
  --json-out "${OUT_DIR}/smoke_t1.json" \
  2>&1 | tee "${OUT_DIR}/smoke_t1.log" | tail -40

# Full matrix. Cases that need more ranks than this host has report as skips.
echo "=== matrix"
python -m pytest -m extra_checks -v -s -rs \
  tests/python/operators/moe/test_mega_moe_a3.py \
  --csv-path "${OUT_DIR}/summary.csv" \
  2>&1 | tee "${OUT_DIR}/pytest.log" | tail -120

echo
echo "Results in ${OUT_DIR}/: summary.csv, smoke_t1.json, pytest.log, smoke_t1.log"
echo "Please send back summary.csv, pytest.log and the smoke JSON/log files."
