#!/bin/bash
# Device validation of the native A3 MegaMoE kernel (run on the A3 host).
#
#   1. build a wheel that contains only mega_moe_a3 and install it
#   2. run the correctness / latency worker for a set of shapes
#   3. collect the JSON summaries in $OUT_DIR
#
# Usage: scripts/mega_moe_a3/validate.sh [NPU_PER_NODE] [OUT_DIR]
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

run() {
  local name="$1"; shift
  echo "=== ${name}"
  torchrun --standalone --nnodes=1 --nproc-per-node="${NPROC}" \
    tests/python/operators/moe/mega_moe_a3_worker.py --json-out "${OUT_DIR}/${name}.json" "$@" \
    2>&1 | tee "${OUT_DIR}/${name}.log" | tail -60
}

run glm53_flash_decode_t1 --tokens 1  --iters 50
run glm53_flash_decode_t6 --tokens 6  --iters 50 --timing
run glm53_flash_decode_t32 --tokens 32 --iters 50
run glm53_flash_decode_t96 --tokens 96 --iters 50
run glm53_flash_skew_t96 --tokens 96 --skew 0.9 --iters 50
run swiglustep --tokens 6 --activation swiglustep --clamp 7.0 --iters 10
run shape_h512_i512 --hidden 512 --inter 512 --topk 2 --num-experts $((8 * NPROC)) --tokens 5 --capacity 16 --iters 10

echo
echo "Summaries written to ${OUT_DIR}/. Please send back the *.json and *.log files."
