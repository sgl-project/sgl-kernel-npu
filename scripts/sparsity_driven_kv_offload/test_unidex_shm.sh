#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
NPU_DEVICE_ID="${1:-${NPU_DEVICE_ID:-0}}"

export PYTHONPATH="${REPO_ROOT}/python/sgl_kernel_npu${PYTHONPATH:+:${PYTHONPATH}}"

cd "${REPO_ROOT}"

echo "[1/2] Running UniDex Copy unit tests on NPU ${NPU_DEVICE_ID}"

ASCEND_RT_VISIBLE_DEVICES="${NPU_DEVICE_ID}" \
  python3 -m pytest "${REPO_ROOT}/tests/python/operators/mem_cache/test_unidex_copy.py" -v

echo "[2/2] Running H2D/D2H benchmark smoke test"

python3 benchmark/sparsity_driven_kv_offload/bench_unidex_copy.py \
  --directions h2d d2h \
  --baselines unidex torch_index_copy \
  --device-id "${NPU_DEVICE_ID}" \
  --batch-size 1 \
  --topk 8 \
  --src-rows 32 \
  --dst-rows 8 \
  --dtype float16 \
  --head-num 1 \
  --head-dim 16 \
  --token-bytes 32 \
  --block-dim 8 \
  --hit-rates 0.0 0.5 1.0 \
  --warmup 1 \
  --perf-iters 5 \
  --accuracy-iters 2

echo "UniDex SHM tests passed."
