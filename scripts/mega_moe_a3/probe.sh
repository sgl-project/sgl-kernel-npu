#!/bin/bash
# Locates a kernel hang with one build.
#
# Rung 5..4 narrow the vector entry path step by step:
#
#   5  entry only: LoadWindowTable + the first stage mark
#   6  + epoch counter write, no barrier
#   7  + SyncAll<true> only, epoch write skipped
#   8  + SyncAll<false> only: the same barrier with the cube cores joining
#   1  + epoch write and SyncAll<true>
#   2  + local counts and the counts-exchange handshake
#   3  + dispatch writes and the cross-rank row handshake
#   4  + rows ready, first GMM1 and the Matmul
#   0  full call; the waits are bounded, so a software spin returns with row 15
#
# Signals, in order of reliability:
#   * call_start=0  -> the run never reached the native call: startup and
#     init_process_group alone cost about a minute, so raise the timeout.
#   * "native op returned" without "native call done"  -> the host call finished,
#     the device is stuck. No "native op returned" means the host call itself blocks.
#   * how many ranks print "native call done": a rung that completes on one rank
#     but not the others cannot be an intra-rank barrier.
#   * row 15 of the stamp tensor loses values to same-cache-line write-backs, so
#     read "probe stages=" only as a hint.
#
# Usage: scripts/mega_moe_a3/probe.sh [NPROC] [TIMEOUT_SECONDS] [OUT_DIR]
#        STAGES="5" scripts/mega_moe_a3/probe.sh    # run selected rungs only
set -uo pipefail
cd "$(dirname "$0")/../.."
NPROC="${1:-4}"
TMO="${2:-200}"
OUT_DIR="${3:-mega_moe_a3_results}"
mkdir -p "$OUT_DIR"

cleanup() {
  pkill -f mega_moe_a3_worker.py >/dev/null 2>&1
  sleep 8
}

STAGES="${STAGES:-6 7 8 1 2 3 4 0}"
for stage in ${STAGES}; do
  cleanup
  log="${OUT_DIR}/probe_s${stage}.log"
  echo "=== stage ${stage}"
  HCCL_NPU_SOCKET_PORT_RANGE="50000-50100" \
  SGL_MEGA_MOE_A3_STAGE="${stage}" \
    timeout -s TERM -k 15 "${TMO}" \
    torchrun --standalone --nnodes=1 --nproc-per-node="${NPROC}" \
    tests/python/operators/moe/mega_moe_a3_worker.py \
    --tokens 1 --capacity 96 --iters 1 --warmup 0 --skip-provider \
    --timing --stage "${stage}" --label "probe-s${stage}" \
    >"${log}" 2>&1
  rc=$?
  started=$(grep -c "native call start" "${log}")
  returned=$(grep -c "native op returned" "${log}")
  done_ranks=$(grep -c "native call done" "${log}")
  probe_lines=$(grep -c "probe stages" "${log}")
  echo "stage ${stage}: exit=${rc} call_start=${started}/${NPROC} op_returned=${returned}/${NPROC} ranks_done=${done_ranks}/${NPROC} probe_lines=${probe_lines}/${NPROC}"
  if [ "${started}" = "0" ]; then
    # torchrun + init_process_group cost about a minute here; at 45 s this is all
    # a run shows, and it says nothing about the kernel.
    echo "  note: never reached the native call; raise TIMEOUT (startup alone is ~60 s)"
  elif [ "${returned}" = "0" ]; then
    echo "  note: the host side of the native call did not return"
  elif [ "${done_ranks}" != "${NPROC}" ]; then
    echo "  note: host call returned, the device side did not finish"
  fi
  grep -hE "probe stages" "${log}" | head -1
  if [ "${rc}" != "0" ] || [ "${done_ranks}" != "${NPROC}" ]; then
    echo "--- last 40 lines of ${log}"
    tail -n 40 "${log}"
  fi
  if [ "${stage}" = "5" ] && [ "${done_ranks}" != "${NPROC}" ]; then
    # The entry rung is the weakest one: if it does not complete, no later rung
    # can be interpreted, and each one costs another full startup.
    echo "entry rung did not complete; stopping the ladder here"
    break
  fi
done
cleanup
