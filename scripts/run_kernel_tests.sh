#!/usr/bin/env bash
set -euo pipefail

export ACL_OP_SELECT_IMPL_MODE=high_precision

WORKSPACE="$(cd "${GITHUB_WORKSPACE:-$(dirname "${BASH_SOURCE[0]}")/..}" && pwd -P)"
TEST_ROOT="$WORKSPACE/tests/python"
TEST_GROUP="${1:-all}"

case "$TEST_GROUP" in
    speculative) TEST_DIRS=("$TEST_ROOT/operators/speculative") ;;
    matmul) TEST_DIRS=("$TEST_ROOT/operators/matmul") ;;
    mamba) TEST_DIRS=("$TEST_ROOT/operators/mamba") ;;
    moe) TEST_DIRS=("$TEST_ROOT/operators/moe") ;;
    embedding) TEST_DIRS=("$TEST_ROOT/operators/embedding") ;;
    engram) TEST_DIRS=("$TEST_ROOT/operators/engram") ;;
    data_move) TEST_DIRS=("$TEST_ROOT/operators/data_move") ;;
    activation) TEST_DIRS=("$TEST_ROOT/operators/activation") ;;
    diffusion)          TEST_DIRS=("$TEST_ROOT/operators/diffusion") ;;
    attention)          TEST_DIRS=("$TEST_ROOT/operators/attention") ;;
    batch_invariant)    TEST_DIRS=("$TEST_ROOT/operators/batch_invariant") ;;
    elementwise)        TEST_DIRS=("$TEST_ROOT/operators/elementwise") ;;
    examples)           TEST_DIRS=("$TEST_ROOT/operators/examples") ;;
    hyper_conn)         TEST_DIRS=("$TEST_ROOT/operators/hyper_conn") ;;
    indexer)            TEST_DIRS=("$TEST_ROOT/operators/indexer") ;;
    lora)               TEST_DIRS=("$TEST_ROOT/operators/lora") ;;
    mem_cache)          TEST_DIRS=("$TEST_ROOT/operators/mem_cache") ;;
    multimodal)         TEST_DIRS=("$TEST_ROOT/operators/multimodal") ;;
    norm)               TEST_DIRS=("$TEST_ROOT/operators/norm") ;;
    quant)              TEST_DIRS=("$TEST_ROOT/operators/quant") ;;
    rope)               TEST_DIRS=("$TEST_ROOT/operators/rope") ;;
    sample)             TEST_DIRS=("$TEST_ROOT/operators/sample") ;;
    sampler)            TEST_DIRS=("$TEST_ROOT/operators/sampler") ;;
    operator_framework) TEST_DIRS=("$TEST_ROOT/framework/operator_framework") ;;
    testing_framework)  TEST_DIRS=("$TEST_ROOT/framework/testing_framework") ;;
    all)                TEST_DIRS=("$TEST_ROOT/operators" "$TEST_ROOT/framework") ;;
    *)
        echo "Unknown test group: $TEST_GROUP" >&2
        exit 1
        ;;
esac

cd "$WORKSPACE"
export PYTHONPATH="$WORKSPACE${PYTHONPATH:+:$PYTHONPATH}"

TESTS=()
PASSED=()
FAILED=()

# Optional quarantine list: one "CANN|HARDWARE|relative/path.py" entry per line.
# A test file is skipped only when both CANN_VERSION and NPU_HARDWARE match the
# current job, so the same file keeps running on unaffected CANN/hardware combos.
should_skip() {
    local relative_path="$1" entry
    [[ -n "${KERNEL_TEST_SKIP:-}" ]] || return 1
    while IFS= read -r entry; do
        entry="${entry%%#*}"
        entry="${entry#"${entry%%[![:space:]]*}"}"
        entry="${entry%"${entry##*[![:space:]]}"}"
        [[ -n "$entry" ]] || continue
        if [[ "$entry" == "${CANN_VERSION:-}|${NPU_HARDWARE:-}|${relative_path}" ]]; then
            return 0
        fi
    done <<< "${KERNEL_TEST_SKIP}"
    return 1
}

discover_tests() {
    local discovered test_file relative_path
    discovered=$(find "$@" -type f -name 'test_*.py' | LC_ALL=C sort) || return 1

    while IFS= read -r test_file; do
        [[ -n "$test_file" ]] || continue
        relative_path="${test_file#"$WORKSPACE"/}"
        # build_framework holds CPU-only packaging/publish unit tests, covered by
        # pr-test-build-framework.yml. Under the NPU daily run they inherit
        # tests/python/framework/conftest.py, whose session fixture imports the
        # installed sgl_kernel_npu wheel, so a module under test that mutates
        # sys.path at import time breaks the whole daily job (#1341).
        if [[ "$relative_path" == tests/python/framework/build_framework/* ]]; then
            echo "[daily scope] Skipping $relative_path (CPU packaging tests run in pr-test-build-framework)"
            continue
        fi
        if should_skip "$relative_path"; then
            echo "[quarantine] Skipping $relative_path (CANN ${CANN_VERSION:-} ${NPU_HARDWARE:-})"
            continue
        fi
        if [[ "${NPU_HARDWARE:-}" == 950 &&
            "$relative_path" == tests/python/operators/sample/test_markov_sample_step_triton.py ]]; then
            echo "[NPU_HARDWARE=950] Temporarily skipping $relative_path due to Philox mismatches"
            continue
        fi
        TESTS+=("$relative_path")
    done <<< "$discovered"
}

run_test() {
    local test_file="$1"
    local exit_code=0

    echo "=========================================="
    echo "Running: $test_file"
    echo "=========================================="

    python3 -m pytest "$test_file" -q -x --enable-perf=false || exit_code=$?

    if [[ "$exit_code" -eq 0 ]]; then
        PASSED+=("$test_file")
        echo "PASSED: $test_file"
    else
        FAILED+=("$test_file")
        echo "FAILED: $test_file (exit code: $exit_code)"
    fi
    echo
}

discover_tests "${TEST_DIRS[@]}"

if [[ "${#TESTS[@]}" -eq 0 ]]; then
    echo "No test files found in group: $TEST_GROUP" >&2
    exit 1
fi

echo "Running test group: $TEST_GROUP (${#TESTS[@]} test files)"
for test_file in "${TESTS[@]}"; do
    run_test "$test_file"
done

echo "=========================================="
echo "Test Summary"
echo "=========================================="
echo "Total:  ${#TESTS[@]}"
echo "Passed: ${#PASSED[@]}"
echo "Failed: ${#FAILED[@]}"

if [[ "${#FAILED[@]}" -gt 0 ]]; then
    echo "Failed test files:"
    printf '  - %s\n' "${FAILED[@]}"
    exit 1
fi
