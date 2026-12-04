#!/bin/bash
# Full-test case runner for DeepEP CI (2026Q4).
# Source this file, then call run_case / run_expect_fail / run_case_known, then finish_cases.
# Each case runs under timeout and records a verdict; a failure does not abort the remaining cases.

RESULT_FILE="${RESULT_FILE:-/tmp/deepep_fulltest_results.txt}"
CASE_TIMEOUT="${CASE_TIMEOUT:-1800}"
CASE_LOG_DIR="${CASE_LOG_DIR:-/tmp/deepep_case_logs}"
mkdir -p "${CASE_LOG_DIR}"
: > "${RESULT_FILE}"

run_case() {
  local name="$1"; shift
  echo "===== CASE: ${name} ====="
  local rc=0
  if timeout "${CASE_TIMEOUT}" "$@" > "${CASE_LOG_DIR}/${name}.log" 2>&1; then
    rc=0
  else
    rc=$?
  fi
  cat "${CASE_LOG_DIR}/${name}.log"
  if [ "${rc}" -eq 0 ]; then
    echo "PASS  ${name}" >> "${RESULT_FILE}"
  else
    if [ "${rc}" -eq 124 ]; then
      echo "FAIL  ${name} (timeout/hang)" >> "${RESULT_FILE}"
    else
      echo "FAIL  ${name} (exit=${rc})" >> "${RESULT_FILE}"
    fi
    echo "::error title=${name}::$(tail -15 "${CASE_LOG_DIR}/${name}.log" | tr '\n' ' ' | cut -c1-1200)"
  fi
}

run_expect_fail() {
  local name="$1"; shift
  echo "===== CASE(expected reject): ${name} ====="
  local rc=0
  if timeout "${CASE_TIMEOUT}" "$@" > "${CASE_LOG_DIR}/${name}.log" 2>&1; then
    rc=0
  else
    rc=$?
  fi
  cat "${CASE_LOG_DIR}/${name}.log"
  if [ "${rc}" -eq 0 ]; then
    echo "FAIL  ${name} (unexpected success)" >> "${RESULT_FILE}"
  else
    if [ "${rc}" -eq 124 ]; then
      echo "FAIL  ${name} (timeout/hang)" >> "${RESULT_FILE}"
    else
      echo "PASS  ${name} (expectedly rejected, exit=${rc})" >> "${RESULT_FILE}"
    fi
  fi
}

# Known environment/baseline limitation: record the result but never fail the job.
run_case_known() {
  local name="$1"; shift
  echo "===== CASE(known-fail tracking): ${name} ====="
  if timeout "${CASE_TIMEOUT}" "$@"; then
    echo "PASS  ${name}" >> "${RESULT_FILE}"
  else
    local rc=$?
    if [ "${rc}" -eq 124 ]; then
      echo "KNOWN-FAIL  ${name} (timeout/hang)" >> "${RESULT_FILE}"
    else
      echo "KNOWN-FAIL  ${name} (exit=${rc})" >> "${RESULT_FILE}"
    fi
  fi
}

finish_cases() {
  local title="${1:-deepEP fulltest}"
  echo "===== SUMMARY: ${title} ====="
  cat "${RESULT_FILE}"
  local pass fail known
  pass=$(grep -c '^PASS' "${RESULT_FILE}" || true)
  fail=$(grep -c '^FAIL' "${RESULT_FILE}" || true)
  known=$(grep -c '^KNOWN-FAIL' "${RESULT_FILE}" || true)
  echo "::notice title=${title}::PASS=${pass} FAIL=${fail} KNOWN-FAIL=${known}"
  if [ "${fail}" -ne 0 ]; then
    echo "::error title=${title}::${fail} case(s) failed"
    exit 1
  fi
}
