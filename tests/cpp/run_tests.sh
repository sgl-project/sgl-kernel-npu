#!/bin/bash
# Driver for test_sgl_log scenarios. Each logging config needs a fresh process
# because the config is parsed lazily once per process. The whole run executes
# in a private temporary directory (no *.log / err*.txt churn in the source
# tree) and inherited SGL_KERNEL_NPU_LOG_* settings are cleared first so the
# caller's environment cannot skew a case.
set -u
# Resolve the script directory BEFORE changing the working directory, so a
# relative invocation (bash tests/cpp/run_tests.sh) still resolves $0.
DIR="$(cd "$(dirname "$0")" && pwd)"

# Case isolation: drop any log configuration inherited from the caller; each
# case below sets exactly what it needs.
unset SGL_KERNEL_NPU_LOG_LEVEL SGL_KERNEL_NPU_LOG_FILE SGL_KERNEL_NPU_LOG_TO_CONSOLE
unset SGL_KERNEL_NPU_LOG_MAX_SIZE_MB SGL_KERNEL_NPU_LOG_MAX_FILES

TMP="$(mktemp -d "${TMPDIR:-/tmp}/sgl_log_tests.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT
cd "$TMP"

if [ -d "$DIR/../../csrc/utils" ]; then INC="$DIR/../../csrc/utils"; else INC="$DIR/../sgl-kernel-npu/csrc/utils"; fi
g++ -std=c++17 -I"$INC" -o "$TMP/test_sgl_log" "$DIR/test_sgl_log.cpp" || { echo "COMPILE FAIL"; exit 2; }
echo "COMPILE_OK"

PASS=0; FAIL=0
ok(){ echo "PASS: $1"; PASS=$((PASS+1)); }
bad(){ echo "FAIL: $1"; FAIL=$((FAIL+1)); }

# Helper: count log segment files (the sidecar .lock file is not a segment).
segs_of(){ ls "$1"* 2>/dev/null | grep -v '\.lock$' | wc -l; }

# 1. default level = WARN: DEBUG/INFO dropped from stderr
./test_sgl_log default_level 2>err1.txt >/dev/null || bad "default_level exit code"
n=$(grep -c "warn passes" err1.txt); d=$(grep -c "should be dropped" err1.txt)
[ "$n" = "1" ] && [ "$d" = "0" ] && ok "default level drops INFO/DEBUG, keeps WARN" || bad "default level (warn=$n, dropped=$d)"

# 1b. runtime set_level: INFO dropped at default WARN, passes after set_level(INFO)
./test_sgl_log runtime_set_level 2>err1b.txt >/dev/null || bad "runtime_set_level exit code"
b=$(grep -c "before set-level should be dropped" err1b.txt)
a=$(grep -c "after set-level passes" err1b.txt)
[ "$b" = "0" ] && [ "$a" = "1" ] && ok "runtime set_level(INFO) reconfigures filtering" || bad "runtime set_level (before=$b after=$a)"

# 2. DEBUG level: all four levels present with level tags
SGL_KERNEL_NPU_LOG_LEVEL=DEBUG ./test_sgl_log level_filter 2>err2.txt >/dev/null || bad "level_filter exit code"
for t in ERROR WARN INFO DEBUG; do grep -q "$t .*-message" err2.txt || bad "level tag $t missing"; done
grep -q "\[test_sgl_log.cpp:" err2.txt && ok "level filter + source tags" || bad "source tag missing"

# 3. console off: stderr empty
SGL_KERNEL_NPU_LOG_LEVEL=ERROR SGL_KERNEL_NPU_LOG_TO_CONSOLE=0 ./test_sgl_log console_off 2>err3.txt >/dev/null || bad "console_off exit code"
[ ! -s err3.txt ] && ok "console off keeps stderr empty" || bad "console_off wrote stderr"

# 4. file output: both levels land in file, console suppressed
SGL_KERNEL_NPU_LOG_LEVEL=DEBUG SGL_KERNEL_NPU_LOG_FILE=f.log SGL_KERNEL_NPU_LOG_TO_CONSOLE=0 ./test_sgl_log file_output >/dev/null 2>&1 || bad "file_output exit code"
c=$(grep -c "to-file" f.log 2>/dev/null); [ "$c" = "2" ] && ok "file output contains both records" || bad "file output ($c/2)"

# 5. rotation: 1MiB cap, active file plus 3 rotated segments
SGL_KERNEL_NPU_LOG_LEVEL=DEBUG SGL_KERNEL_NPU_LOG_FILE=r.log SGL_KERNEL_NPU_LOG_MAX_SIZE_MB=1 SGL_KERNEL_NPU_LOG_MAX_FILES=3 SGL_KERNEL_NPU_LOG_TO_CONSOLE=0 ./test_sgl_log rotation >/dev/null 2>&1 || bad "rotation exit code"
segs=$(segs_of r.log); oversz=$(ls -l r.log* 2>/dev/null | grep -v '\.lock$' | awk '$5>1100000{c++}END{print c+0}')
[ "$segs" -ge 3 ] && [ "$segs" -le 4 ] && [ "$oversz" = "0" ] && ok "rotation keeps <=4 segments within ~1MiB each" || bad "rotation (segs=$segs, oversz=$oversz)"

# 6. threads: 4x5000 records, no losses
SGL_KERNEL_NPU_LOG_FILE=t.log SGL_KERNEL_NPU_LOG_MAX_SIZE_MB=4096 ./test_sgl_log threads >/dev/null 2>&1 || bad "threads exit code"
c=$(grep -c "thread line" t.log); [ "$c" = "20000" ] && ok "4-thread writes keep all 20000 records" || bad "threads ($c/20000)"

# 7. processes: 4 children x 2000 on the same file
for i in 1 2 3 4; do SGL_KERNEL_NPU_LOG_FILE=p.log SGL_KERNEL_NPU_LOG_MAX_SIZE_MB=4096 ./test_sgl_log processes >/dev/null 2>&1 & done
wait
c=$(grep -c "proc line" p.log); [ "$c" = "8000" ] && ok "4 processes keep all 8000 records" || bad "processes ($c/8000)"

# 8. lazy argument evaluation
out=$(./test_sgl_log lazy_args 2>/dev/null); rc=$?
if echo "$out" | grep -q "FAIL"; then
  bad "lazy args (FAIL in output)"
elif [ "$rc" = "0" ]; then
  ok "lazy argument evaluation"
else
  bad "lazy args exit code ($rc)"
fi

# 9. concurrent processes with rotation (multi-rank): 4 children x 20000
#    records (about 5 MB total) at a 1 MiB threshold forces several rotations
#    while all children keep writing. The oldest segments are rotated away by
#    design, so the record count is asserted with a sane lower bound (a broken
#    cross-process rotation loses whole segments to races); segment count stays
#    bounded and no segment may exceed the threshold by more than a few
#    concurrently appended records.
rm -f m.log m.log.[0-9]* m.log.lock
for i in 1 2 3 4; do SGL_KERNEL_NPU_LOG_FILE=m.log SGL_KERNEL_NPU_LOG_MAX_SIZE_MB=1 SGL_KERNEL_NPU_LOG_MAX_FILES=3 SGL_KERNEL_NPU_LOG_TO_CONSOLE=0 ./test_sgl_log processes_rot >/dev/null 2>&1 & done
wait
c=$(grep -h -c "proc line" m.log* 2>/dev/null | awk '{s+=$1}END{print s+0}')
segs=$(segs_of m.log)
oversz=$(ls -l m.log* 2>/dev/null | grep -v '\.lock$' | awk '$5>1100000{c++}END{print c+0}')
[ "$c" -ge 45000 ] && [ "$segs" -ge 3 ] && [ "$segs" -le 4 ] && [ "$oversz" = "0" ] && ok "multi-rank rotation survives concurrent rotations (>=45000/80000 kept in 3-4 segments)" || bad "multi-rank rotation (records=$c, segs=$segs, oversz=$oversz)"

# 10. oversized numeric settings are clamped, not overflowed
SGL_KERNEL_NPU_LOG_LEVEL=DEBUG SGL_KERNEL_NPU_LOG_FILE=o.log SGL_KERNEL_NPU_LOG_MAX_SIZE_MB=99999999999999 SGL_KERNEL_NPU_LOG_MAX_FILES=99999999999 SGL_KERNEL_NPU_LOG_TO_CONSOLE=0 ./test_sgl_log file_output >/dev/null 2>&1 || bad "clamp exit code"
c=$(grep -c "to-file" o.log 2>/dev/null); [ "$c" = "2" ] && ok "oversized MAX_SIZE_MB / MAX_FILES are clamped and logging works" || bad "clamp ($c/2)"

# 11. exact-limit interleave: a foreign append between our records must
#     trigger rotation at the real size, not slip past on a stale counter
SGL_KERNEL_NPU_LOG_LEVEL=ERROR SGL_KERNEL_NPU_LOG_FILE=i.log SGL_KERNEL_NPU_LOG_MAX_SIZE_MB=1 SGL_KERNEL_NPU_LOG_TO_CONSOLE=0 ./test_sgl_log interleaved >inter1.txt 2>&1 || bad "interleaved exit code"
segs=$(segs_of i.log)
[ "$segs" -ge 2 ] && grep -q "^ok:" inter1.txt && ! grep -q "^FAIL:" inter1.txt && ok "foreign append rotates at the real size limit" || bad "interleaved (segs=$segs; $(grep -c '^FAIL:' inter1.txt) failed checks)"

echo "SUMMARY pass=$PASS fail=$FAIL"
[ "$FAIL" = "0" ]
