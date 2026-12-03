#!/bin/bash
# Driver for test_sgl_log scenarios. Each logging config needs a fresh process
# because the config is parsed lazily once per process.
set -u
cd "$(dirname "$0")"
PASS=0; FAIL=0
ok(){ echo "PASS: $1"; PASS=$((PASS+1)); }
bad(){ echo "FAIL: $1"; FAIL=$((FAIL+1)); }

DIR="$(cd "$(dirname "$0")" && pwd)"
if [ -d "$DIR/../../csrc/utils" ]; then INC="$DIR/../../csrc/utils"; else INC="$DIR/../sgl-kernel-npu/csrc/utils"; fi
g++ -std=c++17 -I"$INC" -o test_sgl_log test_sgl_log.cpp || { echo "COMPILE FAIL"; exit 2; }
echo "COMPILE_OK"

rm -f *.log *.log.[0-9]* err*.txt

# 1. default level = WARN: DEBUG/INFO dropped from stderr
./test_sgl_log default_level 2>err1.txt >/dev/null
n=$(grep -c "warn passes" err1.txt); d=$(grep -c "should be dropped" err1.txt)
[ "$n" = "1" ] && [ "$d" = "0" ] && ok "default level drops INFO/DEBUG, keeps WARN" || bad "default level (warn=$n, dropped=$d)"

# 1b. runtime set_level: INFO dropped at default WARN, passes after set_level(INFO)
./test_sgl_log runtime_set_level 2>err1b.txt >/dev/null
b=$(grep -c "before set-level should be dropped" err1b.txt)
a=$(grep -c "after set-level passes" err1b.txt)
[ "$b" = "0" ] && [ "$a" = "1" ] && ok "runtime set_level(INFO) reconfigures filtering" || bad "runtime set_level (before=$b after=$a)"

# 2. DEBUG level: all four levels present with level tags
SGL_KERNEL_NPU_LOG_LEVEL=DEBUG ./test_sgl_log level_filter 2>err2.txt >/dev/null
for t in ERROR WARN INFO DEBUG; do grep -q "$t .*-message" err2.txt || bad "level tag $t missing"; done
grep -q "\[test_sgl_log.cpp:" err2.txt && ok "level filter + source tags" || bad "source tag missing"

# 3. console off: stderr empty
SGL_KERNEL_NPU_LOG_LEVEL=ERROR SGL_KERNEL_NPU_LOG_TO_CONSOLE=0 ./test_sgl_log console_off 2>err3.txt >/dev/null
[ ! -s err3.txt ] && ok "console off keeps stderr empty" || bad "console_off wrote stderr"

# 4. file output: both levels land in file, console suppressed
SGL_KERNEL_NPU_LOG_LEVEL=DEBUG SGL_KERNEL_NPU_LOG_FILE=f.log SGL_KERNEL_NPU_LOG_TO_CONSOLE=0 ./test_sgl_log file_output >/dev/null 2>&1
c=$(grep -c "to-file" f.log 2>/dev/null); [ "$c" = "2" ] && ok "file output contains both records" || bad "file output ($c/2)"

# 5. rotation: 1MiB cap, 3 files kept
SGL_KERNEL_NPU_LOG_LEVEL=DEBUG SGL_KERNEL_NPU_LOG_FILE=r.log SGL_KERNEL_NPU_LOG_MAX_SIZE_MB=1 SGL_KERNEL_NPU_LOG_MAX_FILES=3 SGL_KERNEL_NPU_LOG_TO_CONSOLE=0 ./test_sgl_log rotation >/dev/null 2>&1
segs=$(ls r.log* 2>/dev/null | wc -l); oversz=$(ls -l r.log* 2>/dev/null | awk '$5>1100000{c++}END{print c+0}')
[ "$segs" -ge 3 ] && [ "$segs" -le 4 ] && [ "$oversz" = "0" ] && ok "rotation keeps <=4 segments within ~1MiB each" || bad "rotation (segs=$segs, oversz=$oversz)"

# 6. threads: 4x5000 records, no losses
SGL_KERNEL_NPU_LOG_FILE=t.log SGL_KERNEL_NPU_LOG_MAX_SIZE_MB=4096 ./test_sgl_log threads >/dev/null 2>&1
c=$(grep -c "thread line" t.log); [ "$c" = "20000" ] && ok "4-thread writes keep all 20000 records" || bad "threads ($c/20000)"

# 7. processes: 4 children x 2000 on the same file
for i in 1 2 3 4; do SGL_KERNEL_NPU_LOG_FILE=p.log SGL_KERNEL_NPU_LOG_MAX_SIZE_MB=4096 ./test_sgl_log processes >/dev/null 2>&1 & done
wait
c=$(grep -c "proc line" p.log); [ "$c" = "8000" ] && ok "4 processes keep all 8000 records" || bad "processes ($c/8000)"

# 8. lazy argument evaluation
out=$(./test_sgl_log lazy_args 2>/dev/null); echo "$out" | grep -q "FAIL" && bad "lazy args" || ok "lazy argument evaluation"

echo "SUMMARY pass=$PASS fail=$FAIL"
[ "$FAIL" = "0" ]
