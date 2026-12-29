#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
H=${ASCEND_HOME_PATH:?source the CANN set_env.sh first}
group=${IQ8_GROUP:-32}
case "$group" in
    8|16|32|64|128) ;;
    *) echo "IQ8_GROUP must be one of 8, 16, 32, 64, 128" >&2; exit 2 ;;
esac
echo "Building IQ8_GROUP=$group"
mkdir -p build
bisheng -std=c++17 -O3 -DIQ8_GROUP="$group" --npu-arch=dav-3510 -fPIC -I"$H/include" -I"$H/asc/include" \
    -c indexer_quant_cache_fp8.asc -o build/indexer_quant_cache_fp8.o
bisheng -shared -o build/libindexer_quant_cache_fp8.so build/indexer_quant_cache_fp8.o \
    -L"$H/lib64" -lascendcl -lruntime
nm -D --defined-only build/libindexer_quant_cache_fp8.so | grep ' T launch_iq8$'
