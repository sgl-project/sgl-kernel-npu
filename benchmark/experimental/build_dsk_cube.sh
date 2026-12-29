#!/usr/bin/env bash
set -euo pipefail
out=${1:?Specify a new directory}
mkdir "$out"
flags=()
if [[ ${2:-} == --packed ]]; then flags+=(-DDSK_PACK_WEIGHT); fi
bisheng "${flags[@]}" -std=c++17 --npu-arch=dav-3510 -O2 -Werror -fPIC -c \
    -I"$ASCEND_HOME_PATH/include" benchmark/experimental/dsk_cube.cce -o "$out/mix.o"
g++ -shared "$out/mix.o" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime -o "$out/mix.so"
