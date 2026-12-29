#!/usr/bin/env bash
set -euo pipefail
out=${1:?Specify a new directory}
mkdir "$out"
flags=()
source=benchmark/experimental/dsk_cube.cce
case ${2:-} in
    --narrow) source=benchmark/experimental/dsk_cube128.cce; flags+=(-DDSK_DUAL -DDSK_BALANCE -DDSK_CHAIN -DDSK_WIDE -DDSK_STRIPE -DDSK_NARROW) ;;
    --stripe) source=benchmark/experimental/dsk_cube128.cce; flags+=(-DDSK_DUAL -DDSK_BALANCE -DDSK_CHAIN -DDSK_WIDE -DDSK_STRIPE) ;;
    --wide) source=benchmark/experimental/dsk_cube128.cce; flags+=(-DDSK_DUAL -DDSK_BALANCE -DDSK_CHAIN -DDSK_WIDE) ;;
    --chain) source=benchmark/experimental/dsk_cube128.cce; flags+=(-DDSK_DUAL -DDSK_BALANCE -DDSK_CHAIN) ;;
    --balance) source=benchmark/experimental/dsk_cube128.cce; flags+=(-DDSK_DUAL -DDSK_BALANCE) ;;
    --dual96) source=benchmark/experimental/dsk_cube128.cce; flags+=(-DDSK_DUAL -DDSK_ROWS=96) ;;
    --dual64) source=benchmark/experimental/dsk_cube128.cce; flags+=(-DDSK_DUAL -DDSK_ROWS=64) ;;
    --dual) source=benchmark/experimental/dsk_cube128.cce; flags+=(-DDSK_DUAL) ;;
    --m128|--overlap|--pair)
        source=benchmark/experimental/dsk_cube128.cce
        if [[ $2 != --m128 ]]; then flags+=(-DDSK_OVERLAP); fi
        if [[ $2 == --pair ]]; then flags+=(-DDSK_PAIR); fi
        ;;
    --packed) flags+=(-DDSK_PACK_WEIGHT) ;;
    --reuse2) flags+=(-DDSK_REUSE=2) ;;
    --reuse4) flags+=(-DDSK_REUSE=4) ;;
    "") ;;
    *) exit 2 ;;
esac
bisheng "${flags[@]}" -std=c++17 --npu-arch=dav-3510 -O2 -Werror -fPIC -c \
    -I"$ASCEND_HOME_PATH/include" "$source" -o "$out/mix.o"
g++ -shared "$out/mix.o" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime -o "$out/mix.so"
