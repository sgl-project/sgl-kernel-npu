#!/usr/bin/env bash
set -euo pipefail
out=${1:?Specify a new directory}
mkdir "$out"
flags=()
source=benchmark/experimental/dsk_cube.cce
case ${2:-} in
    --mini128|--mini256|--dma128|--dma256|--local128|--local256)
        source=benchmark/experimental/dsk_cube128.cce
        flags+=(-DDSK_DUAL -DDSK_BALANCE -DDSK_CHAIN -DDSK_STRIPE -DDSK_SINGLE
                -DDSK_DIRECT -DDSK_JOIN -DDSK_MINI -DDSK_ROWS=64)
        if [[ $2 == --local* ]]; then flags+=(-DDSK_LOCAL_RMS -DDSK_BATCH_DMA); fi
        if [[ $2 == --dma* ]]; then flags+=(-DDSK_BATCH_DMA); fi
        if [[ $2 == --mini128 || $2 == --dma128 || $2 == --local128 ]]; then
            flags+=(-DDSK_WIDE -DDSK_TINY -DDSK_DEEP)
        else
            flags+=(-DDSK_NARROW)
        fi
        ;;
    --zip128|--zip256|--zip384|--zip512|--zip640|--zip768|--zip896|--zip1024)
        source=benchmark/experimental/dsk_cube128.cce
        flags+=(-DDSK_DUAL -DDSK_BALANCE -DDSK_CHAIN -DDSK_STRIPE -DDSK_SINGLE
                -DDSK_DIRECT -DDSK_JOIN)
        case "$2" in
            --zip128) flags+=(-DDSK_SHORT -DDSK_TINY -DDSK_ROWS=64 -DDSK_DEEP) ;;
            --zip256) flags+=(-DDSK_SHORT -DDSK_NARROW -DDSK_ROWS=64) ;;
            --zip384) flags+=(-DDSK_SHORT -DDSK_NARROW -DDSK_ROWS=96) ;;
            --zip512) flags+=(-DDSK_WIDE -DDSK_NARROW -DDSK_ROWS=128) ;;
            *) flags+=(-DDSK_TALL "-DDSK_ROWS=$((${2#--zip} / 8))") ;;
        esac
        ;;
    --tall144|--tall160|--tall176|--tall192|--tall208|--tall224|--tall240|--tall256)
        source=benchmark/experimental/dsk_cube128.cce
        flags+=(-DDSK_DUAL -DDSK_BALANCE -DDSK_CHAIN -DDSK_STRIPE -DDSK_SINGLE
                -DDSK_JOIN -DDSK_TALL "-DDSK_ROWS=${2#--tall}")
        ;;
    --nz80|--nz96|--nz112|--nz128)
        source=benchmark/experimental/dsk_cube128.cce
        flags+=(-DDSK_DUAL -DDSK_BALANCE -DDSK_CHAIN -DDSK_WIDE -DDSK_STRIPE -DDSK_SINGLE
                -DDSK_NZ "-DDSK_ROWS=${2#--nz}")
        ;;
    --contig80|--contig96|--contig112|--contig128)
        source=benchmark/experimental/dsk_cube128.cce
        flags+=(-DDSK_DUAL -DDSK_BALANCE -DDSK_CHAIN -DDSK_WIDE -DDSK_STRIPE -DDSK_SINGLE
                -DDSK_CONTIG "-DDSK_ROWS=${2#--contig}")
        ;;
    --tile80|--tile96|--tile112|--mid)
        source=benchmark/experimental/dsk_cube128.cce
        flags+=(-DDSK_DUAL -DDSK_BALANCE -DDSK_CHAIN -DDSK_WIDE -DDSK_STRIPE -DDSK_SINGLE)
        if [[ $2 == --mid ]]; then
            flags+=(-DDSK_NARROW -DDSK_JOIN -DDSK_SHORT -DDSK_ROWS=96)
        else
            flags+=("-DDSK_ROWS=${2#--tile}")
        fi
        ;;
    --single|--single64|--joined|--short|--tiny)
        source=benchmark/experimental/dsk_cube128.cce
        flags+=(-DDSK_DUAL -DDSK_BALANCE -DDSK_CHAIN -DDSK_WIDE -DDSK_STRIPE -DDSK_SINGLE)
        if [[ $2 != --single ]]; then flags+=(-DDSK_NARROW); fi
        if [[ $2 == --joined || $2 == --short || $2 == --tiny ]]; then flags+=(-DDSK_JOIN); fi
        if [[ $2 == --short || $2 == --tiny ]]; then flags+=(-DDSK_SHORT -DDSK_ROWS=64); fi
        if [[ $2 == --tiny ]]; then flags+=(-DDSK_TINY); fi
        ;;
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
