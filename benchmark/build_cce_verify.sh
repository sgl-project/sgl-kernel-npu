#!/usr/bin/env bash
# Standalone microbench build. Run from repo root after sourcing CANN.
# Pass a fresh output directory. Never replace the installed wheel's library.
set -euo pipefail
: "${ASCEND_HOME_PATH:?Source CANN set_env.sh first}"
out=${1:?Supply a new output directory}
mkdir "$out"
cp -R python/sgl_kernel_npu/sgl_kernel_npu "$out/"
lib="$out/sgl_kernel_npu/lib"
mkdir -p "$lib"
torch=$(python -c 'import importlib.util as u; print(next(iter(u.find_spec("torch").submodule_search_locations)))')
npu=$(python -c 'import importlib.util as u; print(next(iter(u.find_spec("torch_npu").submodule_search_locations)))')
abi=$(python -c 'import torch; print(int(torch.compiled_with_cxx11_abi()))')
objects=()
arch=${ARCH:-3510}
flags=()
suffix=
case "$arch" in
    3510)
        ops=(kda_target_verify fused_kda mhc_post dsk_compressor)
        if [[ ${KDA_PACKED_R4:-0} == 1 ]]; then
            if [[ ${KDA_NARROW_R4:-0} == 1 ]]; then
                echo "Use per-slot flags with KDA_PACKED_R4, not global KDA_NARROW_R4" >&2
                exit 2
            fi
            flags+=(-DSGL_KDA_PACKED_R4)
            KDA_LANE_R4=1
        fi
        if [[ ${KDA_NARROW_R4:-0} == 1 ]]; then
            flags+=(-DSGL_KDA_NARROW_R4)
            KDA_LANE_R4=1
        fi
        if [[ ${KDA_LANE_R4:-0} == 1 ]]; then
            flags+=(-DSGL_KDA_LANE_R4)
            KDA_PHASE_R4=1
        fi
        if [[ ${KDA_PHASE_R4:-0} == 1 ]]; then
            flags+=(-DSGL_KDA_RESIDUAL -DSGL_KDA_FAST_R4 -DSGL_KDA_PHASE_R4)
            KDA_RESIDUAL=1
        elif [[ ${KDA_RESIDUAL:-0} == 1 ]]; then
            flags+=(-DSGL_KDA_RESIDUAL)
            if [[ ${KDA_FAST_R4:-0} == 1 ]]; then flags+=(-DSGL_KDA_FAST_R4); fi
        elif [[ ${KDA_FAST_R4:-0} == 1 ]]; then
            echo "KDA_FAST_R4 requires KDA_RESIDUAL=1" >&2
            exit 2
        fi
        ;;
    2201)
        ops=(mhc_post)
        suffix=_arch22
        flags+=(--cce-auto-sync=on -Dg_tilingKey=sgl_cce_tk_cce_mhc_post_default)
        for root in "$ASCEND_HOME_PATH"/*-linux; do
            for sub in ascendc/include/basic_api/{interface,impl,inner_interface} \
                       ascendc/include/highlevel_api tikcpp/tikcfw{,/interface,/impl}; do
                if [[ -d $root/$sub ]]; then flags+=(-isystem "$root/$sub"); fi
            done
        done
        ;;
    *) echo "Unsupported architecture $arch" >&2; exit 1 ;;
esac
for op in "${ops[@]}"; do
    dir=csrc/cce/$op
    bisheng -std=c++17 --npu-arch="dav-$arch" "${flags[@]}" -O2 -Werror -fPIC -c \
        -I"$ASCEND_HOME_PATH/include" "$dir/op_kernel/$op$suffix.cce" -o "$out/$op.o"
    extra=()
    if [[ $arch == 3510 && ${KDA_RESIDUAL:-0} == 1 ]]; then extra+=(-DSGL_KDA_RESIDUAL); fi
    if [[ $arch == 3510 && $op == fused_kda && ${KDA_PACKED_R4:-0} == 1 ]]; then
        extra+=(-DSGL_KDA_PACKED_R4)
    fi
    g++ "${extra[@]}" -std=c++17 -O2 -fPIC -c "-DSGL_CPP_CCE_${op^^}" "-D_GLIBCXX_USE_CXX11_ABI=$abi" \
        -I"$torch/include" -I"$torch/include/torch/csrc/api/include" \
        -I"$npu/include" -I"$ASCEND_HOME_PATH/include" \
        "$dir/torch_adapter.cpp" -o "$out/${op}_adapter.o"
    objects+=("$out/$op.o" "$out/${op}_adapter.o")
done
g++ -shared "${objects[@]}" -L"$torch/lib" -L"$npu/lib" -L"$ASCEND_HOME_PATH/lib64" \
    -ltorch_cpu -ltorch_npu -lc10 -lascendcl -lruntime -o "$lib/libsgl_kernel_npu.so"
