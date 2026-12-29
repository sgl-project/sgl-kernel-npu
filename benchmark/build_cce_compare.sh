#!/usr/bin/env bash
# Compile a second version of an operator under an isolated Torch namespace.
# Pass an exported source tree, e.g. git archive 6fce462 | tar -x -C baseline.
set -euo pipefail
src=${1:?Supply the old source root}
out=${2:?Supply a new output directory}
op=${3:-fused_kda}
case "$op" in
    fused_kda) ns=kda_base ;;
    dsk_compressor) ns=dsk_base ;;
    *) echo "Unsupported op $op" >&2; exit 1 ;;
esac
mkdir "$out"
cp -r "$src"/{csrc,include} "$out/"
d="$out/csrc/cce/$op"
sed -i -e "s/cce_launch_$op/base_launch_$op/g" \
       -e "s/cce_launch_kda_commit/base_launch_kda_commit/g" \
       -e "s/kda_commit_kernel/base_kda_commit_kernel/g" \
       -e "s/${op}_kernel/base_${op}_kernel/g" \
       -e "s/TORCH_LIBRARY_FRAGMENT(cce,/TORCH_LIBRARY_FRAGMENT($ns,/" \
       -e "s/TORCH_LIBRARY_IMPL(cce,/TORCH_LIBRARY_IMPL($ns,/" \
       "$d/torch_adapter.cpp" "$d/op_kernel/$op."{cce,h}
torch=$(python -c 'import importlib.util as u; print(next(iter(u.find_spec("torch").submodule_search_locations)))')
npu=$(python -c 'import importlib.util as u; print(next(iter(u.find_spec("torch_npu").submodule_search_locations)))')
abi=$(python -c 'import torch; print(int(torch.compiled_with_cxx11_abi()))')
bisheng -std=c++17 --npu-arch=dav-3510 -O2 -Werror -fPIC -c \
    -I"$ASCEND_HOME_PATH/include" "$d/op_kernel/$op.cce" -o "$out/kernel.o"
g++ -std=c++17 -O2 -fPIC -c "-DSGL_CPP_CCE_${op^^}" "-D_GLIBCXX_USE_CXX11_ABI=$abi" \
    -I"$torch/include" -I"$torch/include/torch/csrc/api/include" \
    -I"$npu/include" -I"$ASCEND_HOME_PATH/include" "$d/torch_adapter.cpp" -o "$out/adapter.o"
g++ -shared "$out"/{kernel,adapter}.o -L"$torch/lib" -L"$npu/lib" -L"$ASCEND_HOME_PATH/lib64" \
    -ltorch_cpu -ltorch_npu -lc10 -lascendcl -lruntime -o "$out/base.so"
