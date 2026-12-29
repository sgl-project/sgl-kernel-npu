#!/usr/bin/env bash
# Ascend 950 test dependencies. Build once on the PR runner and share the
# wheels with its test groups. A daily job can build and install in one call.
set -euo pipefail

scripts=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
arch=$(uname -m)
case "$arch" in
    aarch64|x86_64) ;;
    *) echo "Unsupported DeepInfer host: $arch" >&2; exit 1 ;;
esac

# Ubuntu 22.04 ships GCC 11. Use the toolchain PPA only when the stock
# compiler or runtime cannot provide the C++20 features used by DeepJIT.
install_toolchain_package() {
    apt-get update
    apt-get install -y --no-install-recommends software-properties-common
    add-apt-repository -y ppa:ubuntu-toolchain-r/test
    apt-get install -y --no-install-recommends "$1"
}

fetch_source() {
    local repo=$1 revision=$2 dir=${1##*/}
    echo "Fetching $repo at $revision"
    git init -q "$dir"
    git -C "$dir" fetch --depth=1 --no-tags "https://github.com/$repo.git" "$revision"
    git -C "$dir" checkout -q --detach "$revision"
}

build_wheels() (
    : "${ASCEND_HOME_PATH:?Source the CANN environment before building DeepInfer}"
    mkdir -p "$1"
    output=$(realpath "$1")
    work=$(mktemp -d)
    trap 'rm -rf "$work"' EXIT
    cd "$work"

    # Match the 1224 wheels. FlashMLA and DeepGEMM select 28/32 AICs at runtime.
    fetch_source deepseek-ai/DeepSelect e90f113014a2b8ad49082ecc4829c4511b1e9c13
    fetch_source vstone-w/FlashMLA d19c68a0968f0588c8b4740d3c3ae7edfd20a934
    fetch_source deepseek-ai/TileKernels 370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18
    fetch_source AkiYangDev/DeepGEMM-Ascend e6f54c1d3b4e3884c92ce3e4b5725abbfcaa51b3
    git -C DeepGEMM-Ascend submodule update --init --depth=1 -- third-party/deep-jit third-party/magic_enum

    # The full DeepGEMM builder generates type stubs and includes libdwfl.h.
    if [[ ! -f /usr/include/elfutils/libdwfl.h ]]; then
        apt-get update
        apt-get install -y --no-install-recommends libdw-dev
    fi
    python3 -m pip install --no-cache-dir build ninja 'setuptools-scm>=8' \
        tree-sitter==0.25.2 tree-sitter-cpp==0.23.4
    export MAX_JOBS="${MAX_JOBS:-8}"
    export ASCEND_NPU_ARCH=dav-3510
    export DEEP_SELECT_BUILD_TARGET_PLATFORM=ASCEND FLASH_MLA_BUILD_TARGET_PLATFORM=ASCEND
    # Both setup scripts hard-code the ARM CANN headers and libascendc_runtime.a.
    sed -i "s/aarch64-linux/$arch-linux/g" DeepSelect/setup.py FlashMLA/setup.py
    # DeepSelect probes PCI devices before honoring the explicit build target.
    sed -i 's|os.path.exists("/dev/davinci_manager")|os.environ.get("DEEP_SELECT_BUILD_TARGET_PLATFORM") == "ASCEND"|' \
        DeepSelect/tests/kernelkit/platform.py
    # Bisheng also uses Ubuntu 22.04's GCC 11 headers. Use TORCH_CHECK's variadic
    # diagnostics instead of std::format in the single stride check.
    sed -i '/std::format("{}.stride(0)/,/^            )$/c\
            tensor_name, ".stride(0) (currently ", cur_stride, " numbers) must be a multiple of ",\
            alignment_requirement_bytes, " Bytes (", alignment_requirement_bytes / itemsize, " numbers)"' \
        DeepSelect/csrc/api.cpp
    # GCC 11's std::string is not a literal type. This diagnostic runs on the host.
    sed -i 's/constexpr std::string get_dynamic_enum_name/inline std::string get_dynamic_enum_name/' \
        FlashMLA/csrc/api/common.h
    # CANN 9.2 declares the arch35 UB flush but omits its definition. Use the
    # same device intrinsic as the 9.3 wrapper, including the UB destination.
    if ! grep -q 'void asc_dcci_entire_ub(' "$ASCEND_HOME_PATH/asc/impl/c_api/reg_base_impl/cache_ctrl_intf_impl.h"; then
        sed -i 's/asc_dcci_entire_ub();/dcci((__ubuf__ int64_t*)0, cache_line_t::ENTIRE_DATA_CACHE, dcci_dst_t::CACHELINE_UB);/' \
            FlashMLA/csrc/ascend_kernels/prefill/sparse/kernel_body.h
    fi
    for project in DeepSelect FlashMLA; do
        python3 -m build --wheel --no-isolation --outdir "$output" "$project"
    done
    # A shallow checkout has no release tags for setuptools-scm.
    SETUPTOOLS_SCM_PRETEND_VERSION_FOR_TILE_KERNELS=2.2.0 \
        python3 -m build --wheel --no-isolation --outdir "$output" TileKernels

    # Use the full SGLang builder (including its host-independent DeepJIT include
    # path). Omit only batched_syrk on both releases: CANN 9.2 lacks aclnnGemmSyrk.
    cd DeepGEMM-Ascend
    sed -i -e '/aclnn_gemm_syrk.h/d' -e '/^static void batched_syrk(/,/^}/d' \
        -e '/m.def("batched_syrk"/d' csrc/apis/aclnn.hpp
    sed -i 's/batched_syrk, //' deep_gemm/__init__.py
    sed -i 's/{torch_version}\.full/{torch_version}.cann92.nosyrk/' scripts/sglang_full/build_deepgemm.py

    # DeepJIT requires C++20 <format>. Only use HCC when it targets the host.
    hcc="$ASCEND_HOME_PATH/tools/hcc"
    target="$arch-target-linux-gnu"
    if [[ -x "$hcc/bin/$target-g++" ]]; then
        export CC="$hcc/bin/$target-gcc" CXX="$hcc/bin/$target-g++"
        export LD_LIBRARY_PATH="$hcc/$target/lib64:${LD_LIBRARY_PATH:-}"
    elif ! g++ -std=c++20 -x c++ -fsyntax-only - <<< '#include <format>'; then
        if ! command -v g++-13 >/dev/null; then
            install_toolchain_package g++-13
        fi
        export CC=gcc-13 CXX=g++-13
    fi
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:$ASCEND_HOME_PATH/devlib"
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 scripts/sglang_full/build_deepgemm.py . "$output"
)

case "${1:-}" in
    --build-only)
        build_wheels "${2:?Missing wheel output directory}"
        exit 0
        ;;
    --from-wheels)
        wheels=${2:?Missing wheel directory}
        ;;
    "")
        wheels=$(mktemp -d)
        trap 'rm -rf "$wheels"' EXIT
        build_wheels "$wheels"
        ;;
    *)
        echo "Usage: $0 [--build-only DIR | --from-wheels DIR]" >&2
        exit 2
        ;;
esac

python3 -m pip install --no-cache-dir --only-binary=:all: 'apache-tvm-ffi==0.1.12'
bash "$scripts/install_tilelang.sh" 0.1.16
python3 -m pip install --no-cache-dir --no-deps --force-reinstall \
    "$wheels"/deep_select-*.whl \
    "$wheels"/flash_mla-*.whl \
    "$wheels"/sgl_deepgemm_ascend-*.whl \
    "$wheels"/tile_kernels-*.whl

# A fresh x86 test image may still have the GCC 11 runtime. Check the
# installed extension before importing it, and only upgrade on an ABI miss.
if [[ "$arch" == x86_64 ]]; then
    extension=$(python3 -c 'from importlib.metadata import distribution
dist = distribution("sgl-deepgemm-ascend")
print(next(dist.locate_file(p) for p in dist.files if p.match("deep_gemm/_C*.so")))')
    if ldd "$extension" 2>&1 | grep 'GLIBCXX_.*not found'; then
        install_toolchain_package libstdc++6
    fi
fi

# DeepSelect probes /dev/davinci_manager at import time. CI has the device,
# while a standalone image build may have only the toolkit.
if [[ "${NPU_HARDWARE:-}" == 950 || -e /dev/davinci_manager ]]; then
    python3 - <<'PY'
import torch_npu
import deep_select
import flash_mla
import tile_kernels
from deep_gemm import bf16_mega_gate, fp8_fp4_mega_moe, mega_mhc

print("DeepInfer imports OK")
PY
fi
