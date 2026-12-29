#!/usr/bin/env bash
# Ascend 950 test dependencies. Build once on the PR runner and share the
# wheels with its test groups. A daily job can build and install in one call.
set -euo pipefail

arch=$(uname -m)
case "$arch" in
    aarch64|x86_64) ;;
    *) echo "Unsupported DeepInfer host: $arch" >&2; exit 1 ;;
esac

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

    # Pin the 1229-kernel-ci sources. Build for the runner's host CPU and
    # let the operators choose the 28/32-core schedule at runtime.
    fetch_source vstone-w/DeepSelect aea8eca722c6e827af0c26b7afc9ea6f4b4f2eff
    fetch_source vstone-w/FlashMLA d2b6d3f56a2d1ce2749945600aba1a618bedfe02
    fetch_source vstone-w/TileKernels 370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18
    fetch_source vstone-w/DeepGEMM-Ascend ee7cdcca806ade7a64596f83b50eb84c81cde285
    git -C DeepGEMM-Ascend submodule update --init --depth=1 -- third-party/deep-jit third-party/magic_enum

    # The full DeepGEMM builder generates type stubs and includes libdwfl.h.
    if ! c++ -E -x c++ -include elfutils/libdwfl.h /dev/null >/dev/null 2>&1; then
        apt-get update
        apt-get install -y --no-install-recommends libdw-dev
    fi
    python3 -m pip install --no-cache-dir build ninja 'setuptools-scm>=8' \
        tree-sitter==0.25.2 tree-sitter-cpp==0.23.4
    export MAX_JOBS="${MAX_JOBS:-8}"
    export ASCEND_NPU_ARCH=dav-3510
    export DEEP_SELECT_BUILD_TARGET_PLATFORM=ASCEND FLASH_MLA_BUILD_TARGET_PLATFORM=ASCEND
    for project in DeepSelect FlashMLA; do
        python3 -m build --wheel --no-isolation --outdir "$output" "$project"
    done
    # A shallow checkout has no release tags for setuptools-scm.
    SETUPTOOLS_SCM_PRETEND_VERSION_FOR_TILE_KERNELS=2.2.0 \
        python3 -m build --wheel --no-isolation --outdir "$output" TileKernels

    # The SGLang builder supports the stock Ubuntu compiler on both SDKs.
    cd DeepGEMM-Ascend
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
python3 -m pip install --no-cache-dir --no-deps --force-reinstall \
    "$wheels"/deep_select-*.whl \
    "$wheels"/flash_mla-*.whl \
    "$wheels"/sgl_deepgemm_ascend-*.whl \
    "$wheels"/tile_kernels-*.whl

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
