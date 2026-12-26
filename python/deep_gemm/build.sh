#!/usr/bin/env bash
set -eo pipefail

# Resolve local checkouts before changing the working directory.
here="$(cd "$(dirname "$0")" && pwd)"
build_dir="$here/build"
resolve_headers() {
    local root="$1" repo="$2" revision="$3"
    if [[ -n "$root" ]]; then
        (cd "$root" && pwd)
        return
    fi
    root="$build_dir/${repo##*/}-$revision"
    if [[ ! -d "$root/include" ]]; then
        git init -q "$root"
        git -C "$root" fetch --depth=1 "https://github.com/$repo.git" "$revision" >&2
        git -C "$root" checkout -q --detach "$revision"
    fi
    echo "$root"
}

DEEP_JIT_ROOT=$(resolve_headers "${DEEP_JIT_ROOT:-}" deepseek-ai/DeepJIT 18fe520b0473fc45d32d2f0e86923da707de19ab)
if [[ -f "$here/../../csrc/deep_gemm/arch35/apis/ops.hpp" ]]; then
    MAGIC_ENUM_ROOT=$(resolve_headers "${MAGIC_ENUM_ROOT:-}" Neargye/magic_enum b233b96e49d371bad00300f59b5ba581100b8745)
fi
export DEEP_JIT_ROOT MAGIC_ENUM_ROOT

cd "$here"
if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    source /usr/local/Ascend/cann/set_env.sh
fi

hcc="$ASCEND_HOME_PATH/tools/hcc"
if [[ -z "${CXX:-}" && -x "$hcc/bin/aarch64-target-linux-gnu-g++" ]]; then
    export CC="$hcc/bin/aarch64-target-linux-gnu-gcc"
    export CXX="$hcc/bin/aarch64-target-linux-gnu-g++"
    export LD_LIBRARY_PATH="$hcc/aarch64-target-linux-gnu/lib64:${LD_LIBRARY_PATH:-}"
fi

python3 setup.py bdist_wheel --dist-dir ../../output
