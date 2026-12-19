#!/usr/bin/env bash
set -eo pipefail

if [[ -n "${DEEP_JIT_ROOT:-}" ]]; then
    export DEEP_JIT_ROOT
    DEEP_JIT_ROOT=$(cd "$DEEP_JIT_ROOT" && pwd)
    if [[ ! -f "$DEEP_JIT_ROOT/include/deep_jit/python_api.hpp" ]]; then
        echo "DEEP_JIT_ROOT must point to the DeepJIT source directory" >&2
        exit 1
    fi
fi

cd "$(dirname "$0")"
if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    source /usr/local/Ascend/cann/set_env.sh
fi

# DeepJIT is header-only. An existing source tree also works on offline nodes.
revision=18fe520b0473fc45d32d2f0e86923da707de19ab
if [[ -z "${DEEP_JIT_ROOT:-}" ]]; then
    export DEEP_JIT_ROOT="$PWD/build/DeepJIT-$revision"
    if [[ ! -f "$DEEP_JIT_ROOT/include/deep_jit/python_api.hpp" ]]; then
        git init -q "$DEEP_JIT_ROOT"
        git -C "$DEEP_JIT_ROOT" fetch --depth=1 https://github.com/deepseek-ai/DeepJIT.git "$revision"
        git -C "$DEEP_JIT_ROOT" checkout -q --detach "$revision"
    fi
fi

hcc="$ASCEND_HOME_PATH/tools/hcc"
if [[ -z "${CXX:-}" && -x "$hcc/bin/aarch64-target-linux-gnu-g++" ]]; then
    export CC="$hcc/bin/aarch64-target-linux-gnu-gcc"
    export CXX="$hcc/bin/aarch64-target-linux-gnu-g++"
    export LD_LIBRARY_PATH="$hcc/aarch64-target-linux-gnu/lib64:${LD_LIBRARY_PATH:-}"
fi

python3 setup.py bdist_wheel --dist-dir ../../output
