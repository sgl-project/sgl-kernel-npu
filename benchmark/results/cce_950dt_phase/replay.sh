#!/usr/bin/env bash
# From the repository root, with CANN, SGLang and the isolated KDA plugin available.
set -euo pipefail
: "${MODEL_ROOT:?Path to local checkpoint directories}"
: "${DEVICE:?Specify an idle physical 950DT id}"
[[ $DEVICE =~ ^[0-9]+$ ]]
export OMP_NUM_THREADS=3 ASCEND_RT_VISIBLE_DEVICES="$DEVICE"
export HF_HUB_OFFLINE=1 SGLANG_PLUGINS=sgl_cce_kda SGL_CCE_KDA_DECODE=1
run=$(mktemp -d)
echo "Run directory $run"
export TRITON_CACHE_DIR="$run/triton"
exp=benchmark/experimental
deps="$PWD/tests/python/sgl_kernel_npu:$PWD/benchmark:${PYTHONPATH:-}"
idle() {
    local report
    report=$(npu-smi info)
    grep -Eq "No running processes found in NPU ${DEVICE}[[:space:]]" <<< "$report" || exit 1
}
idle
for name in old final; do
    export KDA_PHASE_R4=0 KDA_FAST_R4=1
    if [[ $name == final ]]; then export KDA_PHASE_R4=1; fi
    KDA_RESIDUAL=1 bash benchmark/build_cce_verify.sh "$run/$name"
    export PYTHONPATH="$run/$name:$deps"
    idle
    python -m pytest -q tests/python/sgl_kernel_npu/test_{kda_target_verify,fused_kda,kda_commit,kda_sglang,mhc_post_cce,dsk_compressor,kda_residual}.py >"$run/${name}tests.log"
    idle
    python "$exp/bench_kda_residual.py" >"$run/$name.csv"
    objcopy --dump-section .aicore_binary="$run/$name.bin" "$run/$name/fused_kda.o" "$run/$name.copy.o"
    llvm-objdump -d "$run/$name.bin" >"$run/$name.dis"
    grep VLOOP "$run/$name.dis" >"$run/$name.loops"
done
for name in final old; do
    idle
    PYTHONPATH="$run/$name:$deps" python "$exp/bench_kda_residual.py" >"$run/repeat_$name.csv"
done
mkdir "$run/tiles"
for m in mini128 mini256 zip{128,256,384,512,640,768,896,1024} tile{80,96,112} single tall{144,160,176,208,240}; do
    bash "$exp/build_dsk_cube.sh" "$run/tiles/v$m" "--$m"
done
for seed in 17 209 993 83 447 1201; do
    idle
    python "$exp/bench_dsk_cube.py" "$run/tiles" "$run/check_${seed}_samples.csv" \
        --seed "$seed" --mini --compare-tuned --check-mutation --lengths {128..8192..128} >"$run/check_$seed.csv"
done
for model in Kimi-K3-w4a8 GLM-5.3-Flash-w8a8; do
    layer=(python "$exp/sglang_kda_layer.py" "$MODEL_ROOT/$model")
    idle
    "${layer[@]}" --count 16 --compare-caches >"$run/timing_$model.jsonl"
    python "$exp/kda_text_probe.py" "$MODEL_ROOT/$model" >"$run/prompt_$model.json"
    python "$exp/kda_text_probe.py" "$MODEL_ROOT/$model" --count 16384 >"$run/long_$model.json"
    for name in old final; do
        export PYTHONPATH="$run/$name:$deps"
        idle
        "${layer[@]}" --count 16384 --drift-interval 256 --residual-bits 4 >"$run/${name}4_$model.jsonl"
        idle
        "${layer[@]}" --prompts "$run/prompt_$model.json" --count 4096 --drift-interval 256 \
            --residual-bits 4 >"$run/text_${name}_$model.jsonl"
        idle
        "${layer[@]}" --prompts "$run/long_$model.json" --count 16384 --drift-interval 256 \
            --residual-bits 4 --graph-refs >"$run/repeat_${name}_$model.jsonl"
    done
done
python "$(dirname "$0")/summarize.py" "$run"
