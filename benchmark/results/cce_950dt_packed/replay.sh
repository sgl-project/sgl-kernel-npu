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
python -B "$exp/test_sglang_kda_service.py" >"$run/service.log" 2>&1
# Supply a checkout of the lane baseline, or extract it from this repository.
prior=${PRIOR_ROOT:-"$run/prior"}
if [[ -z ${PRIOR_ROOT:-} ]]; then
    mkdir "$prior"
    git archive db39dd5 | tar -x -C "$prior"
fi
unset KDA_PHASE_R4 KDA_LANE_R4 KDA_NARROW_R4 KDA_PACKED_R4 KDA_FAST_R4 KDA_RESIDUAL
(cd "$prior" && KDA_LANE_R4=1 bash benchmark/build_cce_verify.sh "$run/lane")
(cd "$prior" && KDA_NARROW_R4=1 bash benchmark/build_cce_verify.sh "$run/narrow")
bash benchmark/build_cce_verify.sh "$run/plain"
idle
PYTHONPATH="$run/plain:$deps" python -m pytest -q tests/python/sgl_kernel_npu/test_{kda_target_verify,fused_kda,kda_commit,kda_sglang,mhc_post_cce,dsk_compressor}.py >"$run/plaintests.log"
KDA_PACKED_R4=1 bash benchmark/build_cce_verify.sh "$run/stage"
idle
PYTHONPATH="$run/stage:$deps" KDA_PACKED_R4=1 python -m pytest -q tests/python/sgl_kernel_npu/test_{kda_target_verify,fused_kda,kda_commit,kda_sglang,mhc_post_cce,dsk_compressor,kda_residual}.py >"$run/stagetests.log"
for name in lane stage; do
    objcopy --dump-section .aicore_binary="$run/$name.bin" "$run/$name/fused_kda.o" "$run/$name.copy.o"
    llvm-objdump -d "$run/$name.bin" >"$run/$name.dis"
    grep VLOOP "$run/$name.dis" | sed 's/[[:space:]]*$//' >"$run/$name.loops"
done
for name in lane stage; do
    g++ -shared -Wl,-Bsymbolic "$run/$name/fused_kda.o" -L"$ASCEND_HOME_PATH/lib64" \
        -lascendcl -lruntime -o "$run/$name/device.so"
done
idle
PYTHONPATH="$run/stage:$deps" python "$exp/bench_kda_paired.py" "$run/lane/device.so" \
    "$run/stage/device.so" >"$run/paired.csv"
i=0
for name in lane stage stage lane; do
    idle
    flags=()
    if [[ $name == stage ]]; then flags+=(--rounding full); fi
    PYTHONPATH="$run/$name:$deps" python "$exp/bench_kda_residual.py" --single-wave "${flags[@]}" >"$run/run${i}_$name.csv"
    i=$((i+1))
done
export PYTHONPATH="$run/plain:$deps"
mkdir "$run/tiles"
for m in dma128 dma256 local128 local256 zip{384,512,640,768,896,1024} tile{80,96,112} single tall{144,160,176,208,240}; do
    bash "$exp/build_dsk_cube.sh" "$run/tiles/v$m" "--$m"
done
for seed in 17 209 993 83 447 1201; do
    idle
    python "$exp/bench_dsk_cube.py" "$run/tiles" "$run/check_${seed}_samples.csv" \
        --seed "$seed" --local-rms --compare-tuned --check-mutation --lengths {128..8192..128} >"$run/check_$seed.csv"
done
(cd "$run" && python -c 'import json,random;print(json.dumps([random.Random(734).sample(range(1,8193),8192)]))' >hold.json)
for model in Kimi-K3-w4a8 GLM-5.3-Flash-w8a8; do
    python "$exp/kda_text_probe.py" "$MODEL_ROOT/$model" --count 16384 >"$run/long_$model.json"
    for name in lane narrow stage; do
        export PYTHONPATH="$run/$name:$deps"
        flags=(--graph-refs --drift-interval 256 --residual-bits 4)
        if [[ $name == stage ]]; then flags+=(--adaptive); fi
        probe() {
            idle
            local tag=$1
            shift
            python "$exp/sglang_kda_layer.py" "$MODEL_ROOT/$model" "${flags[@]}" "$@" >"$run/${name}${tag}_$model.jsonl"
        }
        probe s --count 16384
        probe r --count 16384 --prompts "$run/long_$model.json"
        if [[ $model == GLM* ]]; then probe hold --count 8192 --prompts "$run/hold.json"; fi
    done
done
python "$(dirname "$0")/summarize.py" "$run"
