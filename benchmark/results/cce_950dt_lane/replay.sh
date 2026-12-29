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
# Supply a checkout of the phase baseline, or extract it from this repository.
prior=${PRIOR_ROOT:-"$run/prior"}
if [[ -z ${PRIOR_ROOT:-} ]]; then
    mkdir "$prior"
    git archive 7b30748 | tar -x -C "$prior"
fi
unset KDA_PHASE_R4 KDA_LANE_R4 KDA_NARROW_R4 KDA_FAST_R4 KDA_RESIDUAL
(cd "$prior" && KDA_PHASE_R4=1 bash benchmark/build_cce_verify.sh "$run/old")
bash benchmark/build_cce_verify.sh "$run/stock"
idle
PYTHONPATH="$run/stock:$deps" python -m pytest -q tests/python/sgl_kernel_npu/test_{kda_target_verify,fused_kda,kda_commit,kda_sglang,mhc_post_cce,dsk_compressor}.py >"$run/stocktests.log"
for name in narrow lane; do
    flag="KDA_${name^^}_R4=1"
    env "$flag" bash benchmark/build_cce_verify.sh "$run/$name"
    idle
    PYTHONPATH="$run/$name:$deps" env "$flag" python -m pytest -q tests/python/sgl_kernel_npu/test_{kda_target_verify,fused_kda,kda_commit,kda_sglang,mhc_post_cce,dsk_compressor,kda_residual}.py >"$run/${name}tests.log"
    index=0
    if [[ $name == lane ]]; then index=1; fi
    bench() {
        idle
        PYTHONPATH="$run/$1:$deps" python "$exp/bench_kda_residual.py" >"$run/$2.csv"
    }
    bench old "warm${index}_old"
    bench "$name" "$name"
    bench "$name" "reverse${index}_$name"
    bench old "reverse${index}_old"
done
for name in old lane narrow; do
    objcopy --dump-section .aicore_binary="$run/$name.bin" "$run/$name/fused_kda.o" "$run/$name.copy.o"
    llvm-objdump -d "$run/$name.bin" >"$run/$name.dis"
    grep VLOOP "$run/$name.dis" | sed 's/[[:space:]]*$//' >"$run/$name.loops"
done
export PYTHONPATH="$run/lane:$deps"
mkdir "$run/tiles"
for m in dma128 dma256 mini128 mini256 zip{384,512,640,768,896,1024} tile{80,96,112} single tall{144,160,176,208,240}; do
    bash "$exp/build_dsk_cube.sh" "$run/tiles/v$m" "--$m"
done
for seed in 17 209 993 83 447 1201; do
    idle
    python "$exp/bench_dsk_cube.py" "$run/tiles" "$run/check_${seed}_samples.csv" \
        --seed "$seed" --dma --compare-tuned --check-mutation --lengths {128..8192..128} >"$run/check_$seed.csv"
done
for model in Kimi-K3-w4a8 GLM-5.3-Flash-w8a8; do
    layer=(python "$exp/sglang_kda_layer.py" "$MODEL_ROOT/$model")
    python "$exp/kda_text_probe.py" "$MODEL_ROOT/$model" --count 16384 >"$run/long_$model.json"
    idle
    PYTHONPATH="$run/lane:$deps" "${layer[@]}" --count 16 --residual-bits 4 >"$run/timing_$model.jsonl"
    for name in old lane narrow; do
        export PYTHONPATH="$run/$name:$deps"
        opts=(--count 16384 --graph-refs --drift-interval 256 --residual-bits 4)
        idle
        "${layer[@]}" "${opts[@]}" >"$run/${name}s_$model.jsonl"
        idle
        "${layer[@]}" "${opts[@]}" --prompts "$run/long_$model.json" >"$run/${name}r_$model.jsonl"
    done
done
(cd "$run" && python -c 'import json,random;print(json.dumps([random.Random(734).sample(range(1,8193),8192)]))' >hold.json)
for name in lane narrow; do
    idle
    PYTHONPATH="$run/$name:$deps" python "$exp/sglang_kda_layer.py" "$MODEL_ROOT/GLM-5.3-Flash-w8a8" \
        --count 8192 --prompts "$run/hold.json" --graph-refs --drift-interval 256 --residual-bits 4 \
        >"$run/${name}hold_GLM-5.3-Flash-w8a8.jsonl"
done
python "$(dirname "$0")/summarize.py" "$run"
