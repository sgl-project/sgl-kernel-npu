# 950DT Compressor 非整批调度与 KDA 状态精度

2026-12-29，接续[上轮实验](../cce_950dt_single/README.md)。两个功能均为显式实验选项。未替换已安装的算子、服务或模型。使用独立构建和空闲 950DT，CANN 9.2.2、PyTorch 2.10.0、torch_npu 2.10.0.post4、SGLang 1.0.1。详见[环境与二进制哈希](environment.txt)和[增加首层计时开关后的脚本哈希](layer.sha256)。

## Compressor

[分块选择](../../experimental/bench_dsk_cube.py)使用 --tuned。该路径在 64 个长度上均强制使用[单次启动 CCE 核](../../experimental/dsk_cube128.cce)，没有回退到 GEMM+CCE。基线与实验路径使用相同的 BF16 输入、原始稠密权重和归一化参数。B=1，起始位置和槽号 0，压缩比 2，隐藏维 5120，输出维 512，S 从 128 到 8192 步长 128。范围之外的配置未测。

对于非整批长度，把部分分块从 M80–128 改为 M144–240。K 从 128 减到 64，单个 L0A bank 能装更多行。将对应的 KV 和门控装进同一个 L0B bank，单次 MAD 计算 256 列。K256 的 L1 块分四次送入 L0。较高分块复用一个 L0C bank，等 FixPipe 释放后再覆盖，搬运流水可以提前推进。行块数尽量接近 8 的倍数，四个 N128 任务一组分给 32 个 Cube。M 超过 192 时仅支持拆分任务，UB 只留当前通道片。保留单次启动内的 AIV 屏障，跨核归一化仍会读回输出暂存区。

seed 624 用于选块。冻结分块后用 17、209、993 得到 tuned，再用 83、447、1201 得到独立 held。每个种子交替测量同输入的两张图，去掉前两轮，每轮 4 次回放，共 45 对时间。两轮均有 64/64 个长度的中位数快于基线，配对胜场分别为 2878/2880、2867/2880。下面列出独立验证的部分结果，完整数据见 [compressor.csv](compressor.csv)。

| S | GEMM+CCE μs | CCE μs | 加速比 | 胜场 | 峰值占比 |
|---:|---:|---:|---:|---:|---:|
| 1152 | 44.86 | 37.63 | 1.192× | 45 | 74.22% |
| 1280 | 49.06 | 41.03 | 1.196× | 45 | 75.62% |
| 2048 | 63.60 | 59.76 | 1.064× | 45 | 83.08% |
| 2176 | 72.68 | 66.63 | 1.091× | 45 | 79.18% |
| 2304 | 73.03 | 66.62 | 1.096× | 45 | 83.84% |
| 2432 | 77.36 | 73.23 | 1.056× | 44 | 80.51% |
| 3200 | 98.07 | 93.44 | 1.050× | 45 | 83.02% |
| 4608 | 133.56 | 123.50 | 1.081× | 45 | 90.45% |
| 5248 | 151.68 | 149.80 | 1.013× | 37 | 84.93% |
| 5760 | 161.96 | 151.74 | 1.067× | 45 | 92.02% |
| 6144 | 172.23 | 161.42 | 1.067× | 45 | 92.27% |
| 6400 | 181.15 | 167.45 | 1.082× | 45 | 92.66% |
| 8192 | 226.00 | 212.44 | 1.064× | 45 | 93.48% |

S5248 的 1.26% 余量较小，时钟与负载变化可能反转结论。S8192 有效投影吞吐 404.34 TFLOP/s，距[估算理论峰值](../cce_950dt_kda_dsk/README.md) 432.5376 TFLOP/s 差 6.52 个百分点。按 2 × S × 5120 × 1024 除以整段耗时计算。S128 仅达 19.40%。没有由此推断整模型收益。

精度测量包括即时执行、输出及缓存填 NaN 后回放、原地址 X 取负后再回放。即时执行全长最大绝对差为输出 0.03125、缓存 2.87e-6 以内。输出 rtol=0.02、atol=0.004，缓存 rtol=1e-4、atol=2e-5。vcontig 与 vnz 试验提前预排权重，不含预排耗时，仍未解决回退，未纳入 --tuned。ctall、vtall 是选块扫描原始数据。保留上轮 --schedule 和 --guarded 的行为。

## KDA 长序列

[首层回放](../../experimental/sglang_kda_layer.py)使用真实 Kimi-K3-w4a8、GLM-5.3-Flash-w8a8 首层投影与连续嵌入表输入，按上轮相同输入连续更新 KV 状态 16384 步。第 1、32、128 步及每 256 步检查，共 67 个检查点。卷积历史逐位一致。误差为相对分步 FP32 持久状态参考的 L2 范数比，输入投影仍为 BF16。计时是另一次 16 个输入的首层图回放，包含输入及输出投影，每轮 16 次，保留 15 轮。详见 [kda.csv](kda.csv)。FP32 融合误差列沿用上轮同输入记录，其余误差与全部层耗时均为本轮实测。

| 模式 | 每头状态 | Kimi 末步状态 / 输出误差 | GLM 末步状态 / 输出误差 | Kimi / GLM 首层 μs |
|---|---:|---:|---:|---:|
| BF16 | 32 KiB | 11.225% / 6.527% | 7.869% / 0.892% | 295.46 / 103.76 |
| BF16 确定性舍入扰动 | 32 KiB | 3.936% / 1.963% | 3.444% / 0.454% | 296.39 / 103.43 |
| BF16 + 2 位 | 36 KiB | 2.414% / 1.360% | 2.543% / 0.329% | 298.70 / 105.30 |
| BF16 + 4 位 | 40 KiB | 0.399% / 0.263% | 0.217% / 0.143% | 299.13 / 106.17 |
| FP16 | 32 KiB | 0.762% / 0.390% | 1.288% / 0.212% | 296.10 / 105.59 |
| FP32 | 64 KiB | <0.001% / 0 | <0.001% / 0 | 298.75 / 104.94 |

- 保持 BF16 和原状态大小可选 dither。根据同行另一半的浮点位生成确定性舍入偏移，不占 RNG 状态。不能保证无偏，重复或相关输入需要单独检查。Kimi 的检查点最大状态误差为 4.89%，GLM 为 3.72%。
- 2 位和 4 位方案将扩展尾数先按最近偶数舍入，以 BF16 主值加紧凑有符号余量表示。实测误差基于解包后的有效状态。每个槽、每头分别增加 4096、8192 字节。余量必须与主状态共同清零、复制及释放。仅支持无跟踪的转置 KV decode，未实现推测验证、回滚及跨请求迁移。早期 32 位打包见 r2、r4 和 kbench，改为 16 位打包后的结果见 fast2、fast4 和 fastbench。
- 同容量 FP16 是单独的对照，动态范围较窄。用于新模型前需检查溢出和下溢。各模式仅改变持久状态及写回，递推与输出投影前的累积保持 FP32。
- [单核测量](dithbench.csv)使用相同输入和轮换顺序，每次图内连续 16 步，去掉 4 轮后取 20 轮中位数。B1 H64/H96 的 BF16 耗时 5.04/6.73 μs，dither 为 5.40/7.36 μs，增加约 7%/9%。B8 增加约 17%/16%。4 位补偿独立算子在 B1 增加 32%/47%，B8 增加 73%/78%，比直接 FP32 慢。首层耗时受投影主导，不能替代算子级比较。另见[普通构建](stockbench.csv)。
- 两张 950DT 合计 192 GiB HBM，容器主机内存上限 64 GiB。现有 Kimi 和 GLM 权重约 1366 和 309 GiB，其他节点没有匹配检查点。没有运行完整模型或投机服务，未获得任务精度、接受率、TPOT 或吞吐。首层输入是按序取出的嵌入，不能代表真实对话分布。

## 复现

在空闲 950DT 的隔离目录按[依赖与插件安装说明](../cce_950dt_sglang_layers/README.md)配置原有 Python 环境。从仓库根目录运行。原始运行使用两套隔离库分别验证默认构建和实验构建。默认[128 项通过、9 项实验跳过](stocktests.log)，实验[137 项通过](dithtests.log)。另有离线行覆盖测试。

```bash
source /usr/local/Ascend/cann/set_env.sh
run=$(mktemp -d)
exp=benchmark/experimental
mkdir "$run/tiles"
KDA_RESIDUAL=1 bash benchmark/build_cce_verify.sh "$run/ops"
export PYTHONPATH="$run/ops:$PWD/benchmark:$PWD/tests/python/sgl_kernel_npu:$PYTHONPATH"
export OMP_NUM_THREADS=3
for m in tiny short mid joined tile80 tile96 tile112 single tall144 tall160 tall176 tall208 tall240; do
  bash "$exp/build_dsk_cube.sh" "$run/tiles/v$m" "--$m"
done
for seed in 17 209 993 83 447 1201; do
  python "$exp/bench_dsk_cube.py" "$run/tiles" "$run/${seed}_samples.csv" --tuned --check-mutation --seed "$seed" --lengths $(seq 128 128 8192) > "$run/$seed.csv"
done
python "$exp/test_dsk_tile_coverage.py"
python -m pytest -q tests/python/sgl_kernel_npu/test_{kda_target_verify,fused_kda,kda_commit,kda_sglang,mhc_post_cce,dsk_compressor,kda_residual}.py
python "$exp/bench_kda_residual.py" > "$run/dithbench.csv"
export SGLANG_PLUGINS=sgl_cce_kda SGL_CCE_KDA_DECODE=1 HF_HUB_OFFLINE=1
for m in Kimi-K3-w4a8 GLM-5.3-Flash-w8a8; do
  layer=(python "$exp/sglang_kda_layer.py" "$MODEL_ROOT/$m")
  "${layer[@]}" --count 16 --compare-caches > "$run/timing_$m.jsonl"
  for mode in base dither fast2 fast4 half fp32; do
    args=()
    case "$mode" in
      dither) args=(--dither) ;;
      fast2|fast4) args=(--residual-bits "${mode#fast}") ;;
      half) args=(--fp16-cache) ;;
      fp32) args=(--fp32-cache) ;;
    esac
    "${layer[@]}" --count 16384 --drift-interval 256 "${args[@]}" > "$run/${mode}_$m.jsonl"
  done
done
python benchmark/results/cce_950dt_residue/summarize.py
```

最后一条命令重算已归档数据。环境文件中的首层脚本哈希对应漂移验证版本，新增 --compare-caches 后的哈希见 layer.sha256。
