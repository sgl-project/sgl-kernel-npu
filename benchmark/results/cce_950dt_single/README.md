# 950DT 单次启动 Compressor 与 16K KDA 误差验证

2026-12-29。接续[尾批拆分实验](../cce_950dt_balance/README.md)。改动限于实验入口。未更改生产后端、模型或服务。两张 96 GiB 950DT 使用 CANN 9.2.2，Python 3.12.16、torch 2.10.0、torch_npu 2.10.0.post4、SGLang 1.0.1。详见[环境和动态库哈希](environment.txt)、[固定调度脚本哈希](schedule.sha256)及[最终测量脚本哈希](guarded.sha256)。环境文件中的 Python 测量脚本哈希对应最早的分块扫描，后续增加了调度和回退选项。

## 单次启动

[CCE 实现](../../experimental/dsk_cube128.cce) 在同一 MIX 核中执行 BF16 投影、双行加权池化、RMSNorm 及末 8 行 FP32 缓存写回。未拆分的行在 UB 内归一化。跨 Cube 拆分的尾批仍借用输出 GM 暂存舍入后的 BF16 值。完成写入后 64 个 AIV 全部参加同一硬件屏障，按完整输出行重新划分工作，直接读取 BF16 做 FP32 归一化。单次启动消除了独立的尾部向量核，仍有一次中间写回和读回。

短序列使用 M64 或 M96、N32 或 N64，K512 的 L1 搬运配合两路 KV 和门控拼到同一 L0B bank。其余候选使用 M80、M96、M112 或 M128。最后一个 M 块不足时，将输入起点向前移动到合法范围，跳过重叠的输出，只由最后一个块更新缓存。[离线覆盖测试](../../experimental/test_dsk_tile_coverage.py)检查了各分块下每一行的所有权。

输入与[上次实验](../cce_950dt_balance/README.md)相同，B1、起始位置 0、比例 2、S 为 128 至 8192 的 128 倍数。seed 624 用于选块。随后冻结调度，在设备 1 上对种子 17、209、993 逐长度交替测量 GEMM+CCE 和单核。每轮 4 次图回放，丢弃前两轮，每个长度共 45 对。用相同种子和长度顺序单独测量旧的 stripe 方案。表中 stripe 只在拆分时有两次启动。各列是独立的中位数。

| S | GEMM+CCE μs | stripe μs | 单核 μs | 加速比 | 胜场 | 峰值占比 |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 17.450 | 34.398 | 16.797 | 1.039× | 43/45 | 18.47% |
| 256 | 22.745 | 34.532 | 21.195 | 1.073× | 45/45 | 29.28% |
| 384 | 25.069 | 34.979 | 23.016 | 1.089× | 45/45 | 40.45% |
| 512 | 29.420 | 34.920 | 24.869 | 1.183× | 45/45 | 49.91% |
| 1024 | 42.991 | 35.814 | 35.360 | 1.216× | 45/45 | 70.20% |
| 1536 | 57.307 | 61.311 | 53.766 | 1.066× | 45/45 | 69.26% |
| 2048 | 64.510 | 61.573 | 60.680 | 1.063× | 45/45 | 81.82% |
| 3072 | 94.526 | 87.924 | 86.466 | 1.093× | 45/45 | 86.13% |
| 4096 | 119.212 | 111.216 | 110.541 | 1.078× | 45/45 | 89.83% |
| 6144 | 172.450 | 163.569 | 162.333 | 1.062× | 45/45 | 91.75% |
| 8192 | 226.862 | 213.001 | 213.326 | 1.063× | 45/45 | 93.09% |

投影吞吐为 2 × S × 5120 × 1024 除以整段耗时。沿用[理论值估算](../cce_950dt_kda_dsk/README.md) 432.5376 TFLOP/s。S8192 达 402.67 TFLOP/s，距峰值 6.91 个百分点，较 stripe 慢约 0.15%。这是算子结果，未测模型级吞吐变化。

[完整汇总](summary.csv)包含每个长度、选块、首次和重复测量以及回退决策。固定单核首次 56/64 个长度快于基线。S1152、1280、2176、2304、2432、3200、4608、6400 仍回退，S1152 最慢，51.32 对 45.71 μs。[重复测量](repeat/)为 55/64，另有 S5760 回退。单独测试 M64 N128（va64）和 M80/96/112/128 N64 K512（vb 系列）没有消除这些回退，未加入调度。可用构建脚本中 single 的编译参数增加 DSK_ROWS=64 复现 va64，用 mid 的参数改 DSK_ROWS 复现 vb。v 开头的其他 CSV 为各分块扫描，s1、n1、join、tiny、short 是开发中的早期测量。

实验开关 --guarded 对任一轮低于 1.01× 或少于 36/45 胜场的长度继续调用 GEMM+CCE。[独立种子 909](guarded_909.csv) 上 45 个入选长度全部快于基线，其他 19 个长度均标注 mm_cce，不能计入加速。未启用该开关的 --schedule 始终测单核。

精度检查包括即时执行、将输出和缓存填 NaN 后回放、原地址输入取负后再次回放。对比输出 rtol=0.02、atol=0.004，缓存 rtol=1e-4、atol=2e-5。首次三种子即时执行的全长输出和缓存最大绝对差分别为 0.03125 和 2.51e-6 以内，S2048、S6144 均为 0。[既有测试](tests.log) 128 项通过，15 条警告。

## SGLang 首层状态漂移

使用[真实权重首层加载和插件](../cce_950dt_sglang_layers/README.md)，按嵌入表第 1 到 16384 行依序输入，连续图回放。两条独立分步参考使用相同的卷积、门控、归一化和投影，只改变递推状态写回精度。融合核也分别使用 BF16 和 FP32 持久状态。FP32 参考仍保留 BF16 投影及卷积输出。比较相对 L2 误差，分母为参考张量的 L2 范数。每 256 步和第 1、32、128 步检查，67 个检查点卷积历史均逐位一致。

| 模型 | BF16 融合状态相对 FP32 分步 128 / 4096 / 8192 / 16384 步 | 末步分步 BF16 对 FP32 | 末步融合 BF16 对分步 BF16 | 末步融合 FP32 对分步 FP32 |
|---|---:|---:|---:|---:|
| [Kimi-K3](long_Kimi-K3-w4a8.jsonl) | 1.17% / 7.05% / 8.67% / 11.23% | 11.25% | 1.53% | [2.82e-7](fp32_Kimi-K3-w4a8.jsonl) |
| [GLM-5.3-Flash](long_GLM-5.3-Flash-w8a8.jsonl) | 1.18% / 4.33% / 6.26% / 7.87% | 7.86% | 0.70% | [1.88e-7](fp32_GLM-5.3-Flash-w8a8.jsonl) |

BF16 融合的末步层输出相对 FP32 参考偏差为 Kimi 6.53%、GLM 0.89%，检查点最大值为 6.53%、2.37%。FP32 融合两者末步输出均一致，但部分中间检查点有差异。两条 BF16 轨迹偏差接近，长序列反复舍入是主要风险。FP32 持久状态占用增加一倍，仅供对照。另有 plugin 文件记录 4096 步每 64 步的采样。

这批输入没有经过整模型的上下文生成。Kimi 约 1366 GiB、GLM 约 309 GiB 的权重无法同时驻留在单节点的 192 GiB HBM 和 64 GiB 容器主机内存中，补充节点没有匹配检查点。整模型精度、投机接受率、TPOT 和吞吐均未实测。

## 复现

在独立目录使用[上轮安装和插件步骤](../cce_950dt_sglang_layers/README.md)设置 PYTHONPATH，并选择空闲卡。以下命令在仓库根目录运行。脚本最后一行汇总本目录归档的原始实测数据。

```bash
exp=benchmark/experimental
run=$(mktemp -d)
export PYTHONPATH="$PWD/benchmark:$PYTHONPATH"
for mode in tiny short mid joined tile80 tile96 tile112 single stripe; do
  bash "$exp/build_dsk_cube.sh" "$run/v$mode" "--$mode"
done
for seed in 17 209 993; do
  for mode in schedule stripe; do
    lib=$run
    if [[ $mode == stripe ]]; then lib=$run/vstripe/mix.so; fi
    name=$run/${mode}_$seed
    python "$exp/bench_dsk_cube.py" "$lib" "${name}_samples.csv" "--$mode" --check-mutation --seed "$seed" --lengths $(seq 128 128 8192) > "$name.csv"
  done
done
python "$exp/bench_dsk_cube.py" "$run" "$run/guarded_909_samples.csv" --schedule --guarded --check-mutation --seed 909 --lengths $(seq 128 128 8192) > "$run/guarded_909.csv"
python "$exp/test_dsk_tile_coverage.py"
export SGLANG_PLUGINS=sgl_cce_kda SGL_CCE_KDA_DECODE=1 HF_HUB_OFFLINE=1
for m in Kimi-K3-w4a8 GLM-5.3-Flash-w8a8; do
  python "$exp/sglang_kda_layer.py" "$MODEL_ROOT/$m" --count 16384 --drift-interval 256 > "$run/long_$m.jsonl"
  python "$exp/sglang_kda_layer.py" "$MODEL_ROOT/$m" --count 16384 --drift-interval 256 --fp32-cache > "$run/fp32_$m.jsonl"
done
python benchmark/results/cce_950dt_single/summarize.py
```
