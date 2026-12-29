# 950DT 单步 KDA 免转置递推与 DeepSeek 短序列 Compressor

2026-12-29，CANN 9.2.2，dav-3510。基线是本地 `6fce462` 的 CCE 实现。[软件环境](environment.txt)和[测试输出](final_tests.log)一并保留。独立构建的四个算子共通过 97 项测试。当前隔离环境未装 SGLang，未验证模型生成、接受率或服务吞吐。

## KDA

单次启动仍完成宽度 4 的 Conv1D、SiLU、Q/K 归一化、门控、状态递推与 gated RMSNorm。单步 KV 物理布局直接沿 V 方向做向量运算，第一遍按 K 行衰减并预测，第二遍更新状态并投影。奇偶行独立累加，减少依赖链。BF16 解码的两种布局均在向量读写时转换状态，输出投影使用舍入前的 FP32 状态。多步验证仍将输入转为 VK，保留 VK 快照契约。

| B / 本地头 | 状态和物理布局 | 旧版 μs | 本轮 μs | 倍率 |
|---|---|---:|---:|---:|
| 1 / 16 | BF16 KV | 9.680 | 3.253 | 2.976× |
| 4 / 16 | BF16 KV | 10.771 | 4.371 | 2.464× |
| 8 / 12 | BF16 KV | 18.820 | 5.919 | 3.179× |
| 1 / 12 | BF16 KV | 9.633 | 3.189 | 3.021× |
| 1 / 16 | FP32 KV | 9.942 | 3.990 | 2.492× |
| 1 / 16 | BF16 VK | 4.089 | 3.946 | 1.036× |
| 1 / 16 | FP32 VK | 4.352 | 4.396 | 0.990× |

[16 组中位数](decode.csv)与[逐轮读数](samples.csv)。H16 用 softplus，H12 用下界 −5 的门控。FP32 VK 四组慢约 0.6%–1.0%，BF16 VK 加速约 2.5%–3.8%。每组均对照独立 CPU 计算检查输出、卷积历史与状态。单测另覆盖负槽、非连续视图、连续三次变更槽号的图回放，以及验证时主状态保持不变。改变加法顺序后按原有容差验证，未要求不同归约次序逐位相同。

## DeepSeek V4.1 Flash Compressor

长度不超过 8 且所有压缩组能同时分配到 AIV 时，每组独占一个 AIV。每个请求的首组负责读取跨步前缀与更新环形缓存。最后一次迭代无需等缓存写完再启动向量操作，退出前仍有流水屏障。对 B32 S8 若[强制拆分](groups_initial.csv)，后处理慢 23.9%，[每核两组](groups_mid.csv)仍慢 9.3%。最终保留大批次整请求分配。

| B / S / 起点 | 阶段 | 旧版 μs | 本轮 μs | 倍率 |
|---|---|---:|---:|---:|
| 4 / 8 / 8192 | 后处理 | 2.534 | 1.966 | 1.289× |
| 4 / 8 / 8192 | 投影与后处理 | 9.698 | 9.083 | 1.068× |
| 4 / 8 / 7 | 后处理 | 2.925 | 1.977 | 1.479× |
| 4 / 8 / 7 | 投影与后处理 | 10.115 | 9.180 | 1.102× |
| 32 / 8 / 8192 | 投影与后处理 | 18.800 | 18.613 | 1.010× |
| 1 / 8192 / 0 | 投影与后处理 | 226.905 | 227.866 | 0.996× |

[配对结果](groups.csv)与[逐轮读数](dsk_samples.csv)。直接调用与图回放均对照旧版逐位检查输出与缓存。B1 S8192 后处理慢 1.2%，计入 GEMM 后慢 0.4%。按[上轮平台参数](../cce_950dt_kda_dsk/README.md)和 2×B×S×5120×1024 投影 FLOP 计算，227.866 μs 对应 376.97 TFLOP/s，约为 432.54 TFLOP/s 理论峰值的 87.15%，仍差 12.85 个百分点。[另一次对比分段实现](dsk.csv)为 378.25 TFLOP/s。投影仍调用 BF16 GEMM 并写 FP32 中间张量，尚未打通 Cube 直送向量核。此比值包含后处理耗时，不能据此推断 Cube 实际占用率或整模型速度。

## 复现

在隔离环境激活 torch-npu 与 triton-ascend，选空闲 950DT。从仓库根目录执行。实测 KDA 在设备 0，Compressor 在设备 1，各组基线与候选均在同一设备、同一进程交替运行。每轮还原缓存，图内连续 32 次调用，长序列 Compressor 为 4 次。去掉前两轮，记录其余 15 轮每次调用的设备事件耗时。合成数据地址重复使用。

```bash
source /usr/local/Ascend/cann/set_env.sh
export OMP_NUM_THREADS=3
work=$(mktemp -d)
mkdir "$work/old"
git archive 6fce462 csrc/cce/{fused_kda,dsk_compressor} include/cce/kda_vec.h | tar -x -C "$work/old"
bash benchmark/build_cce_verify.sh "$work/ops"
bash benchmark/build_cce_compare.sh "$work/old" "$work/kda" fused_kda
bash benchmark/build_cce_compare.sh "$work/old" "$work/dsk" dsk_compressor
export PYTHONPATH="$work/ops:$PWD/tests/python/sgl_kernel_npu:${PYTHONPATH:-}"
python -m pytest -q tests/python/sgl_kernel_npu/test_{kda_target_verify,fused_kda,mhc_post_cce,dsk_compressor}.py
python benchmark/bench_kda_layout.py "$work/kda/base.so" "$work/samples.csv"
python benchmark/bench_dsk_groups.py "$work/dsk/base.so" "$work/dsk_samples.csv"
python benchmark/bench_dsk_compressor.py
```
