# 950DT 上 DeepSeek Compressor 的尾批拆分与 KDA 128 步回放

2026-12-29，接续 [32 步结果及模型加载方式](../cce_950dt_sglang_layers/README.md)。全部试验都在隔离目录进行。没有更改生产分发规则。硬件为两张 96 GiB 950DT，设备 1 测 Compressor，设备 0 测模型首层和回归测试。环境见 [版本与哈希](environment.txt) 和[增加分发选项后的测量脚本哈希](route.sha256)。

## Compressor

B=1，起始位置和槽位均为 0，输入为 BF16 [1,S,5120]、[1024,5120] 和 [512]，输出为 BF16 [1,S/2,512]，末 8 行投影写入 FP32 环形缓存。测量包含投影、池化、归一化和缓存更新。基线用相同输入执行 GEMM+CCE。每个种子交替计时两张图，丢弃前两轮，每轮 4 次回放，三个种子共 45 对读数。时间为分别汇总的中位数，胜场按配对时间计。每次构图后将结果与缓存填为 NaN，再回放验证覆盖。

| S | GEMM+CCE μs | 实验 μs | 加速比 | 胜场 | 投影 TFLOP/s | 峰值占比 |
|---:|---:|---:|---:|---:|---:|---:|
| 512 (N64) | 29.413 | 26.885 | 1.094× | 45/45 | 199.69 | 46.17% |
| 1024 | 43.182 | 35.837 | 1.205× | 45/45 | 299.62 | 69.27% |
| 2048 | 64.689 | 61.572 | 1.051× | 45/45 | 348.78 | 80.63% |
| 3072 | 94.669 | 87.544 | 1.081× | 45/45 | 367.96 | 85.07% |
| 4096 | 118.293 | 110.359 | 1.072× | 45/45 | 389.18 | 89.98% |
| 5120 | 147.783 | 136.915 | 1.079× | 45/45 | 392.12 | 90.66% |
| 6144 | 173.343 | 163.869 | 1.058× | 45/45 | 393.15 | 90.89% |
| 7168 | 202.293 | 190.712 | 1.061× | 45/45 | 394.11 | 91.12% |
| 8192 | 226.664 | 214.351 | 1.057× | 45/45 | 400.74 | 92.65% |

主表取 final 和 nr 文件。S2048、4096、6144、8192 三种子输出与缓存最大绝对差都为 0。其他长度存在舍入差异，按输出 rtol=0.02、atol=0.004，缓存 rtol=1e-4、atol=2e-5 检查。沿用[平台估算](../cce_950dt_kda_dsk/README.md)，32 × 1.65 GHz × 4096 MAC × 2 = 432.5376 TFLOP/s，实际投影吞吐为 2 × S × 5120 × 1024 除以整段耗时。S2048 和 S6144 还差 19.37 和 9.11 个百分点。没有硬件计数器证据表明单个流水已饱和。

### 调度和回退

- 旧版每个任务独占 128 行，S2048 和 S6144 的末批只有 16 个任务。balance 按通道分成两份，保留匹配的 KV 和 gate。chain 把 MTE、MAD 和 FixPipe 的双缓冲事件跨任务衔接，wide 一次向 L1 搬 K256，分两次 K128 送入 L0。在 S6144 上，三个阶段中位数分别为 172.238、171.289、164.797 μs。仅拆分的版本有一组种子回退。
- stripe 让每个尾任务处理 N128，narrow 用 N64。末批有 1 至 24 个行块时，每块按通道分给多个 Cube。池化按参考实现先舍入 BF16，暂存到输出，随后同一流再启动一次向量核完成尾部 RMSNorm。S2048 和 S6144 均为两次启动。S4096 和 S8192 直接在 UB 完成全部归一化，只有一次启动。
- [全长扫描](all.csv)逐个测试 128 的倍数，stripe 有 31/64 个长度更快。余下 33 个长度见汇总脚本。S128、256、1536 在 narrow 下也仅为 0.687×、0.874×、0.926×。仅按末批任务数拆分仍存在不整波的问题。早期 M64 加宽试验见 [w64](w64.csv)，S2048 需 87.560 μs，未采用。该变体在早期 chain 代码上以 DSK_ROWS=64 代替 DSK_BALANCE 编译。bal、ch、wide、str 是依次开发时的记录，sweep 是 wide 的扩展扫描。
- 仅实验客户端支持 --route。限用三种子验证过的 9 个长度，S512 用 narrow，1024 的正整数倍用 stripe。其余 55 个长度直接调用基线。[独立种子 909](route.csv) 的 path 列记录每次选择。回退行属于两次测量同一基线，波动不计为加速。以上都是算子图回放结果。

## Kimi 和 GLM

SGLang 1.0.1 插件在真实检查点首层上连续回放 128 个 token。BF16 递推状态和卷积历史跨步保留，卷积历史逐位一致。使用相同输入投影、输出投影和独立分步参考。

| 模型 | 最小输出余弦 | 输出最大绝对差 | 状态最大绝对差 | 分步 / 插件 μs |
|---|---:|---:|---:|---:|
| [Kimi-K3](plugin_Kimi-K3-w4a8.jsonl) | 0.999999699 | 0.00024414 | 0.00390625 | 476.28 / 295.58 |
| [GLM-5.3-Flash](plugin_GLM-5.3-Flash-w8a8.jsonl) | 0.999999644 | 0.00012207 | 0.00006104 | 271.64 / 103.42 |

Kimi 的最大状态差从此前 32 步的 0.000977 增至 0.00390625，GLM 从 0.0000153 增至 0.00006104。没有据此推断生成一致率。Kimi 权重约 1366 GiB，GLM 约 309 GiB，超过本机合计 192 GiB HBM 与容器 64 GiB 主机内存可容纳的规模，且没有配套的 Kimi 草稿模型。其他节点未发现匹配权重。未实测整模型精度、投机接受率、TPOT 或吞吐。

[服务客户端](../../experimental/sglang_kda_service.py) 支持 --gold answers.json，输入为按提示顺序排列的标准答案 token 前缀数组，统计逐条完整前缀匹配率。基线和候选要求相同标签、输入、预算和并发。接受率按有完整计数的请求汇总正确草稿数与提案数，缺失时为空。请同时核对 speculative_requests。仅做了[本地回环协议测试](protocol.log)，没有访问运行中的推理服务。[回归日志](tests.log)包含 128 项通过和 15 条警告。

## 复现

按[前次环境步骤](../cce_950dt_sglang_layers/README.md)在独立目录构建算子并设置 PYTHONPATH。使用空闲卡，沿用 CANN 9.2.2。KDA 首层命令将 --count 改为 128，启用同一插件。以下命令从仓库根目录运行，使用 Bash。

```bash
exp=benchmark/experimental
run=$(mktemp -d)
export PYTHONPATH="$PWD/benchmark:$PYTHONPATH"
bash "$exp/build_dsk_cube.sh" "$run/stripe" --stripe
bash "$exp/build_dsk_cube.sh" "$run/narrow" --narrow
for seed in 17 209 993; do
  python "$exp/bench_dsk_cube.py" "$run/stripe/mix.so" "$run/final_${seed}_samples.csv" --stripe --seed "$seed" --lengths 128 256 512 1024 1536 2048 3072 4096 5120 6144 7168 8192 > "$run/final_$seed.csv"
  python "$exp/bench_dsk_cube.py" "$run/narrow/mix.so" "$run/nr_${seed}_samples.csv" --narrow --seed "$seed" --lengths 128 256 512 1536 > "$run/nr_$seed.csv"
done
python "$exp/bench_dsk_cube.py" "$run/stripe/mix.so" "$run/all_samples.csv" --stripe --seed 624 --lengths $(seq 128 128 8192) > "$run/all.csv"
python "$exp/bench_dsk_cube.py" "$run/stripe/mix.so" "$run/route_samples.csv" --stripe --seed 909 --lengths $(seq 128 128 8192) --route "$run/narrow/mix.so" > "$run/route.csv"
python "$exp/test_sglang_kda_service.py"
python benchmark/results/cce_950dt_balance/summarize.py
```

最后一条命令直接读取本目录已归档的原始数据。
