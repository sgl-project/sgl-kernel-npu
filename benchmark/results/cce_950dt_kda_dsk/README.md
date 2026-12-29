# Ascend 950DT 单核 KDA 与 DeepSeek 算子实测

2026-12-29。基于本地提交 `d19793b`。测试机为 Ascend950DT_9582、CANN 9.2.2、PyTorch 2.10.0、torch-npu 2.10.0.post4、triton-ascend 3.6.0.post4。两个逻辑设备分别运行 KDA 和 DeepSeek 测试。单条数据不跨卡。

## 结论

- 完整 KDA 从原始投影结果开始，到 sigmoid 门控的 RMSNorm 输出结束。解码与固定宽度验证均为一次 CCE 启动。BF16 和 FP32 缓存都在步间使用 FP32 累加。四个测试文件共 92 项通过，包括原有 Triton 用例。检查在独立算子库上执行，未验证完整 wheel、线上模型和多卡吞吐。
- DeepSeek V4.1 Flash 压缩路径由一次 BF16 GEMM 和一个 CCE 后处理核组成。mHC 的改动覆盖四路后置混合阶段。未完成完整 MegaMhc 的前置投影与 Sinkhorn，也未覆盖整个 MLA、索引器、MegaMoE 或通信路径。没有改动外部 ops-megakernel 仓库或已有算子的默认后端。
- 下表均为 NPU 图回放中位耗时，单位为微秒。每组交替测量两种实现，丢弃前两轮，保留 15 轮。每次回放含 32 次调用，大输入按脚本减少次数。加速比为同轮基线耗时除以候选耗时。没有把合成张量的算子加速比换算成整模型速度。

## Kimi 和 GLM 的 KDA

| 状态 | B / 本地头 / 步数 | 物理布局 | 分段 | 单核 | 加速 |
|---|---|---|---:|---:|---:|
| BF16 | 1 / 16 / 1 | VK | 9.629 | 4.047 | 2.379× |
| BF16 | 4 / 16 / 1 | VK | 13.313 | 5.426 | 2.453× |
| BF16 | 4 / 16 / 4 | VK | 21.015 | 10.934 | 1.922× |
| BF16 | 8 / 12 / 8 | VK | 47.744 | 32.219 | 1.482× |
| BF16 | 1 / 16 / 4 | KV | 17.302 | 11.900 | 1.454× |
| FP32 | 1 / 16 / 4 | KV | 11.978 | 11.160 | 1.073× |

[14 组数据](kda.csv)使用自建 Triton 宽度 4 卷积、仓库 Triton kda_target_verify 和 Triton gated RMSNorm 作为分段基线。单步基线还要把临时状态复制回主池。基线只覆盖等长无填充、连续槽位、softplus 遗忘门和接受数 1。计时前校验相同输入的一次执行结果和缓存。独立 CPU 参考另测带下界的门控、非连续投影视图、负槽、变更接受长度和图回放。

[msprof 启动记录](launches.csv)截取 op_summary 的任务 ID、名称、时长和块数。B1、H16、BF16、VK、下界 −5，先运行 5 次单步解码，再运行 5 次四步验证。每次调用均只产生一个 fused_kda_kernel。该次采样与图回放基准分开。

### 调用方法

```python
from sgl_kernel_npu.operators.attention.kda import fused_kda

y = fused_kda(
    qkv, a, beta, z, conv_weight, A_log, dt_bias, norm_weight,
    conv_state, state, indices, lower_bound=-5.0, l2_eps=1e-6, impl="cce",
)

y_verify = fused_kda(
    qkv_verify, a_verify, beta_verify, z_verify, conv_weight, A_log, dt_bias, norm_weight,
    verify_conv_state, state, indices, steps=4, accepted=counts,
    snapshots=scratch, dest=scratch_ids, lower_bound=-5.0, l2_eps=1e-6, impl="cce",
)
```

- B 个请求，每个 S 步，T=B×S，P=128×本地头数。四个投影均为 BF16，形状依次为 [T,3P]、[T,P]、[T,H]、[T,P]，允许行间存在间隙。卷积权重为 [4,3P]，无偏置，归一化权重为 [128]，均为 BF16。A_log 和 dt_bias 为 FP32，分别有 H 和 P 个元素。输出为 BF16 [T,H,128]，不包含外部输入和输出投影。
- `lower_bound=None` 启用 softplus。负下界启用有界 sigmoid 遗忘门。Q/K 的归一化为 rsqrt(sum(x²)+l2_eps)，默认 1e-12。Kimi K3 参考使用 1e-6。卷积 SiLU 后和 gated RMSNorm 前保留 BF16 舍入，RMS 默认 epsilon 为 1e-5。参数须按实际 checkpoint 选择。
- 主状态为 [slots,H,V,K]，K=V=128，支持 VK 连续存储和 KV 转置视图。每个逻辑任务处理完整的一头，状态在两块 UB 之间轮换。转置路径使用 136 个 FP32 元素的行距降低访存冲突。每个有效请求独占一个可写槽。负索引输出零且不更新缓存。
- 解码原地更新主状态和 BF16 卷积历史 [slots,3,3P]。验证使用 S=1–8，历史池为 [slots,S+2,3P]，根据 max(accepted−1,0) 选择三行，写回后两行和全部新投影。主状态只读。快照为同 dtype 的独立 VK 缓冲区 [scratch,S,H,128,128]。accepted 和 dest 为 int32 [B]，有效目标不得重复，负 dest 跳过快照。调用方负责按接受结果提交状态。没有实现变长请求的打包、回滚或 ReplaySSM 接口。

## DeepSeek V4.1 Flash

参考 ops-megakernel 本地快照 564aa24 下的 mega_compressor 和 mega_mhc。单设备平台配置给出 32 个 AIC、64 个 AIV、1.65 GHz、128 MiB L2 及每 AIC 每周期 80 字节 DDR 传输率。按 BF16 Cube 每周期 4096 MAC 计算，理想峰值为 432.54 TFLOP/s，理想带宽为 4.224 TB/s。这是两种不同的上界。逻辑字节数不代表 PMU 实测 HBM 流量。

| 算子 | 形状 | 基线 | 本轮 | 加速 | 理论上限对照 |
|---|---|---:|---:|---:|---|
| Compressor | B4 S8 | 22.393 | 9.807 | 2.283× | 小输入以延迟为主 |
| Compressor | B1 S8192 | 275.560 | 227.402 | 1.212× | 377.743 TFLOP/s，87.3% |
| mHC Post | T16 D5120 | 3.974 | 2.284 | 1.740× | 小输入以延迟为主 |
| mHC Post | T2048 D5120 | 75.211 | 64.580 | 1.165× | 2.925 TB/s，69.2% |
| mHC Post | T2048 D7168 | 96.237 | 88.902 | 1.083× | 2.974 TB/s，70.4% |

[压缩对照](compressor.csv)采用相同的拼接权重和 FP32 输出 GEMM，基线用独立缓存复制、softmax、加权求和与 npu_rms_norm。S1 偶起点只更新缓存，1.013× 视为持平。有效算力仅计算 2×B×S×5120×1024 的投影 FLOP，除以两次启动合计的运行时间。该数值不能解释为 CCE 后处理核独自执行了这些乘加。

```python
from sgl_kernel_npu.operators.attention import dsk_compressor

packed = torch.cat([wkv, wgate], dim=0).contiguous()  # 权重固定时只做一次
y = dsk_compressor(x, packed, state_cache, block_ids, start_pos, gamma, cmp_ratio=2)
```

当前支持连续 BF16 [B,S,5120]，FP32 环形缓存 [blocks,8,1024]，BF16 gamma [512]，ratio 1 或 2。每行前 512 通道为 KV，后 512 通道为门控。块号、起点为连续 int32 [B]，不同请求使用独立的有效块。按请求读取有效前缀长度 floor((start_pos % ratio + S) / ratio)，其余输出为零。奇数起点配对时先读取上一次保留行，再写最后八行。没有实现压紧 TH 和每请求独立长度。

[mHC 旧版](mhc_before.csv)与[本轮](mhc.csv)均以 torch_npu.npu_mhc_post 为原生基线。T≥512 时使用多套不同地址的激活，输入输出合计至少 384 MiB，T≤128 时重复输入。逻辑流量为 T×(18D+80) 字节。前一版在 T2048 D5120 上耗时 134.375 μs。本次用独立的输入和输出双缓冲消除逐块全流水屏障，并对宽行做均分，降至 64.580 μs。单独调整缓存写入提示和 2048/3072/4096 分块无稳定综合优势。

## 复现

在隔离目录里配置支持 BF16 输入、FP32 输出 torch.mm 的 torch-npu、Triton 和 CANN。选空闲设备并从仓库根目录执行。

```bash
source /usr/local/Ascend/cann/set_env.sh
export OMP_NUM_THREADS=3
work=$(mktemp -d)
ARCH=3510 bash benchmark/build_cce_verify.sh "$work/ops"
export PYTHONPATH="$work/ops:${PYTHONPATH:-}"
python -m pytest -q tests/python/sgl_kernel_npu/test_{kda_target_verify,fused_kda,mhc_post_cce,dsk_compressor}.py
python benchmark/bench_fused_kda.py
python benchmark/bench_dsk_mhc_bandwidth.py
python benchmark/bench_dsk_compressor.py
PYTHONPATH="$PYTHONPATH:$PWD/tests/python/sgl_kernel_npu" \
  msprof --output="$work/trace" --aic-metrics=PipeUtilization \
  python benchmark/results/cce_950dt_kda_dsk/profile_kda.py
```

后续优先测试 KV 布局下免转置递推、压缩投影直接经 FixPipe 送入向量计算、完整 MegaMhc 前置投影和 Sinkhorn。端到端验证需要在隔离的 SGLang 实例对比生成 token、接受率、TPOT 和吞吐。
