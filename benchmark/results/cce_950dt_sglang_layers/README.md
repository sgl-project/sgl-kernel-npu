# 950DT 上的 SGLang KDA 首层与 DeepSeek Compressor

2026-12-29，基于本地提交 `4b36284`。设备 0 验证真实模型首层，设备 1 跑独立 Compressor。全程使用隔离的 Python 包和 CCE 动态库。未改已安装的服务、模型目录或生产默认后端。

## SGLang 接入和验证范围

安装了 PyPI sglang 1.0.1 的 CPython 3.12 aarch64 wheel。使用 SGLang 原生通用插件注册 KimiK3DeltaAttention.forward_pre_o_proj、Glm5NextLinearAttention.forward 与 AscendKDAAttnBackend.forward_decode 的 around hook。仅显式设置 SGL_CCE_KDA_DECODE=1 时注册。模型按原有方式检查是否已消费 sigmoid 门控。如果不支持当前形状或未收到门控，继续执行原路径。插件只覆盖 decode，未切换 target verify 的快照布局和验收提交策略。

实际执行了模型类的前向、RadixLinearAttention、ForwardContext、HybridLinearAttnBackend、AscendKDAAttnBackend 派生实例及融合核，检查了 `_k3_onorm_consumed`。单层脚本跳过分布式构造和调度，使用单层自有缓存，投影替换为单卡 BF16 linear。输入为各检查点第 1 至 32 号 token 的真实词嵌入经首层输入归一化得到的向量，逐步更新同一 BF16 KV 状态和卷积历史。Kimi 对称 INT8 QKV 权重按通道 scale 展开到 BF16，并按模型加载逻辑取 A_log 的前 96 项。GLM 首层 QKV 为 BF16。GLM 没有经过外层 mHC。该实验没有执行其他 Transformer 层、MoE、采样和投机解码。

| 插件路径 | 头数 | 输出最小余弦 | 输出最大绝对差 | 状态最大绝对差 | 分步 / CCE 层耗时 μs |
|---|---:|---:|---:|---:|---:|
| [Kimi-K3-w4a8](plugin_Kimi-K3-w4a8.jsonl) | 96 | 0.999999862 | 1.22e−4 | 9.77e−4 | 475.46 / 294.87 |
| [GLM-5.3-Flash-w8a8](plugin_GLM-5.3-Flash-w8a8.jsonl) | 64 | 0.999999775 | 6.10e−5 | 1.53e−5 | 271.67 / 103.37 |

参考为相同投影、独立 PyTorch 分步计算、BF16 状态写回与输出投影。32 步均比较层输出、BF16 递推缓存以及卷积历史，历史逐位相同。余弦在 CPU 用 FP64 计算。耗时包含输入、门控和输出投影，按每轮 16 次图回放取均值，丢弃前两轮后列出 15 轮中位数。表中的分步路径没有使用原生优化版 SGLang 服务。另有[早期 Kimi 层验证](Kimi-K3-w4a8.jsonl)及[早期 GLM 层验证](GLM-5.3-Flash-w8a8.jsonl)，当时直接挂载了实验后端。主表只引用插件入口。

**未测整模型精度、投机接受率、TPOT 或吞吐。** 共享目录中 Kimi-K3-w4a8 的 345 个权重分片约 1365.8 GiB，GLM-5.3-Flash-w8a8 的 85 个分片约 308.9 GiB。两张 950DT 合计 192 GiB HBM，容器主机内存上限 64 GiB，无法整体驻留。Kimi 配置中 num_nextn_predict_layers 为 0，未找到对应草稿权重。950PR 已有服务占用，未动用。后续整模型对比需要有足够资源且能加载对应量化格式的隔离引擎，以及一致的草稿模型或 MTP 配置。应从运行日志或 profiler 确认融合核命中后再比较。

## DeepSeek V4.1 Flash Compressor

单次混合核启动从 BF16 输入和原始拼接权重开始，FP32 投影经 FixPipe 直接送入向量核，完成两行池化、RMSNorm 与最后 8 行环形缓存更新。适用 B1，连续 BSH，H=5120，D=512，ratio=2，起点与块号均为 0。保留普通 GEMM＋CCE 路径作为对照，未加入默认分派。

先在 64 行版本中把每个 X 面板共享给两组或四组输出列。再改为 128 行，每轮同算 128 个 KV 通道和对应的 128 个 gate 通道，每个 AIV 处理 64 行。局部池化值留在 UB，集齐四个片段再做 RMSNorm。最终 `--dual` 交替使用两块 128 KiB 的 L0C 累加区，让下一个片段的乘加与上一个片段的 FixPipe 搬运重叠。L1 与 L0A/B 的双缓冲跨片段延续。

每组 3 个随机种子，每个种子预热两轮、保留 15 轮，基线和候选交替顺序。每个图内 4 次调用。下表是 45 个样本的中位数，未选取最快一轮。每组直接调用和图回放都对比输出、环形缓存。计时复用同一地址。

| S | GEMM＋CCE μs | 完整融合 μs | 加速 | 融合胜出 | 投影 TFLOP/s | 峰值占比 |
|---|---:|---:|---:|---:|---:|---:|
| 2048 | 64.643 | 108.921 | 0.593× | 0 / 45 | 197.16 | 45.58% |
| 4096 | 118.193 | 110.456 | 1.070× | 45 / 45 | 388.84 | 89.90% |
| 6144 | 172.826 | 215.378 | 0.802× | 0 / 45 | 299.12 | 69.16% |
| 8192 | 227.812 | 225.910 | 1.008× | 37 / 45 | 380.24 | 87.91% |

[种子 17](dual_17_samples.csv)、[209](dual_209_samples.csv)、[993](dual_993_samples.csv)的三组实测均为同输入。上述四种长度输出和缓存最大绝对差均为零。理论峰值沿用 [950DT 平台参数](../cce_950dt_kda_dsk/README.md) 32 × 1.65 GHz × 4096 MAC × 2 = 432.54 TFLOP/s，以 2×S×5120×1024 除以整段耗时计算。S4096 和 S8192 距上限分别还有 10.10 和 12.09 个百分点。S8192 的优势很小，不宜外推。

S2048 仅 16 个 128 行任务，S6144 有 48 个任务，32 个 Cube 无法均匀分配。尝试 [96 行](dual96.csv)后 S6144 为 191.103 μs，仍落后于 173.074 μs。[64 行](dual64.csv)在 S2048 为 87.424 μs，同样落后。保留分形状结果供后续调优。其他对照见[复用两组](reuse2.csv)、[复用四组](reuse4.csv)、[128 行](m128.csv)、[搬运重叠](overlap.csv)、[预排权重](pair.csv)和[双累加器](dual.csv)。完整原始读数见各同名 _samples.csv。

## 复现步骤

使用已安装 [Torch、torch-npu 与 CANN 编译工具](environment.txt) 的隔离环境，选择空闲卡。下列命令在仓库根目录执行。SGLang 仅安装 wheel 本体和[实测依赖](deps-pinned.txt)，沿用本机 torch-npu，未安装其 CUDA 依赖。此环境只验证了相关模块，未核验其他 SGLang 功能。[六个测试文件](tests.log)共 128 项通过。

```bash
source /usr/local/Ascend/cann/set_env.sh
work=$(mktemp -d)
export OMP_NUM_THREADS=3 TRITON_CACHE_DIR="$work/triton-cache"
bash benchmark/build_cce_verify.sh "$work/ops"
export PYTHONPATH="$work/ops:$PWD/tests/python/sgl_kernel_npu:$PWD/benchmark:${PYTHONPATH:-}"
python -m pytest -q tests/python/sgl_kernel_npu/test_{kda_target_verify,fused_kda,kda_commit,kda_sglang,mhc_post_cce,dsk_compressor}.py
python -m pip install --no-deps -t "$work/sgl" sglang==1.0.1
python -m pip install --no-deps -t "$work/deps" -r benchmark/results/cce_950dt_sglang_layers/deps-pinned.txt
python -m pip install --no-deps --no-build-isolation -t "$work/plugin" benchmark/experimental/sglang_cce_plugin
(
  export PYTHONPATH="$work/plugin:$work/sgl:$work/deps:$PYTHONPATH"
  export SGLANG_PLUGINS=sgl_cce_kda SGL_CCE_KDA_DECODE=1 HF_HUB_OFFLINE=1
  for ckpt in Kimi-K3-w4a8 GLM-5.3-Flash-w8a8; do
    python benchmark/experimental/sglang_kda_layer.py "${MODEL_ROOT}/$ckpt" --count 32 > "$work/plugin_$ckpt.jsonl"
  done
)
bash benchmark/experimental/build_dsk_cube.sh "$work/dual" --dual
for seed in 17 209 993; do
  python benchmark/experimental/bench_dsk_cube.py "$work/dual/mix.so" "$work/dual_${seed}_samples.csv" --dual --lengths 2048 4096 6144 8192 --seed "$seed"
done
```

可用同一对构建与计时参数复测其他实验版本。构建时传入的变体必须与测量脚本一致。

### 完整服务测量工具

`benchmark/experimental/sglang_kda_service.py` 只连接指定的本机回环端口。分别在相同配置的隔离基线和候选服务上测，固定提示 ID、生成长度、并发数、前缀缓存策略和草稿宽度。使用相同的 SGLang 和算子库，基线关闭 SGL_CCE_KDA_DECODE，候选开启。候选需先确认 worker 命中插件。服务需返回 output_ids 和 completion_tokens。该脚本只做了离线协议测试，未连接在用服务。

```bash
python benchmark/experimental/test_sglang_kda_service.py
python benchmark/experimental/sglang_kda_service.py prompts.json base.json --port 31000 --length 128 --concurrency 4
python benchmark/experimental/sglang_kda_service.py prompts.json candidate.json --baseline base.json --port 31000 --length 128 --concurrency 4
```

输入为非空 token ID 数组的 JSON 列表。记录逐请求输出 ID、首包延迟、去掉首包所有 token 后的客户端 TPOT、总输出 token / 墙钟秒、与基线的一致率。接受率用实际接受的草稿总数除以提案总数，缺失计数返回 null。生成一致率不能替代带标准答案的数据集测评。
