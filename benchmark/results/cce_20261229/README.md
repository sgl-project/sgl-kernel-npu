# CCE 融合算子验证记录 · 2026-12-29

源码基于 [appleinsky/sgl-kernel-npu 的 megakernel 快照](https://github.com/appleinsky/sgl-kernel-npu/tree/157a822785ecfebe2eb0f30674effb3de6c0470d)。本次只增加显式 `impl="cce"` 后端。原有 `auto` 路径不变。测试在独立编译的算子库上运行，未安装到服务环境。

## 结果与选择

| 设备 | 算子与形状 | 基线 μs | CCE μs | 基线耗时 / CCE 耗时 |
| --- | --- | ---: | ---: | ---: |
| 950DT | KDA 原始门控 B1 H16 S4 | 11.861 | 6.075 | 1.952× |
| 950DT | KDA 预激活 B1 H16 S4 | 11.151 | 6.015 | 1.854× |
| 950DT | KDA 预激活 B8 H12 S4 | 17.760 | 17.819 | 0.997× |
| 950DT | mHC T4 D4096 | 3.739 | 2.061 | 1.814× |
| 950DT | mHC T16 D4096 | 3.909 | 2.223 | 1.758× |
| 950DT | mHC T128 D7168 | 8.196 | 7.682 | 1.067× |
| 910C | mHC T4 D4096 | 9.158 | 9.175 | 0.998× |
| 910C | mHC T64 D4096 | 10.034 | 11.578 | 0.867× |
| 910C | mHC T128 D7168 | 17.741 | 20.379 | 0.871× |

950DT 上优先验证小批次 KDA 与四路 mHC。910C 上暂时保留原生路径。B 表示请求数，H 表示本地头数，S 表示每个请求的验证步数，T 表示 token 数，D 表示隐藏维度。全部 32 组对照见 [KDA 原始门控](950dt_kda_raw.csv)、[KDA 预激活](950dt_kda_preactivated.csv)、[950DT mHC](950dt_mhc.csv) 和 [910C mHC](910c_mhc.csv)。

- 950DT 使用 CANN 9.2.2、PyTorch 2.10.0、torch-npu 2.10.0.post4、triton-ascend 3.6.0.post4。KDA 和 mHC 两个测试文件共 42 项通过，其中包括原有 Triton 用例。950PR 已有 SGLang 服务，未运行基准。
- 910C 单逻辑设备使用 CANN 9.2.1、PyTorch 2.10.0、torch-npu 2.10.0.post7。mHC 测试 7 项通过。没有为此架构注册 KDA CCE。
- KDA 对照仓库 `impl="triton"`，使用打包 BF16 QKV、物理 KV 布局的 FP32 初态和独立 VK 快照。mHC 对照 `torch_npu.npu_mhc_post`，四路 BF16 激活，FP32 混合权重。两者均预热，图中连续执行 32 次，交替回放两种实现，丢弃前 2 轮，记录 15 轮 NPU Event 耗时中位数除以 32。每次使用相同的输入地址，缓存可能命中。Triton 自动调优结果随进程变化，小幅差异需复测。
- 本记录只衡量合成输入上的图回放。未测整模型吞吐、首 token 耗时、逐 token 生成一致性或多卡通信。未验证全量 wheel 构建或接入生产服务。

## 实现与限制

`kda_target_verify` 用一次 AIV 启动完成 Q/K 归一化、门控、逐通道衰减、delta 更新、投影与快照。片上保存两块 FP32 状态，MTE3 写回可与下一步递推重叠。转置初态按带 32 字节填充的分块加载。分块随实际核心数和请求头数调整。B1 H12 S8 预激活测试中，避免第二波不足半数的任务后，耗时从 10.82 降到约 7.6 μs。B8 H12 S4 改为三波完整分块后从 21.03 降到约 17.8 μs。

KDA 当前限等头数、K=V=128、步数 1–8、BF16 QKV、FP32 门控与状态。预激活和原始门控均支持。未融合卷积、末端 gated RMSNorm、跨层 TP 和状态提交。参考 [vLLM-Ascend PR 6](https://github.com/GML-Ascend/vllm-ascend/pull/6) 的精度风险，保留原有外部精度边界。测试覆盖 CPU 递推、逐步快照、负槽、未写区域、只读初态、零与接近零的范数、图回放时更新槽位。

`mhc_post_dpskv4` 对每个通道复用四路残差与层输出，一次合并矩阵混合和门控加法。950 上通过 SIMD VF 在寄存器内累加。910C 上使用 dav-2201 向量指令，复用单个 FP32 累加区以容纳 4096 通道。910C 的 T128 D7168 从 2048 通道分块的 21.50 μs 改善到 20.38 μs，仍慢于原生。扩大 grid 的实验没有带来稳定收益。参考 [CANN ops-megakernel](https://gitcode.com/cann/ops-megakernel) 的本地快照 564aa24 选择融合边界。

## 复现

在仓库根目录使用已配置的 PyTorch、torch-npu、pytest 和 CANN。KDA 对照还需 triton-ascend。确认目标逻辑设备空闲，用 `ASCEND_RT_VISIBLE_DEVICES` 选择该设备。下面的临时构建只包含本次算子，使用新目录，避免覆盖现有安装。

```bash
source /usr/local/Ascend/cann/set_env.sh
export OMP_NUM_THREADS=3
work=$(mktemp -d)
ARCH=3510 bash benchmark/build_cce_verify.sh "$work/ops"
export PYTHONPATH="$work/ops:${PYTHONPATH:-}"
python -m pytest -q tests/python/sgl_kernel_npu/test_{kda_target_verify,mhc_post_cce}.py
python benchmark/bench_kda_verify.py
python benchmark/bench_kda_verify.py --raw
python benchmark/bench_mhc_post.py
```

910C 使用 `ARCH=2201` 构建，只执行 `test_mhc_post_cce.py` 和 `bench_mhc_post.py`。生产代码可从 `sgl_kernel_npu.operators.attention.kda` 和 `sgl_kernel_npu.operators.hyper_conn` 分别导入对应函数，在满足输入约束时传入 `impl="cce"`。

## 后续验证

1. 对 910C 采集向量、标量与搬运管线占比，比较权重广播和双缓冲方案。优先消除 T64 和 T128 回退。
2. 在 950PR 空闲时复测 56 AIV 下的分块。对 KDA 增加 BF16 状态、分组头和实际模型布局的验证。
3. 在隔离实例上核对 SGLang 的 KDA、mHC 调用点并进行逐 token 对比，再用服务剖析选择 MoE、稀疏注意力或卷积的下一处融合。
