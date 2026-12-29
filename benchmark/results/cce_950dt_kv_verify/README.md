# 950DT 多步 KDA 和 DeepSeek Compressor

2026-12-29。基线为本地 `330fcec`。使用隔离编译的算子库，在 950DT 设备 0 测 KDA，设备 1 测 Compressor。设备事件在同一流计时，两个版本交替执行，预热两轮后取 15 轮中位数。各对比使用同一批合成输入。未启动推理服务，未测 TPOT、接受率或端到端吞吐。

## KDA

原有 VK 快照接口保持可用。主状态和快照都使用物理 KV 布局时，各头沿 V 维载入，按 K 行累加，直接生成 KV 快照。上一时刻的 FP32 快照可能仍在写回，故先将衰减结果写入下一块 UB，再在该块更新。BF16 快照在写回时舍入，步间保留 FP32 递推。卷积、归一化、门控、递推和 gated RMSNorm 一次启动完成。不同请求必须独占写槽。

| 状态 | B / H / S | 单层验证旧 → 新 μs | 加速 | 四层提交旧 → 新 μs | 加速 |
|---|---|---:|---:|---:|---:|
| BF16 | 1 / 16 / 4 | 12.196 → 8.010 | 1.523× | 169.350 → 4.412 | 38.384× |
| BF16 | 4 / 16 / 4 | 13.711 → 9.456 | 1.450× | 169.503 → 7.021 | 24.143× |
| BF16 | 4 / 12 / 6 | 16.500 → 11.409 | 1.446× | 128.629 → 5.971 | 21.543× |
| BF16 | 8 / 12 / 8 | 36.849 → 25.156 | 1.465× | 129.956 → 9.986 | 13.014× |
| FP32 | 1 / 16 / 4 | 11.758 → 7.543 | 1.559× | 172.115 → 4.447 | 38.707× |
| FP32 | 8 / 12 / 8 | 33.835 → 23.234 | 1.456× | 133.794 → 14.659 | 9.127× |

[完整结果](run.csv)和[原始计时](run_samples.csv)。每次图回放分别含 16 次单层验证或 8 次四层提交，图外恢复输入缓存。验证基线为单核 CCE 从 KV 读主状态并写 VK 快照。四层提交基线为仓库 Triton `move_intermediate_cache_kda` 跨布局搬运接 `conv_state_rollback`，每个请求每层串行处理各头。新核让快照与主状态同布局，按层、请求和头并行提交，一次启动同时回滚卷积历史。提交测试把完全相同的快照内容铺成两种物理布局，转换在计时外完成。验收决定由外部传入。两行耗时所覆盖层数不同，不能直接相加。

[单步解码](decode.csv)及[原始数据](decode_samples.csv)显示新旧版约在 ±1.2% 内，B1/H16 BF16 KV 从 3.564 变为 3.605 μs。另一次独立验证见 [spec.csv](spec.csv) 与 [spec_samples.csv](spec_samples.csv)。

### 精度与状态

[六个测试文件](run_tests.log)合计 128 项通过，含变更元数据的图回放、跨层步长、填充、非法索引、验收后回滚、主状态只读及新旧布局。提交后的卷积缓存和状态按位比较。新增 FP32 回放样例有一个 SiLU 值距 BF16 中点不足一个 FP32 ULP，使用 FP64 计算 SiLU 后先转 FP32 再转 BF16。原有 CPU 样例继续使用 F.silu，精度阈值未变。

[独立精度审计](run_precision.csv)对每组记录相对纯 CPU 参考的最大绝对误差和超差元素数。BF16 快照全部通过。FP32 B4/H12/S6 有 171 / 7,077,888 个元素超过 rtol=1e-4、atol=1e-5，最大绝对差 0.001873。旧版和候选的超差位置相同。其他组为零。仅将参考的 SiLU 换成 NPU 上分步 exp、加、除，保留 CPU 卷积累加和递推后，所有快照通过原阈值。新旧核直接比较也通过。未声称与纯 CPU 逐位一致。

### SGLang 接入范围

对照 PyPI sglang 1.0.1 的 AscendKDAAttnBackend、kimi_k3 和 glm5_next 模型代码。检查的是 cp311 aarch64 wheel 中的 Python 源码，SHA256 为 `22fe37653d694f66d64208ffb07315b4976faa8b11e1794c431c16125c8e4b1d`。测试机 Python 3.12 的隔离环境中未安装 SGLang。测试使用模拟后端对象及真实 NPU 张量，仅验证调用约定。

显式调用 `sgl_kernel_npu.operators.attention.kda.sglang_kda.try_sglang_kda`，位置在 Ascend 后端原卷积之前。调用方须预先传递 sigmoid 门控用的 `_k3_onorm_gate`、BF16 norm_weight 和匹配模型的 eps。未获得门控、启用 ReplaySSM、延迟投影或非等长验证时返回 None。成功时标记已完成门控归一化，并在解码时调用原状态跟踪。GLM 源码中的交接条件只覆盖部分解码，验证样例检查的是显式供给门控后的形状。未安装运行时钩子。

- 输入主状态为逻辑 [L,pool,H,V,K]。物理 KV 快照通过连续 [L,scratch,S,H,K,V] 的 `transpose(-1,-2)` 视图传入。若沿用原有搬运核，必须继续使用 VK 快照。
- 每层验证传入本层视图。按 SGLang 回滚约定，将 accepted 预置为 S。验收后调用 `commit_kda(history, state, snapshots, indices, source, last_steps)`，一次处理全部层。三个索引均为 int32 [B]，最后一步从零计，负数跳过。仅支持同布局的 KV→KV 或 VK→VK。未覆盖额外跟踪槽、变长请求和 ReplaySSM。
- 仅在整个批次、所有相关层和验收路径均支持 KV 快照时选择该布局。回退到原后端前应使用其 VK 缓冲。当前 D=128，未覆盖 Kimi K3.2 的 K=64、V=128。

## DeepSeek V4.1 Flash

对照本地 ops-megakernel 的 mega_compressor。CCE 向量路径按 ratio 静态分支，两行 softmax 只计算一次 exp(min−max)，保留小概率项。单请求长序列只写一次独立环形缓存，避免等待无后续复用的写回。

- [同输入旧版对照](groups.csv)及[原始计时](dsk_samples.csv)显示 B1 S8192 后处理从 16.861 降到 16.471 μs，计入投影后从 228.249 变为 228.537 μs，慢 0.13%。B4 S8 奇数起点后处理慢 1.5%。直接调用与图回放对照旧版逐位检查输出和缓存。另有[分段对照](dsk.csv)和[第一版仅静态分支与环形缓存调整](dsk_first.csv)。
- [独立混合核](mix.csv)使用一个 Cube 和两个向量子核。每任务处理 64 行，K 分块 128，L1 和 L0 双缓冲。FP32 投影经 FixPipe 从 L0C 直接进入 UB，向量核计算池化和 RMSNorm，最后写回八行 FP32 缓存。支持 B1、起点 0、连续 BF16、ratio 2、S 为 64 的倍数且不超过 8192。仅限实验目录。S64 最大缓存绝对差 1.67e-6，S2048 和 S8192 实测输出与缓存相同。图回放前用 NaN 覆写目标验证写回。
- S8192 [串行首版](mix_serial.csv) 902.578 μs，双缓冲 449.230 μs，同时测得 GEMM＋CCE 227.081 μs。将权重预排为 [40,1024,128] 后[回退到 507.589 μs](packed.csv)，未计入打包成本。[双缓冲原始数据](mix_samples.csv)和[预打包原始数据](packed_samples.csv)可复核。S64 只有一个 Cube 任务，混合核为 107.728 μs，对照 15.245 μs。
- 沿用[平台参数](../cce_950dt_kda_dsk/README.md)，32 AIC × 1.65 GHz × 4096 MAC/周期 × 2 得到 BF16 理论峰值 432.54 TFLOP/s。按 2×S×5120×1024 除以整个算子耗时，混合核达到 191.22 TFLOP/s，即 44.21%，差 55.79 个百分点。原分离路径本轮 228.537 μs 对应 375.87 TFLOP/s，即 86.90%，差 13.10 个百分点。此口径包含向量和写回耗时，不等同于 Cube 利用率。
- 下一轮候选为跨 N 分块复用 X 面板，重叠 FixPipe、向量池化和下一块 Cube。完整 MegaMhc、MoE 与 MLA 本轮未改。

## 复现

[环境](environment.txt)为 CANN 9.2.2 和 dav-3510。激活隔离的 Python 环境，在空闲卡上从仓库根目录执行，按需选择设备。历史串行原型仅留作调优对照，以下命令复现最终双缓冲及预打包版本。

```bash
source /usr/local/Ascend/cann/set_env.sh
work=$(mktemp -d)
mkdir "$work/base"
git archive 330fcec csrc/cce/{fused_kda,dsk_compressor} include/cce/kda_vec.h | tar -x -C "$work/base"
bash benchmark/build_cce_compare.sh "$work/base" "$work/kdaold" fused_kda
bash benchmark/build_cce_compare.sh "$work/base" "$work/dskold" dsk_compressor
bash benchmark/build_cce_verify.sh "$work/ops"
export OMP_NUM_THREADS=3 TRITON_CACHE_DIR="$work/triton-cache"
export PYTHONPATH="$work/ops:$PWD/tests/python/sgl_kernel_npu:$PWD/benchmark:${PYTHONPATH:-}"
python -m pytest -q tests/python/sgl_kernel_npu/test_{kda_target_verify,fused_kda,kda_commit,kda_sglang,mhc_post_cce,dsk_compressor}.py
python benchmark/bench_kda_speculative.py "$work/kdaold/base.so" "$work/run_samples.csv" "$work/run_precision.csv"
python benchmark/bench_kda_layout.py "$work/kdaold/base.so" "$work/decode_samples.csv"
python benchmark/bench_dsk_groups.py "$work/dskold/base.so" "$work/dsk_samples.csv"
python benchmark/bench_dsk_compressor.py
bash benchmark/experimental/build_dsk_cube.sh "$work/plain"
bash benchmark/experimental/build_dsk_cube.sh "$work/packed" --packed
python benchmark/experimental/bench_dsk_cube.py "$work/plain/mix.so" "$work/mix_samples.csv"
python benchmark/experimental/bench_dsk_cube.py "$work/packed/mix.so" "$work/packed_samples.csv" --packed
```
