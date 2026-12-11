# mega_moe_a3

## 定位

`mega_moe` 的 arch22（Atlas A3）自研实现，impl 名为 `ascendc_a3`，调用约定与
`cann_ops_transformer` 提供的 `mega_moe` 完全一致，见 [mega_moe](mega_moe.md)。
设置 `SGL_MEGA_MOE_A3_NATIVE=auto` 后，arch22 上 `impl="auto"` 选择本实现。

对称通信窗口仍由 `get_symm_buffer_for_mega_moe` 创建，本算子从它的 `context`
张量读取各 rank 的窗口基址。

## 适用范围

| 条件 | 要求 |
| --- | --- |
| 权重 | int8，逐专家 FRACTAL_NZ，逻辑形状 `[hidden, 2*inter]` 与 `[inter, hidden]`，无补偿 bias |
| scale | 逐通道；uint64（低 32 位为 fp32）或 fp32 |
| x | bf16 `[capacity, hidden]`，`1 <= capacity <= 1024` |
| hidden / inter | 均为 256 的倍数，`hidden <= 4096` |
| 专家数 | 全局专家数为 8 的倍数，`ep_size * num_experts * 4 <= 64 KB` |
| 激活 | `swiglu`（可带 clamp）、`swiglustep`、`swigluoai`、`situglu` |
| 窗口 | 所需字节数不超过 `ccl_buffer_size`；GLM-5.3-flash 解码形状需要约 71 MB |

不满足任一条件时抛出 `MegaMoeA3NotSupported`，`impl="auto"` 与
`impl="ascendc_a3"` 改为调用 `cann_ops_transformer` 并给出 warning。各 rank
在每种配置的第一次调用前用一次 all-reduce 对是否回退达成一致，避免部分 rank
进入集合通信后等待。

## 返回值

| 返回值 | 说明 |
| --- | --- |
| `output` | bf16 `[capacity, hidden]`；无有效路由的行全 0 |
| `expert_token_nums` | int32 `[local_experts]`，本 rank 每个专家收到的 (token, topk) 对数；路由权重为 0 的对不计入 |

## 与 provider 的数值约定

量化公式与 provider 相同：每行动态 int8，`q = rint(x * 127 / max|x|)`；
GMM 结果乘行 scale 与通道 scale；激活值以 bf16 存储后再次逐行量化。
`Exp` / `Div` 的硬件近似与 provider 的向量实现不同，逐元素结果可能有微小差异，
测试以相对误差阈值比较。

## 调试

`SGL_MEGA_MOE_A3_TIMING=1` 时，算子把各阶段的周期计数写入
`int64[16, 128]`，通过
`sgl_kernel_npu.implementation.ascendc_a3.mega_moe_a3.last_phase_cycles()`
读取。槽位含义见该函数的文档。图模式下，每种配置需要先在非图模式下调用一次。
