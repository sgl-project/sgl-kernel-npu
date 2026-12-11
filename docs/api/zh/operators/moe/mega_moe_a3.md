# mega_moe_a3

## 定位

`mega_moe` 的 arch22（Atlas A3）自研实现，impl 名为 `ascendc_a3`，调用约定与
`cann_ops_transformer` 提供的 `mega_moe` 完全一致，见 [mega_moe](mega_moe.md)。
`impl="ascendc_a3"` 直接选中本实现；设置 `SGL_MEGA_MOE_A3_NATIVE=auto` 后，
arch22 上 `impl="auto"` 也选中本实现。默认 `impl="auto"` 仍是 provider。

对称通信窗口仍由 `get_symm_buffer_for_mega_moe` 创建，本算子从它的 `context`
张量读取各 rank 的窗口基址。本算子与 provider 可以先后复用同一个 buffer，
但不可并发使用。

## 适用范围

| 条件 | 要求 |
| --- | --- |
| 权重 | int8，逐专家 FRACTAL_NZ，逻辑形状 `[hidden, 2*inter]` 与 `[inter, hidden]`，无补偿 bias |
| scale | 逐通道；uint64（低 32 位为 fp32）或 fp32 |
| x | bf16 `[capacity, hidden]`，`1 <= capacity <= 1024` |
| hidden / inter | 均为 256 的倍数，`hidden <= 4096`，`inter <= hidden` |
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
| `output` | bf16 `[capacity, hidden]`；mask 无效的行全 0 |
| `expert_token_nums` | int32 `[local_experts]`，本 rank 每个专家收到的 (token, topk) 对数 |

计数口径与 provider 一致：mask 有效且专家 id 合法的对都计入，**路由权重为 0
的对同样计入**（它在目标 rank 占一个空槽，不参与 GMM 与 combine）。按无效路由
跳过的做法会让这个返回值和 provider 不同，`tests/python/operators/moe/test_mega_moe_a3.py`
的 `edge-zero-weight` 用例专门看护这一点。

## 与 provider 的数值约定

量化公式与 provider 相同：每行动态 int8，`q = rint(x * 127 / max|x|)`；
GMM 结果乘行 scale 与通道 scale；激活值以 bf16 存储后再次逐行量化。

与 provider 唯一的算术差异是这一处 bf16 存激活：provider 直接量化 fp32 激活，
本算子先舍入到 bf16 再量化，因此第二层 GMM 的 int8 输入在最坏情况下相差 1 个
LSB，对应输出相对误差不超过 `sqrt(f)/127`（`f` 为翻转比例），叠加 bf16 输出
舍入后上限约 1%。测试按 `rel_rms <= 1e-2` 与「逐元素 `rtol=1e-2`、
`atol=5%` 参考 RMS」双重判定，见下述测试小节。

## 测试

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 python -m pytest -m extra_checks -v -s \
  tests/python/operators/moe/test_mega_moe_a3.py
```

以 provider 为精度基准，比较 `impl="ascendc_a3"` 与 `impl="cann_ops_transformer"`：

| 层次 | 内容 |
| --- | --- |
| 硬不变量（零容差） | 输出形状/dtype、无 NaN/Inf、mask 无效行严格为 0、`expert_token_nums` 与 provider 完全相等且与独立路由直方图完全相等 |
| 精度（容差判定） | 逐元素 `rtol=1e-2`、`atol=5% * provider RMS`，外加 `rel_rms <= 1e-2` |
| 性能（打印两路径时长） | 同一输入下分别测 provider 与 native 的单次调用耗时，打印 `provider us / native us / speedup`；默认只要求两条路径都测出正值，设 `SGL_MEGA_MOE_A3_MIN_SPEEDUP=<x>` 后才对加速比下门槛 |
| 无设备用例 | 量化公式、四种激活公式与编码、窗口布局（与 C++ 布局单测对上）、配置键、以及 torch 参考实现与稠密实现的等价性 |

容差可用 `SGL_MEGA_MOE_A3_TOL_RTOL`、`SGL_MEGA_MOE_A3_TOL_ATOL_RMS`、
`SGL_MEGA_MOE_A3_TOL_REL_RMS` 覆盖，默认值即上表。

## 调试

`SGL_MEGA_MOE_A3_TIMING=1` 时，算子把各阶段的周期计数写入
`int64[16, 128]`，通过
`sgl_kernel_npu.implementation.ascendc_a3.mega_moe_a3.last_phase_cycles()`
读取。槽位含义见该函数的文档。图模式下，每种配置需要先在非图模式下调用一次。
