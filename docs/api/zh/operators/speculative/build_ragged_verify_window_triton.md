# build_ragged_verify_window_triton

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |
| `tilelang` | 未实现 | 未实现 |
| `ascendc` | 未实现 | 未实现 |

默认 `impl="auto"` 与 `triton` 注册到同一入口。注册成功不代表所有芯片均已完成验证。

## 函数原型

```python
from sgl_kernel_npu.operators.speculative import build_ragged_verify_window_triton

def build_ragged_verify_window_triton(
    *,
    verify_lens,
    prefix_lens,
    req_pool_indices,
    req_to_token,
    draft_block_ids,
    draft_tokens,
    padded_total,
    verify_num_draft_tokens,
    impl="auto",
):
    ...
```

## 功能说明

将 DSpark compact 模式下各请求变长的 target-verify 窗口打包到长度为 `padded_total` 的扁平 `int64` NPU 缓冲区中。对每条请求 `r`，偏移 `0` 选取 `draft_block_ids[r, 0]` 作为 anchor token，偏移 `1 .. verify_lens[r] - 1` 选取 `draft_tokens[r, offset - 1]` 作为 draft token；超出 `sum(verify_lens)` 的尾部填充位在 `positions`、`verify_cache_loc`、`verify_ids` 中置 `0`，在 `window_index` 中置 `-1`。

## 参数与返回值

| 参数 | 类型 | Shape / dtype | 默认值 | 描述与约束 |
| --- | --- | --- | --- | --- |
| `verify_lens` | `torch.Tensor` | `[B]`，int32 或 int64 | 必填 | NPU 上每条请求的待验证 token 数量。 |
| `prefix_lens` | `torch.Tensor` | `[B]`，int32 或 int64 | 必填 | 每条请求的已提交前缀长度，与输入位于同一设备。 |
| `req_pool_indices` | `torch.Tensor` | `[B]`，int32 或 int64 | 必填 | 请求池行索引，用于索引 `req_to_token`。 |
| `req_to_token` | `torch.Tensor` | `[M, S]`，int32 或 int64 | 必填 | 请求到 KV 槽位映射表，内维步长须为 1。 |
| `draft_block_ids` | `torch.Tensor` | `[B, >= 1]`，int32 或 int64 | 必填 | 第 0 列为每条请求的 anchor token ID。 |
| `draft_tokens` | `torch.Tensor` | `[B, W - 1]`，int32 或 int64 | 必填 | 草稿 token ID，列数大于 0 时内维步长须为 1。 |
| `padded_total` | `int` | — | 必填 | 打包补齐后的输出长度（`>= 0`）。 |
| `verify_num_draft_tokens` | `int` | — | 必填 | 单请求完整验证窗口宽度 `W`（`>= 1`）。 |
| `impl` | `str` | — | `"auto"` | 可选 `"auto"`、`"triton"` 或 `"torch_native"`。 |

| 返回值 | 类型 | Shape / dtype | 描述 |
| --- | --- | --- | --- |
| `positions` | `torch.Tensor` | `[padded_total]`，`torch.int64` | 打包后的位置索引（尾部填充位为 `0`）。 |
| `verify_cache_loc` | `torch.Tensor` | `[padded_total]`，`torch.int64` | 打包后的 KV 槽位索引（尾部填充位为 `0`）。 |
| `verify_ids` | `torch.Tensor` | `[padded_total]`，`torch.int64` | 打包后的 anchor 与 draft token ID（尾部填充位为 `0`）。 |
| `window_index` | `torch.Tensor` | `[padded_total]`，`torch.int64` | 在 `[B, W]` 中的展平位置索引（尾部填充位为 `-1`）。 |

## triton 后端

单次 Triton kernel 启动构造全部四个输出张量，使用纯算术 `int64` 选择逻辑以兼容 NPU Triton 编译器。

## torch_native 后端

使用 `torch.cumsum`、`torch.searchsorted` 与 `torch.where` 构造完全等价的四个输出张量。
