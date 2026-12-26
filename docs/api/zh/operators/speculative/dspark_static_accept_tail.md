# dspark_static_accept_tail

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | — | 支持 |
| `torch_native` | 支持 | 支持 |

默认 `impl="auto"` 与 `triton` 注册到同一入口。注册成功不代表所有芯片均已完成验证。

## 函数原型

```python
from sgl_kernel_npu.operators.speculative import dspark_static_accept_tail

def dspark_static_accept_tail(
    *,
    candidates,
    target_predict,
    seq_lens,
    verify_lens,
    gate,
    correct_len_out,
    bonus_out,
    cap_trim_lens_out,
    commit_lens_out,
    new_seq_lens_out,
    out_tokens_out,
    simulated_correct_len=None,
    bonus_parts=None,
    gated_commit_lens_out=None,
    block_accept_lens_out=None,
    req_pool_indices=None,
    future_seq_lens_out=None,
    future_tokens_out=None,
    impl="auto",
):
    ...
```

## 功能说明

将 DSpark 静态贪心验证（static greedy verify）的尾部接收与状态更新融合为单次 kernel 启动（每条请求一个 Triton program），适配 Ascend NPU ACL Graph 捕获与重放。对每条请求 `0 .. bs - 1` 原地完成以下计算：

- 计算 draft token 与 `target_predict` 的连续匹配长度（或使用 `simulated_correct_len` 覆盖）；
- 从 `target_predict` 选取 bonus token（或在传入 `bonus_parts` 时归约分片最大值，同分取最小 token ID）；
- 计算 `commit_lens_out = correct + 1`、`cap_trim_lens_out = 0`、`new_seq_lens_out = seq_lens + commit`；
- 生成提交 token 序列写入 `out_tokens_out[:bs, :T]`；
- 可选计算门控提交长度 `min(commit, verify_lens) * gate`；
- 可选写入 `block_accept_lens_out`（等于 `commit`）；
- 可选按 `req_pool_indices` 无条件将 `new_seq` 与 `bonus` 散射写入 FutureMap 中继表 `future_seq_lens_out` 和 `future_tokens_out`。

预分配缓冲区中超出 `[:bs]` 的填充行与超出 `[:, :T]` 的填充列保持不变。

## 参数与返回值

| 参数 | 类型 | Shape / dtype | 默认值 | 描述与约束 |
| --- | --- | --- | --- | --- |
| `candidates` | `torch.Tensor` | `[bs, T]`，int32 或 int64 | 必填 | 第 0 列为 anchor、后续为 draft token，内维步长须为 1。 |
| `target_predict` | `torch.Tensor` | `[bs * T]`，int32 或 int64 | 必填 | 展平后的 target argmax token ID。 |
| `seq_lens` | `torch.Tensor` | `[>= bs]`，int32 或 int64 | 必填 | 提交前的当前序列长度。 |
| `verify_lens` | `torch.Tensor` | `[>= bs]`，int32 或 int64 | 必填 | 每条请求的待验证长度。 |
| `gate` | `torch.Tensor` | `[1]`，int32 | 必填 | 图内提交门控标志（`0` 或 `1`）。 |
| `correct_len_out` | `torch.Tensor` | `[>= bs]`，int32 或 int64 | 必填 | 输出：接收的 draft 数量（写入 `[:bs]`）。 |
| `bonus_out` | `torch.Tensor` | `[>= bs]`，int64 | 必填 | 输出：bonus token ID（写入 `[:bs]`）。 |
| `cap_trim_lens_out` | `torch.Tensor` | `[>= bs]`，int32 | 必填 | 输出：cap trim 长度（`[:bs]` 置 `0`）。 |
| `commit_lens_out` | `torch.Tensor` | `[>= bs]`，int32 | 必填 | 输出：提交长度（写入 `[:bs]`）。 |
| `new_seq_lens_out` | `torch.Tensor` | `[>= bs]`，int64 | 必填 | 输出：更新后的序列长度（写入 `[:bs]`）。 |
| `out_tokens_out` | `torch.Tensor` | `[>= bs, T]`，int64 | 必填 | 输出：提交的 token 序列，内维步长须为 1（写入 `[:bs]`）。 |
| `simulated_correct_len` | `torch.Tensor \| None` | `[1]`，int32 或 int64 | `None` | 可选：模拟接收长度覆盖值。 |
| `bonus_parts` | `tuple \| None` | `(part_val [bs, NSPLIT], part_idx [bs, NSPLIT], vocab)` | `None` | 可选：图内模拟 bonus 采样的分片最大值与索引。 |
| `gated_commit_lens_out` | `torch.Tensor \| None` | `[>= bs]`，int32 | `None` | 可选输出：门控提交长度。 |
| `block_accept_lens_out` | `torch.Tensor \| None` | `[>= bs]`，int32 | `None` | 可选输出：block 接收长度。 |
| `req_pool_indices` | `torch.Tensor \| None` | `[>= bs]`，连续 1D | `None` | 可选：FutureMap 请求池槽位索引（须与两个中继输出同时传入）。 |
| `future_seq_lens_out` | `torch.Tensor \| None` | `[M]`，连续 1D | `None` | 可选输出：FutureMap 序列长度中继表。 |
| `future_tokens_out` | `torch.Tensor \| None` | `[M]`，连续 1D | `None` | 可选输出：FutureMap bonus token 中继表。 |
| `impl` | `str` | — | `"auto"` | 可选 `"auto"`、`"triton"` 或 `"torch_native"`。 |

返回值：`None`（原地更新传入的输出缓冲区）。

## triton 后端

单次启动 `_static_accept_tail_kernel[(bs,)]`，将原有的多项独立 accept / finalize / 输出构建 / 门控与 FutureMap 散射算子融合为一个 kernel。

## torch_native 后端

纯 PyTorch 参考实现，可在 CPU 或 NPU 上产生逐比特一致的结果。

## 调用示例

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.speculative import dspark_static_accept_tail

bs, T = 4, 4
target = torch.arange(bs * T, device="npu", dtype=torch.int64)
candidates = torch.zeros((bs, T), device="npu", dtype=torch.int64)
candidates[:, 1:] = target.view(bs, T)[:, :-1]
seq_lens = torch.full((bs,), 128, device="npu", dtype=torch.int64)
verify_lens = torch.full((bs,), T, device="npu", dtype=torch.int32)
gate = torch.tensor([1], device="npu", dtype=torch.int32)

correct_len_out = torch.empty((bs,), device="npu", dtype=torch.int64)
bonus_out = torch.empty((bs,), device="npu", dtype=torch.int64)
cap_trim_lens_out = torch.empty((bs,), device="npu", dtype=torch.int32)
commit_lens_out = torch.empty((bs,), device="npu", dtype=torch.int32)
new_seq_lens_out = torch.empty((bs,), device="npu", dtype=torch.int64)
out_tokens_out = torch.empty((bs, T), device="npu", dtype=torch.int64)
gated_commit_lens_out = torch.empty((bs,), device="npu", dtype=torch.int32)

dspark_static_accept_tail(
    candidates=candidates,
    target_predict=target,
    seq_lens=seq_lens,
    verify_lens=verify_lens,
    gate=gate,
    correct_len_out=correct_len_out,
    bonus_out=bonus_out,
    cap_trim_lens_out=cap_trim_lens_out,
    commit_lens_out=commit_lens_out,
    new_seq_lens_out=new_seq_lens_out,
    out_tokens_out=out_tokens_out,
    gated_commit_lens_out=gated_commit_lens_out,
)
```
