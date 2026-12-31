# sparse_mla_with_sink

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| triton | 支持 | 支持 |
| torch_native | 支持 | 支持 |

## 函数原型

```python
from sgl_kernel_npu.operators.attention import sparse_mla_with_sink

def sparse_mla_with_sink(
    query, key, query_rope, key_rope, indices, lengths, sink, scale_value,
    *, actual_seq_lengths_query, actual_seq_lengths_kv,
    block_table=None, impl="auto",
): ...
```

默认 auto 在 arch22 和 arch35 上选择 triton。所有张量须位于同一设备。triton 要求使用 NPU，torch_native 也接受 CPU 张量。两代芯片均建议传入连续 KV。两组长度按相同的请求顺序排列。B 为请求数量。

## 功能说明

每个查询和头只读取前 lengths[t] 个有效位置。将零值向量对应的 sink[h] 加入 softmax 分母。调用方须给出已做因果过滤、去重并包含窗口的请求内逻辑位置。空行返回零。

算子本身不执行因果过滤或去重。t 表示查询行，h 表示本地查询头，i 遍历前 lengths[t] 项中的非负位置，负索引会被忽略。key_i 和 key_rope_i 分别表示位置 i 的潜向量与旋转位置编码分量。

```text
score_i = scale_value * (dot(query, key_i) + dot(query_rope, key_rope_i))
out = sum(exp(score_i) * key_i) / (exp(sink[h]) + sum(exp(score_i)))
```

## 参数与返回值

| 参数 | 类型和形状 | 说明 |
| --- | --- | --- |
| query | BF16 [T,H,512] | TND, H = 1…64 或 128 |
| key | BF16 [S,1,512] / [P,L,1,512] | 共享键值，TND 或 PA_BSND。有效查询须有非空存储。页长 L 为 16 的倍数，范围 [16,1024]。 |
| query_rope | BF16 [T,H,64] | 已旋转的查询分量 |
| key_rope | BF16 [S,1,64] / [P,L,1,64] | 与 key 布局对应的已旋转键分量 |
| indices | int32 [T,K] | 请求内逻辑位置，不能传物理槽号。 |
| lengths | int32 [T] | 有效数量，范围 [0,K]，忽略尾部填充。 |
| sink | FP32 [H] | 各头的有限 logit，使用自然对数 |
| scale_value | float | 有限的分数缩放系数 |
| actual_seq_lengths_query | int32 [B] | 累积查询结束位置，末项为 T |
| actual_seq_lengths_kv | int32 [B] | TND 传累积 KV 结束位置，分页传各请求 KV 长度 |
| block_table | int32 [B,N] / None | 逻辑页到物理页的映射，默认 None 使用 TND。 |
| impl | str | auto (默认), triton, torch_native |

**返回值**

| 类型和形状 | 说明 |
| --- | --- |
| BF16 [T,H,512] | 查询设备上执行 value 上投影之前的潜变量输出 |

SGLang 接入时，在 `_expand_dsa_sparse_indices` 之前直接传入 [T,K] 索引与 [T] 有效长度。配合 `append_window_to_topk` 时，历史前缀用请求内逻辑位置，`ragged_offsets` 传全零，使窗口也保持请求内位置。由页表统一映射一次。

## triton 后端

在 arch22 上，CANN 稀疏注意力先将中间输出舍入为 BF16。Triton 使用 FP32 乘以 sigmoid((max - sink) + log(sum))，再转为 BF16。

在 arch35 上，Triton 将请求内索引转换为物理位置。小批量直接收集数据，大批量使用 index_select。NPU 批量矩阵乘输出 FP32 分数，softmax 显式加入 sink，再用 FP32 权重对潜向量加权求和，最后转为 BF16。

## torch_native 后端

独立 PyTorch 参考实现先收集选中的键，显式拼接 sink，再以 FP32 计算 softmax 和加权值。最终舍入可能与 triton 不同。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import sparse_mla_with_sink

def bf(*shape):
    return torch.randn(*shape, dtype=torch.bfloat16, device="npu")

n = torch.tensor([128], dtype=torch.int32, device="npu")
out = sparse_mla_with_sink(
    bf(1, 8, 512), bf(128, 1, 512), bf(1, 8, 64), bf(128, 1, 64),
    torch.arange(128, dtype=torch.int32, device="npu")[None, :],
    n, torch.zeros(8, dtype=torch.float32, device="npu"), 576**-0.5,
    actual_seq_lengths_query=torch.ones_like(n), actual_seq_lengths_kv=n,
    impl="auto",
)
assert out.shape == (1, 8, 512)
```
