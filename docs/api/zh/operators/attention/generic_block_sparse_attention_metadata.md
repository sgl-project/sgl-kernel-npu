# generic_block_sparse_attention_metadata

上游接口见 CANN PyTorch 文档，分别对应 [9.2.0 随包编译的版本](https://gitcode.com/cann/ops-transformer/blob/525196cfc19a1592d307bb8e8822f67085aafac5/attention/generic_block_sparse_attention/docs/torchapi_generic_block_sparse_attention.md) 和 [9.3.0 系统版本](https://gitcode.com/cann/ops-transformer/blob/ed6e7e083ac86ef4a376cf99d106906e091cace5/attention/generic_block_sparse_attention/docs/torchapi_generic_block_sparse_attention.md)。

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `cann_ops_transformer` | 支持 | 支持 |

## 函数原型

`auto` 选择 `cann_ops_transformer`。

```python
from sgl_kernel_npu.operators.attention import generic_block_sparse_attention_metadata

def generic_block_sparse_attention_metadata(
    sparse_block_idx,
    sparse_block_count,
    num_heads_q,
    num_heads_kv,
    head_dim,
    block_shape,
    *,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    seqused_q=None,
    seqused_kv=None,
    max_seqlen_q=-1,
    max_seqlen_kv=-1,
    layout_q="TND",
    layout_kv="PA_BBND",
    layout_sparse_pattern=4,
    mask_mode=1,
    quant_mode=0,
    softmax_precision=1,
    win_left=-1,
    win_right=-1,
    residual_block_mode=0,
    is_consistent_topk=False,
    impl="auto",
):
    ...
```

## 功能说明

为 [generic_block_sparse_attention](generic_block_sparse_attention.md) 生成分工表，告诉各个核要计算哪些块。先生成一次，再把结果传给主算子的 `metadata`。

两次调用的块形状、有效块数、序列长度、布局、掩码和精度等参数要一致。分工依据发生变化时，重新生成分工表。

例如，每块 4 个 token，当前能看到 11 个 token。当 `residual_block_mode=1` 时，块号 `[0, 1]` 和计数 2 表示选中位置 0 到 7，算子会自动加上位置 8、9、10。

## 参数与返回值

所有张量位于同一设备。B 是请求数，Hq 和 Hkv 是 Q 和 KV 的头数，`Hq / Hkv` 必须是 1 到 128 的整数。普通模式下，G 是各请求的 Q 块数之和。Union 模式下，G 是为各组预留的总行数。K 是每行可存的块号个数，`K > 0`。

| 参数 | 类型和形状 | 默认值 | 说明 |
| --- | --- | --- | --- |
| sparse_block_idx | int32 `[Hkv,G,K]` | 必填 | 每个 Q 块选中的逻辑 KV 块号 |
| sparse_block_count | int32 `[Hkv,G]` | 必填 | 每行有多少个有效块号，最多 K 个 |
| num_heads_q, num_heads_kv | int | 必填 | Q 和 KV 的头数 `Hq`、`Hkv` |
| head_dim | int | 必填 | 每个头的逻辑维度 D，非量化时为 1 到 256 |
| block_shape | list[int] `[X,Y]` | 必填 | 每个 Q 块有 X 个 token，每个 KV 块有 Y 个 token |
| cu_seqlens_q, cu_seqlens_kv | int64 `[B+1]` | None | 对应的 TND 布局必传。从 0 开始的存储长度前缀和，末项为总行数。分页 KV 不传 `cu_seqlens_kv` |
| seqused_q, seqused_kv | int32 `[B]` | None | 每个请求的有效长度。BSND、BNSD 必传，TND 可选。分页 KV 必传 `seqused_kv` |
| max_seqlen_q | int | -1 | BSND、BNSD 必须填 Q 的存储长度 Sq（大于 0）。TND 可传每个请求的长度上限 |
| max_seqlen_kv | int | -1 | KV 长度上限，允许 -1 或非负数。不能代替有效长度 |
| layout_q | str | TND | Q 布局，可选 TND、BSND、BNSD |
| layout_kv | str | PA_BBND | 与 Q 相同，或分页布局 PA_BBND、PA_BNBD |
| layout_sparse_pattern | int | 4 | 只支持 4。同一 KV 头对应的 Q 头共享一组块号 |
| mask_mode | int | 1 | 0 不掩码，1 右下对齐因果掩码，3 Union。暂不支持 2 |
| quant_mode | int | 0 | 0 不量化，其他模式见[量化说明](generic_block_sparse_attention.md#quantization) |
| softmax_precision | int | 1 | 0 高精度，1 低精度。arch22 的 BF16 和所有 Union 调用必须传 0 |
| win_left, win_right | int | -1 | 预留窗口边界，均保持 -1 |
| residual_block_mode | int | 0 | 0 由块号决定是否包含尾块。1 自动补入可见的不足一块的 token，块号和计数里不要再包含它们 |
| is_consistent_topk | bool | False | 同一请求、同一 KV 头的各 Q 块是否使用相同的 TopK 上限 |
| impl | str | auto | 默认选择 `cann_ops_transformer` |

### 块号与长度

- 每行前 `sparse_block_count` 个块号必须非负、严格递增、不重复，且在可见范围内。调用方负责保证块号、计数、长度和页表的值合法。
- TND 下优先用 `seqused_q` 作为每个请求的有效 Q 长度，省略时取 `cu_seqlens_q` 相邻两项之差。
- [CANN 9.2.0 随包版本](https://gitcode.com/cann/ops-transformer/blob/525196cfc19a1592d307bb8e8822f67085aafac5/attention/generic_block_sparse_attention_metadata/docs/aclnnGenericBlockSparseAttentionMetadata.md) 在 TND 下仅当 `max_seqlen_q` 为正数时检查上限，-1 或 0 表示不检查。普通模式检查每个请求的有效 Q 长度，Union 模式检查组数。例如 9 个有效 Q，每 8 个一组，共 2 组。
- 因果模式下，KV 长度不能小于 Q 长度。第 i 个 Q 从 0 开始计数，可见长度为 `kv_len - q_len + i + 1`。
- 非量化时，普通模式 X 为 1。arch22 的 Y 为 1 到 128 之间的 2 的幂，arch35 的 Y 为 1 到 128 的整数。
- TND 下，每个请求的有效长度不能超过对应的存储长度。普通模式按 Q 的存储长度分块，补齐的 Q 也占行。
- Union 使用 `[8,Y]`、`residual_block_mode=0` 和 `is_consistent_topk=False`。主算子必须传入精确掩码。arch22 要求 `8 * Hq / Hkv <= 128`。
- Union 按请求分别将有效 Q 每 8 个分为一组，不足 8 个也算一组。总组数必须在 1 到 G 之间。块号、计数和掩码的第二维都为 G。例如两个请求分别有 9 和 3 个有效 Q，共 `2 + 1 = 3` 组。若 `G=4`，按请求顺序只使用前 3 行。

### 返回值

| 返回值 | 类型和形状 | 说明 |
| --- | --- | --- |
| metadata | int32 `[1024]` | 主算子的分工表，原样传入 |

## cann_ops_transformer 后端

CANN 9.2.0 使用随 wheel 打包的 `ops-transformer`，CANN 9.3.0 使用系统的 `cann_ops_transformer.ops`。其他版本会报错。主算子和 metadata 算子必须来自同一个包。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import generic_block_sparse_attention_metadata

ids = torch.tensor([[[0, 1]]], dtype=torch.int32, device="npu")
counts = torch.tensor([[2]], dtype=torch.int32, device="npu")
options = dict(
    cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int64, device="npu"),
    seqused_kv=torch.tensor([11], dtype=torch.int32, device="npu"),
    residual_block_mode=1,
    softmax_precision=0,
    impl="auto",
)
metadata = generic_block_sparse_attention_metadata(
    ids, counts, 3, 1, 256, [1, 4], max_seqlen_q=1, max_seqlen_kv=128, **options
)
assert metadata.shape == (1024,) and metadata.dtype == torch.int32
```
