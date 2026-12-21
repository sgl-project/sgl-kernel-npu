# generic_block_sparse_attention

上游接口见 CANN PyTorch 文档，分别对应 [9.2.0 随包编译的版本](https://gitcode.com/cann/ops-transformer/blob/525196cfc19a1592d307bb8e8822f67085aafac5/attention/generic_block_sparse_attention/docs/torchapi_generic_block_sparse_attention.md) 和 [9.3.0 系统版本](https://gitcode.com/cann/ops-transformer/blob/ed6e7e083ac86ef4a376cf99d106906e091cace5/attention/generic_block_sparse_attention/docs/torchapi_generic_block_sparse_attention.md)。

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `cann_ops_transformer` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 函数原型

`auto` 选择 `cann_ops_transformer`。

```python
from sgl_kernel_npu.operators.attention import generic_block_sparse_attention

def generic_block_sparse_attention(
    q,
    k,
    v,
    sparse_block_idx,
    sparse_block_count,
    block_shape,
    *,
    metadata=None,
    attn_mask=None,
    q_dequant_scale=None,
    k_dequant_scale=None,
    v_dequant_scale=None,
    p_quant_scale=None,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    seqused_q=None,
    seqused_kv=None,
    block_table=None,
    layout_q="TND",
    layout_kv="PA_BBND",
    layout_sparse_pattern=4,
    softmax_scale=0.0,
    mask_mode=1,
    quant_mode=0,
    dst_type_max=0.0,
    softmax_precision=1,
    win_left=-1,
    win_right=-1,
    return_softmax_lse=False,
    residual_block_mode=0,
    is_consistent_topk=False,
    attention_out_dtype=None,
    impl="auto",
):
    ...
```

## 功能说明

每个 Q 块只对选中的 KV 块计算注意力。先调用 [generic_block_sparse_attention_metadata](generic_block_sparse_attention_metadata.md)，再把分工表传给主算子。

```text
scores = scale * Q @ selected_K.T + mask
output = softmax(scores) @ selected_V
lse = logsumexp(scores, dim=-1)
```

例如，每块 4 个 token，当前能看到 11 个 token。当 `residual_block_mode=1` 时，块号 `[0, 1]` 和计数 2 表示选中位置 0 到 7，算子会自动加上位置 8、9、10。

## 参数与返回值

所有张量位于同一设备。B 是请求数，Hq 和 Hkv 是 Q 和 KV 的头数，`Hq / Hkv` 必须是 1 到 128 的整数。普通模式下，G 是各请求的 Q 块数之和。Union 模式下，G 是为各组预留的总行数。K 是每行可存的块号个数，`K > 0`。

| 参数 | 类型和形状 | 默认值 | 说明 |
| --- | --- | --- | --- |
| q | Tensor | 必填 | Q，形状见下表 |
| k, v | Tensor | 必填 | K、V 的形状和类型相同，形状见下表 |
| sparse_block_idx | int32 `[Hkv,G,K]` | 必填 | 每个 Q 块选中的逻辑 KV 块号 |
| sparse_block_count | int32 `[Hkv,G]` | 必填 | 每行有多少个有效块号，最多 K 个 |
| block_shape | list[int] `[X,Y]` | 必填 | 每个 Q 块有 X 个 token，每个 KV 块有 Y 个 token |
| metadata | int32 `[1024]` | None | CANN 必传。原样传入配套的 [metadata](generic_block_sparse_attention_metadata.md) 输出 |
| attn_mask | int32 `[Hkv,G,K*Y]` | None | Union 必传，`mask_mode=0` 或 `1` 时必须为 `None`。第 i 位表示组内第 i 个 Q 能否看到该列 |
| q_dequant_scale, k_dequant_scale, v_dequant_scale | Tensor | None | Q、K、V 的反量化乘数，见量化表 |
| p_quant_scale | fp32 `[1]` | None | 概率量化乘数。模式 7 必传，模式 6 默认 16，其余省略 |
| cu_seqlens_q, cu_seqlens_kv | int64 `[B+1]` | None | 对应的 TND 布局必传。从 0 开始的存储长度前缀和，末项为总行数。分页 KV 不传 `cu_seqlens_kv` |
| seqused_q, seqused_kv | int32 `[B]` | None | 每个请求的有效长度。BSND、BNSD 必传，TND 可选。分页 KV 必传 `seqused_kv` |
| block_table | int32 `[B,max_pages]` | None | 分页 KV 必传，每行将逻辑页号映射到物理页号。其他布局省略 |
| layout_q | str | TND | Q 布局，可选 TND、BSND、BNSD |
| layout_kv | str | PA_BBND | 与 Q 相同，或分页布局 PA_BBND、PA_BNBD |
| layout_sparse_pattern | int | 4 | 只支持 4。同一 KV 头对应的 Q 头共享一组块号 |
| softmax_scale | float | 0.0 | QK 分数乘数，0 表示 `1/sqrt(D)` |
| mask_mode | int | 1 | 0 不掩码，1 右下对齐因果掩码，3 Union。暂不支持 2 |
| quant_mode | int | 0 | 0 不量化，其他模式见[量化说明](#quantization) |
| dst_type_max | float | 0.0 | 模式 4 的 CX，0 表示 6，也可指定 6 到 12。其他模式必须为 0 |
| softmax_precision | int | 1 | 0 高精度，1 低精度。arch22 的 BF16 和所有 Union 调用必须传 0 |
| win_left, win_right | int | -1 | 预留窗口边界，均保持 -1 |
| return_softmax_lse | bool | False | 是否返回注意力分数的 log-sum-exp |
| residual_block_mode | int | 0 | 0 由块号决定是否包含尾块。1 自动补入可见的不足一块的 token，块号和计数里不要再包含它们 |
| is_consistent_topk | bool | False | 同一请求、同一 KV 头的各 Q 块是否使用相同的 TopK 上限 |
| attention_out_dtype | torch.dtype | None | 量化时必须指定 FP16 或 BF16。非量化时输出类型与 Q 相同 |
| impl | str | auto | 默认选择 `cann_ops_transformer` |

### 非量化输入

Q、K、V 使用相同的 FP16 或 BF16 类型，头维度 D 为 1 到 256。T 为拼接后的总 token 数，S 为存储长度，H 取对应的 Hq 或 Hkv。P 为物理页数。

| 布局 | 形状 |
| --- | --- |
| TND | `[T,H,D]` |
| BSND / BNSD | `[B,S,H,D]` / `[B,H,S,D]` |
| PA_BBND / PA_BNBD | `[P,128,Hkv,D]` / `[P,Hkv,128,D]` |

Q 和非分页 KV 必须连续。分页 KV 只有第 0 维可以不连续。每页固定 128 个 token，与稀疏块大小 Y 无关。分页 K 和 V 的 `stride(0)` 都必须至少为 `128 * Hkv * D`，且是 `Hkv * D` 的整数倍。

### 块号与长度

- 每行前 `sparse_block_count` 个块号必须非负、严格递增、不重复，且在可见范围内。调用方负责保证块号、计数、长度和页表的值合法。
- 因果模式下，KV 长度不能小于 Q 长度。第 i 个 Q 从 0 开始计数，可见长度为 `kv_len - q_len + i + 1`。
- 非量化时，普通模式 X 为 1。arch22 的 Y 为 1 到 128 之间的 2 的幂，arch35 的 Y 为 1 到 128 的整数。
- TND 下，每个请求的有效长度不能超过对应的存储长度。普通模式按 Q 的存储长度分块，补齐的 Q 也占行。
- Union 使用 `[8,Y]`、`residual_block_mode=0` 和 `is_consistent_topk=False`。主算子必须传入精确掩码。arch22 要求 `8 * Hq / Hkv <= 128`。
- Union 按请求分别将有效 Q 每 8 个分为一组，不足 8 个也算一组。总组数必须在 1 到 G 之间。块号、计数和掩码的第二维都为 G。例如两个请求分别有 9 和 3 个有效 Q，共 `2 + 1 = 3` 组。若 `G=4`，按请求顺序只使用前 3 行。

<a name="quantization"></a>

### 量化说明

量化输入必须指定输出类型。以下列出各模式的主要差异，完整布局、尺度和舍入约束见 [CANN 量化说明](https://gitcode.com/cann/ops-transformer/blob/525196cfc19a1592d307bb8e8822f67085aafac5/attention/generic_block_sparse_attention/docs/aclnnGenericBlockSparseAttention.md)。

| quant_mode | 架构 | 输入及尺度 |
| --- | --- | --- |
| 4 | arch35 | Q/K/V 为打包的 FP4，每字节两个值，末维 `D/2`。D 为 192 或 256。Q/K 使用 E8M0 尺度，形状为 `shape[:-1] + [D/64,2]`。V 按通道缩放 |
| 5 | arch35 | FP8 E4M3，D 为 128，省略所有尺度。低精度模式仅支持 TND / PA_BBND，不输出 LSE |
| 6 | arch35 | FP8 E4M3，Q/K 使用 E8M0 尺度，形状为 `shape[:-1] + [ceil(D/64),2]`。V 按通道缩放 |
| 7 | arch22 | INT8，必须传入四个有限正 FP32 尺度张量。CANN 9.2.0 要求它们都连续。Q 为 `q.shape[:-1]`，K 在分页、TND、其他稠密布局分别为 `[P,Hkv,128]`、`[Hkv,Tkv]`、`[B,Hkv,Sk]`。V 为 `[Hkv,D]`，P 为 `[1]` |
| 8 | arch35 | FP8 Q，打包的 FP4 K/V。D 为 128，块形状 `[1,128]`。仅传 K/V 的 BF16 尺度，将 K/V 的末维替换为 8 |

模式 4、6、7、8 使用 `softmax_precision=0`。模式 4 和 6 的分页 V 尺度为 E8M0，PA_BBND 用 `[P,2,Hkv,D,2]`，PA_BNBD 用 `[P,Hkv,2,D,2]`。

### 返回值

| 返回值 | 类型和形状 | 说明 |
| --- | --- | --- |
| attention_out | FP16 / BF16 | 与 Q 布局相同，末维是逻辑维度 D |
| softmax_lse | FP32 | TND 为 `[T,Hq,1]`，BSND 和 BNSD 为 `[B,Hq,Sq,1]`。关闭时为 `[0]` |

## cann_ops_transformer 后端

CANN 9.2.0 使用随 wheel 打包的 `ops-transformer`，CANN 9.3.0 使用系统的 `cann_ops_transformer.ops`。其他版本会报错。主算子和 metadata 算子必须来自同一个包。

## torch_native 后端

独立的 FP32 参考实现，支持非量化 TND / PA_BBND、`X=1`、`mask_mode=0/1` 和两种尾块模式。每段 Q 必须全部有效。此实现忽略分工表，在主机读取长度和计数，仅用于精度对照。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import (
    generic_block_sparse_attention,
    generic_block_sparse_attention_metadata,
)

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
q = torch.randn(1, 3, 256, dtype=torch.bfloat16, device="npu")
k = torch.randn(1, 128, 1, 256, dtype=q.dtype, device="npu")
v = torch.randn_like(k)
out, lse = generic_block_sparse_attention(
    q, k, v, ids, counts, [1, 4],
    metadata=metadata,
    block_table=torch.tensor([[0]], dtype=torch.int32, device="npu"),
    **options,
)
assert out.shape == q.shape and lse.numel() == 0
```
