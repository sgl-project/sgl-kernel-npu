# 量化 Lightning 索引器

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `cann_ops_transformer_a3_int8` | 仅 A3，CANN 9.2.0 | 不支持 |
| `cann_ops_transformers_cann920` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |
| `ops_transformers_cann910` | 支持 | 支持 |

## 接口

```python
from sgl_kernel_npu.operators.indexer import quant_lightning_indexer

def quant_lightning_indexer(q, k, weights, q_scale, k_scale, topk, quant_mode, *, impl='auto', **kwargs):
    ...
```

`auto` 在 CANN 9.1 上使用旧绑定，在 9.2.x 和 9.3.x 上使用随包的 `cann_ops_transformers_cann920`。执行失败时直接返回错误。

## 说明

因果 TND 查询和 PA_BBND key；arch22 用例使用 INT8、FP16 scale/weight，arch35 用例使用 FP8、FP32 scale/weight。

`score[j] = Σ_h weights[h] × ReLU(dot(dequant(Q[h]), dequant(K[j])))`，在因果前缀中选择压缩 key 的逻辑 Top-K；并列分数可能产生不同合法顺序。

## 参数

| 参数 | 类型 | 默认值 | 约束 |
| --- | --- | --- | --- |
| q | Tensor | 必填 | [T,H,D] TND or [B,S,H,D] BSND; NPU in production |
| k | Tensor / int | 必填 | Indexer: paged [pages,page_size,1,D]; MoE: requested expert count |
| weights | Tensor | 必填 | [T,H], indexer head weights |
| q_scale | Tensor | 必填 | [T,H], query dequantization scales |
| k_scale | Tensor | 必填 | [pages,page_size,1,1], key scales |
| topk | int | 必填 | Requested number of logical compressed keys |
| quant_mode | int / str | 必填 | Indexer 1=FP8, 2=INT8; packed KV None selects SDK format |
| impl | str | 'auto' | Registered implementation; auto selects the SDK path; never falls back to torch_native. |

### 关键字参数

| 名称 | 类型 | 约束 |
| --- | --- | --- |
| cu_seqlens_q | int32 Tensor | [B+1] cumulative query offsets, required by the reference. |
| seqused_k / cmp_residual_k | int32 Tensor | [B] compressed key lengths / uncompressed residual lengths. |
| block_table | int32 Tensor | [B,max_pages] paged key mapping. |
| metadata | Tensor / ReferenceMetadata / None | Matching metadata implementation only. |
| layout_q / layout_k | str | Reference defaults TND / PA_BBND. |
| mask_mode / cmp_ratio | int | Reference defaults causal 3 / compression ratio 4. |
| return_value | int | Default 0 produces empty values; nonzero score output is 不支持 on CANN 9.1. |
| seqused_q / cu_seqlens_k / output_idx_offset / max_seqlen_q | optional vendor arguments | CANN 9.1 accepts query lengths as an alternative to cumulative offsets; non-null key offsets/output offsets are rejected. |

## 返回值

| 名称 | 类型 | 约束 |
| --- | --- | --- |
| indices | int32 Tensor | [T,1,topk] logical compressed-key positions, -1 padding. |
| values | Tensor | Optional selected scores; empty when return_value=0. |

## cann_ops_transformer_a3_int8

仅 A3、CANN 9.2.0。使用 `quant_mode=2`，Q/K 为 INT8，权重和反量化 scale 为 FP16；`PA_BBND` 的 `k_scale` 为 `[pages,page_size,1]`。不传候选参数时返回 `(indices, values)`。同时传 `candidate_topk_blocks=2048` 和 `candidate_block_size=8` 时返回 `(indices, values, blocks, lengths)`，其中 `blocks` 是 `int32 [T,1,2048]` 逻辑块号（无效项为 -1），`lengths` 是 `int32 [T,1]` 有效块数。二者一起传给[稀疏重排](quant_sparse_lightning_indexer.md)。`values` 保留 CANN 的 BF16 类型，默认是空张量。计算与[调度](quant_lightning_indexer_metadata.md)须使用相同候选参数；`auto` 仍只提供普通两返回接口。

## cann_ops_transformers_cann920

CANN 9.2.0 的 arch22 使用与上述实现同包的普通 V2 绑定；其他路径仍使用 DSV4 绑定。旧 ABI 独立注册为 `CANN 9.1`。显式指定与当前 SDK 不符的实现会在执行前报错。

## ops_transformers_cann910

Source: [ops-transformer experimental](https://gitcode.com/cann/ops-transformer/tree/6f0d3ec620b338cab4f2d00322ff2e0d141419d2/experimental/attention/quant_lightning_indexer). The kernel source is experimental ops-transformer. Its custom_ops Python/C++ bridge may be distributed from cann-recipes-infer; the implementation name records kernel provenance, not the bridge package name. The CANN 9.1 ABI conversion stays in this operator module; an initialized CANN 9.2 SDK is rejected.

## torch_native

独立 eager PyTorch 参考；仅用于正确性检查，不自动替代生产实现，也不保证图捕获。元数据描述对象不等价于原生 tiling 字节。上述参考支持域外的模式会明确拒绝。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import quant_lightning_indexer

q = torch.ones(1, 2, 128, device="npu", dtype=torch.int8)
k = torch.ones(1, 128, 1, 128, device="npu", dtype=torch.int8)
w = torch.ones(1, 2, device="npu", dtype=torch.float16)
qs = torch.ones(1, 2, device="npu", dtype=torch.float16)
ks = torch.ones(1, 128, 1, 1, device="npu", dtype=torch.float16)
i32 = lambda values: torch.tensor(values, device="npu", dtype=torch.int32)
kw = dict(cu_seqlens_q=i32([0, 1]), seqused_k=i32([1]),
          cmp_residual_k=i32([0]), block_table=i32([[0]]),
          layout_q="TND", layout_k="PA_BBND", mask_mode=3, cmp_ratio=4)
indices, values = quant_lightning_indexer(q, k, w, qs, ks, 1, 2, impl="torch_native", **kw)
```

先构建安装当前 wheel 并初始化 SDK。上例只演示接口，不能替代 NPU 精度、性能或端到端验证。

精度测试在 CPU 上执行独立 eager 参考，并在 CPU 上排序、精确比较索引集合，隔离参考 Top-K 与比较 Sort 对 NPU 执行路径的影响。性能计时仍使用原始 NPU executor。

```bash
python3 -m pytest tests/python/operators/indexer/test_quant_lightning_indexer.py \
  --impl auto --impl-ref torch_native --skip-acc-check=false --enable-perf=false -v -s -rs
```

[上游算子仓库](https://github.com/Ascend/ops-transformer)
