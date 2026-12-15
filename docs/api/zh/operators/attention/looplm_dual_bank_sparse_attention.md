# looplm_dual_bank_sparse_attention

## 硬件支持

| 实现 | arch22 (2201) | arch35 (3510) |
| --- | --- | --- |
| `cce` | 不支持 | 支持 |
| `torch_native` | 不支持 | 支持 |

arch35 实现已在 CANN 9.2 上验证。模型精度仅在 GLM-5.4 中验证；其他模型接入时需要自行验证。

## 函数签名

```python
from sgl_kernel_npu.operators.attention import (
    build_loop_window_indices,
    looplm_dual_bank_sparse_attention,
)

def looplm_dual_bank_sparse_attention(
    query,
    query_rope,
    prefix_kv,
    prefix_kr,
    current_kv,
    current_kr,
    topk_indices,
    window_indices,
    block_table,
    actual_seq_qlen,
    actual_seq_lengths_kv,
    scale,
    *,
    impl="auto",
    current_block_table=None,
    return_stats=True,
    enable_split_k=False,
):
    ...
```

`actual_seq_qlen` 为**累积** query 长度（Ascend `actual_seq_lengths_query`
约定）：第 `b` 项是请求 `b` 的 query 行在拉平 TND buffer 中的右端点，即请求
`b` 占据 `[actual_seq_qlen[b-1], actual_seq_qlen[b])`，最后一项之后的行是
padding。SGLang 的注意力元数据本来就是这个形式；算子直接读取，不再对它做任何
元数据算子。

`return_stats=False` 时只返回 `out`（与三元组里的 `out` 逐位相同），并跳过
softmax max/sum 及其分配。

`current_block_table` 是 bank 2（current bank）自己的页表：hybrid SWA 下当前层
位于 window 子池，页号空间与全量池不同、表宽也可能不同，必须单独传入；
省略时回退为 `block_table`，仅当两个 bank 共用同一页号空间（同一个池）时正确。

`auto` 在 arch35（3510，Ascend 950）上选择 `cce`，其余架构不支持；指定
`impl="cce"` 使用融合 CCE 实现，`torch_native` 使用 PyTorch 参考实现
（仅 arch35）。原实现不可用时直接报错，不会回退到其他实现。

CCE 注册名为 `torch.ops.cce.looplm_dual_bank_sparse_attention`（三个输出）和
`torch.ops.cce.looplm_dual_bank_sparse_attention.out_only`（仅 `out`）。建议使用
上述公开函数，保留代际检查与实现选择。

## 功能说明

本算子面向 GLM loop transformer（LoopLM）的循环层注意力：后续循环槽位
（loop pass）的每个 query token 同时对两个 KV bank 做一次 softmax：

- **bank 1（prefix bank）**：配对 cycle-0 槽位所在层的分页 KV 池，按
  `topk_indices` 给出的 top-K 逻辑位置读取；
- **bank 2（current bank）**：当前层的分页 KV 池，按 `window_indices`
  给出的因果滑窗逻辑位置读取。

两个 bank 的选中 KV 做并集 softmax（V 取 latent 本身，即 absorbed MLA）：

```text
scores    = scale * (q_nope @ k_nope^T + q_rope @ k_rope^T)   # 每个选中位置
out       = softmax(scores) @ v                                # 并集上的单次 softmax
lse       = max(scores) + log(sum(exp(scores - max(scores))))
```

索引值为各请求内的逻辑 token 位置，经**各自 bank 的页表**解析为物理页：
`phys = block_table[b, i // Bs] * Bs + i % Bs`；`-1` 或超出该请求有效 KV
长度的位置被屏蔽。page id 由调用方/框架保证合法；越界 page id 只会被 clamp
到保留的 0 号行以避免越界访问，不会被 mask。bank 1 走 `block_table`（全量池），
bank 2 走 `current_block_table`（当前层所在的池，hybrid SWA 下即 window 子池）；
两者共用同一套 TND 变长元数据。

返回 `(out, softmax_max, softmax_sum)`；`softmax_max + log(softmax_sum)`
即自然对数 LSE。全部被屏蔽的行返回 `out=0`、`softmax_max=-inf`、
`softmax_sum=0`。

TND buffer 末尾允许携带 DP/graph padding 行（`t ≥ actual_seq_qlen[-1]`
的行）：所有实现都会计算这些行（读取经 clamp 保持安全）并把它们的输出
掩码为 `out=0`、`softmax_max=-inf`、`softmax_sum=0`，与全屏蔽行一致，
不会把无意义数值送入下游集合通信；调用方也可以在调用前后自行裁掉。
`actual_seq_qlen` 的数值不会在 host 侧读取（不同步，图安全）：它必须是
非递减的 int32 且最后一项不超过 `T`，这是调用方保证。

## 参数与返回值

`T` 为 TND 打包的 query token 总数，`B` 为 batch（请求数），`H` 为
query head 数，`D` 为 latent 维度（kv_lora_rank），`D_r` 为 rope 维度，
`K` 为 top-k 索引数，`W` 为滑窗宽度，`P` 为池页数，`Bs` 为页大小。

| 参数 | 形状 | 类型/默认值 | 说明 |
| --- | --- | --- | --- |
| `query` | `[T, H, D]` | BF16 | q_nope，TND 打包。 |
| `query_rope` | `[T, H, D_r]` | BF16 | q_pe。 |
| `prefix_kv` | `[P1, Bs, 1, D]` 或 fp8 `[P1, Bs, 1, 656]` | BF16，或 uint8 / `float8_e4m3fn` | bank 1 latent 分页池（PA_BSND）；fp8 时使用下方描述的打包记录。 |
| `prefix_kr` | `[P1, Bs, 1, D_r]` | BF16 | bank 1 rope 分页池；fp8 KV 时必须为空。 |
| `current_kv` | `[P2, Bs, 1, D]` 或 fp8 `[P2, Bs, 1, 656]` | BF16，或 uint8 / `float8_e4m3fn` | bank 2 latent 分页池（PA_BSND）；fp8 时使用下方描述的打包记录。 |
| `current_kr` | `[P2, Bs, 1, D_r]` | BF16 | bank 2 rope 分页池；fp8 KV 时必须为空。 |
| `topk_indices` | `[T, 1, K]` | INT32 | bank 1 逻辑位置，`-1` 屏蔽。 |
| `window_indices` | `[T, 1, W]` | INT32 | bank 2 逻辑位置（因果滑窗），`-1` 屏蔽。 |
| `block_table` | `[B, max_pages]` | INT32 | bank 1（prefix，全量池）的请求到物理页映射。 |
| `current_block_table` | `[B, max_pages_cur]` | INT32，默认同 `block_table` | bank 2（current）的页表；hybrid SWA 下为 window 子池表，表宽可不同。 |
| `actual_seq_qlen` | `[B]` | INT32 | **累积** query 长度：第 `b` 项是请求 `b` 的 TND 行右端点（`[ends[b-1], ends[b])`）；非递减，最后一项 ≤ T，其后为 padding。 |
| `actual_seq_lengths_kv` | `[B]` | INT32 | 各请求有效 KV 长度。 |
| `scale` | — | float | softmax 缩放系数，有限正数。 |
| `impl` | — | `"auto"` | 仅关键字参数：`auto`、`cce`、`torch_native`。 |
| `return_stats` | — | `True` | 仅关键字参数。`False` 时只返回 `out`，跳过 softmax max/sum。 |
| `enable_split_k` | — | `False` | 仅关键字参数。`True` 时对 decode 采用 split-K（把每个 token 的 bank-1 tile 流拆到多个 job，再用一个向量 merge kernel 合并），`False` 为原单趟形式；fp8 与 bf16 均支持，两种形式都编在各自 kernel 里。 |

fp8 KV 时，`prefix_kv` 与 `current_kv` 是 arch35 的打包记录
`[P, Bs, 1, 656]`：`[latent 512B e4m3 | rope 128B bf16 | 4 个 fp32
per-128 scale]`。`*_kr` 必须为空，CCE 后端还要求两个池使用相同的 fp8
dtype。记录的最后一维必须连续、`stride[0] == Bs * stride[1]`，行间距必须是
4 字节的正整数倍，且基地址 4B 对齐。

| 返回值 | 形状 | 类型 |
| --- | --- | --- |
| `attention_out` | `[T, H, D]` | 同 `query` |
| `softmax_max` | `[1, T, H]` | FP32（`return_stats=False` 时不返回） |
| `softmax_sum` | `[1, T, H]` | FP32（`return_stats=False` 时不返回） |

### build_loop_window_indices

```python
def build_loop_window_indices(positions, window) -> Tensor
```

由 `[T]` 的序列位置构造 `[T, 1, window]` 的因果滑窗索引（INT32）：第 j
列为 `positions[t] - (window - 1) + j`，序列起点之前的项为 `-1`。同一
forward 内所有循环层共享同一份结果：每次 forward 构造一次，逐层复用。

## CCE 后端（仅 arch35）

CCE 为融合实现：kernel 内按 bank 1（K/BN 个 tile）+ bank 2（W/BN 个
tile）的单一候选流做一次在线 softmax，无跨 bank 合并。输入范围：

| 输入/设置 | CCE 要求 |
| --- | --- |
| `query` / `query_rope` | BF16 `[T, 64, 512]` / `[T, 64, 64]`，`T >= 1`（`T = 0` 返回空张量）。 |
| KV 池 | BF16 PA_BSND `[P, Bs, 1, 512]` / `[P, Bs, 1, 64]`，两 bank 页大小一致；或 fp8 打包记录 `[P, Bs, 1, 656]`（uint8 / `float8_e4m3fn`），此时 `*_kr` 必须为空。每个池都可以是打包行的跨步视图（如 SGLang MLA 的 576 宽行）：要求最后一维连续、`stride[0] == Bs * stride[1]`，且行间距 `stride[1]` 在 bf16 时为 16 的正整数倍个元素、在 fp8 时为 4 字节的正整数倍且基地址 4B 对齐。四个池的行间距互相独立。 |
| `topk_indices` | INT32 `[T, 1, 2048]`。 |
| `window_indices` | INT32 `[T, 1, 128]`。 |
| 索引/页表/长度 | INT32，连续，基地址 32B 对齐。 |
| `scale` | 有限正数（运行时标量）。 |
| KV 长度上限 | 页表须覆盖各请求 `actual_seq_lengths_kv`；page id 与长度由调用方/框架保证（kernel 只对非法 id 做内存安全 clamp）。 |
| 反向/原地 | 仅前向。 |

超出上述范围请在调用前改用 `torch_native`。

数值口径：bf16 KV 的 softmax 采用固定参考点在线帧，参考系为该行第一个含
有效候选的 tile 的最大分数（前导全空 tile 不会把参考系退化为 0）；同一行内
分数相对该参考系超出约 88 以上时 exp 溢出（bf16 输入、scale≈1/16 下不可达）。
fp8 变体则先跑一遍额外的 gather+QK pass 求全局行 max，并以它作为 exp 参考
（与 SDK `kv_quant_sparse_flash_attention` 的语义一致），因此所有 exp 参数
都 ≤ 0，不受上述首个 tile 参考系的限制。

## torch_native 后端

`torch_native` 是独立的 PyTorch 参考实现：fp32 分数与 softmax，每个 bank
各算一个 partial attention，再用 LSE 合并两者。它仅在 arch35 上提供，
会先反量化 fp8 打包记录，并与 CCE 一样对 padding 行做输出掩码（返回
`out=0` / `softmax_max=-inf` / `softmax_sum=0`）。它是精度参考，不是
graph 兼容的回退实现。

## 调用示例

```python
import torch
from sgl_kernel_npu.operators.attention import (
    build_loop_window_indices,
    looplm_dual_bank_sparse_attention,
)

# decode：2 个请求各 1 个 query token，KV 长度 3000 / 2600
positions = torch.tensor([2999, 2599], dtype=torch.int32, device="npu")
window_indices = build_loop_window_indices(positions, 128)  # [2, 1, 128]

out, softmax_max, softmax_sum = looplm_dual_bank_sparse_attention(
    query, query_rope,            # [2, 64, 512] / [2, 64, 64] bf16
    prefix_kv, prefix_kr,         # bank 1 池 [P, 128, 1, 512] / [P, 128, 1, 64]
    current_kv, current_kr,       # bank 2 池，同上
    topk_indices,                 # [2, 1, 2048] int32
    window_indices,               # [2, 1, 128] int32
    block_table,                  # [2, max_pages] int32
    torch.tensor([1, 1], dtype=torch.int32, device="npu"),
    torch.tensor([3000, 2600], dtype=torch.int32, device="npu"),
    1.0 / 16.0,
    impl="cce",
)
lse = softmax_max + torch.log(softmax_sum)
```
