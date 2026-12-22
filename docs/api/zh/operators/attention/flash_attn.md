# flash_attn

`auto` 和 `cann_ops_transformer` 在昇腾 950（arch35）上选择相同实现。运行需要 CANN 9.2 或更新版本，以及提供两个 FlashAttention 接口的兼容 `cann_ops_transformer` 扩展。支持的形状和布局见 [CANN 接口文档][cann]。

```python
from sgl_kernel_npu.operators.attention import flash_attn, flash_attn_metadata

# Q 使用 TND，K/V 使用 PA_BBND。
attrs = dict(
    cu_seqlens_q=cu_q,
    seqused_kv=used_kv,
    max_seqlen_q=max_q,
    mask_mode=0,
    layout_q="TND",
    layout_kv="PA_BBND",
    layout_out="TND",
)
schedule = flash_attn_metadata(num_q_heads, num_kv_heads, head_dim, **attrs)
output, lse = flash_attn(
    q, k, v, block_table=block_table, metadata=schedule,
    softmax_scale=head_dim**-0.5, **attrs,
)
```

该算子计算非量化分组查询注意力。分页模式下，页表将请求的逻辑页映射到物理 KV 缓存页。Q 累积长度和 KV 有效长度为设备上的 int32 张量。生成 [调度元数据](flash_attn_metadata.md) 和执行注意力时，长度、布局和掩码属性应一致。

返回注意力输出和 CANN 的 LSE 张量。设置 `return_softmax_lse=True` 可取得 FP32 LSE。封装直接传递张量和返回值，无额外张量复制、类型转换或设备长度回读。测试覆盖 BF16/FP16 分页 decode、BF16 因果 prefill 和变长前缀场景。

[cann]: https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/920/API/aolapi/context/ops-transformer/torchapi_flash_attn.md
