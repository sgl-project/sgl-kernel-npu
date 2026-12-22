# flash_attn_metadata

```python
from sgl_kernel_npu.operators.attention import flash_attn_metadata

schedule = flash_attn_metadata(num_heads_q, num_heads_kv, head_dim, **attributes)
```

在昇腾 950（arch35）上为 [flash_attn](flash_attn.md) 生成设备调度表。`auto` 选择 `cann_ops_transformer`，需要 CANN 9.2 或更新版本和兼容的 CANN Python 扩展。

传入本地 Q/KV 头数、Q/K 头维度和所需的累积长度、有效长度与长度上限。长度张量使用设备 int32。CANN 可在 Q 长度信息充足时推断批大小。生成调度表和执行注意力时，序列长度、掩码和布局应一致。调度表的大小和内容由 CANN 决定，数值测试通过实际注意力输出来验证。
