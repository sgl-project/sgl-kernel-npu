# flash_attn_metadata

```python
from sgl_kernel_npu.operators.attention import flash_attn_metadata

schedule = flash_attn_metadata(num_heads_q, num_heads_kv, head_dim, **attributes)
```

Creates the device schedule for [flash_attn](flash_attn.md) on Ascend 950 (arch35). `auto` selects `cann_ops_transformer`. This requires CANN 9.2 or newer and the compatible CANN Python extension.

Pass the local query and KV head counts, Q/K head dimension, and any applicable cumulative lengths, used lengths and length bounds. Length tensors are int32 on the NPU. The batch size can be inferred from Q length tensors when the CANN implementation has enough information. Use the same sequence lengths, masks and layouts in the consuming attention call. The output is an opaque tensor whose size and contents are determined by CANN. Numerical tests validate it through the attention output.
