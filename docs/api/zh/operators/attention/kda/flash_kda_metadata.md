# flash_kda_metadata

在图捕获前为 [flash_kda](flash_kda.md) 生成 INT32 调度元数据。`auto` 和 `cannbot_dsl` 均要求 ARCH35 和 CANNBot DSL。TND 需要连续的设备端 INT32 偏移 [B+1]，从 0 严格递增至总 token 数 seqlens。

在推理模式之外创建偏移张量。同一次前向中，参数匹配的各层可复用原始张量。替换、修改或传入无版本计数的偏移或元数据时，eager 路径会重新回读并校验调度。无效调度可能触发 ValueError。

已在 Ascend 950、CANN 9.2.0 和 `cannbot-dsl==0.8.5` 上验证。0.8.0 缺少 `from_tensor` 和 `cube_fill_l1_zero`。

```python
from sgl_kernel_npu.operators.attention.kda import flash_kda_metadata

def flash_kda_metadata(
    cu_seqlens=None,
    seqused=None,
    *,
    batch_size,
    nheads_qk,
    nheads_v,
    seqlens,
    headdim_qk=128,
    headdim_v=128,
    layout="TND",
    impl="auto",
):
    ...
```
