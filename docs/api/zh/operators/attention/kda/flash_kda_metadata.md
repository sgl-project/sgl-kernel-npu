# flash_kda_metadata

在图捕获前为 [flash_kda](flash_kda.md) 生成 INT32 调度元数据。`auto` 和 `cannbot_dsl` 均要求 ARCH35 和 CANNBot DSL。TND 需要连续的设备端 INT32 偏移 [B+1]，从 0 严格递增至总 token 数 seqlens。

## 硬件支持

| 实现 | ARCH22 | ARCH35 |
| --- | --- | --- |
| `auto` | Unsupported | Supported |
| `cannbot_dsl` | Unsupported | Supported |

## 函数签名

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

## 参数

| 名称 | 类型与形状 | 说明 |
| --- | --- | --- |
| `cu_seqlens` | `INT32 [B+1]` | NPU 上从 0 到 T 的打包偏移。 |
| `seqused` | `INT32 [B]` | 可选的实际长度，打包 TND 时留空。 |
| `batch_size` | `int` | 序列数 B。 |
| `nheads_qk` | `int` | 查询和键的头数 Hq。 |
| `nheads_v` | `int` | 值的头数 Hv，须为 Hq 的整数倍且不超过 96。 |
| `seqlens` | `int` | 打包后的总 token 数 T。 |
| `headdim_qk, headdim_v` | `int` | 均须为 128。 |
| `layout` | `str` | 打包输入使用 TND。 |
| `impl` | `str` | auto 选择 cannbot_dsl。 |

## 返回值

| 名称 | 类型与形状 | 说明 |
| --- | --- | --- |
| `metadata` | `INT32` | 设备端调度张量，原样传给 flash_kda。 |

## `cannbot_dsl`

在推理模式之外创建偏移张量。同一次前向中，参数匹配的各层可复用原始张量。替换、修改或传入无版本计数的偏移或元数据时，eager 路径会重新回读并校验调度。无效调度可能触发 ValueError。

目标环境为 Ascend 950、CANN 9.2.0 和 `cannbot-dsl==0.8.5`。0.8.0 缺少 `from_tensor` 和 `cube_fill_l1_zero`。

## 使用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention.kda import flash_kda_metadata

cu = torch.tensor([0, 64], dtype=torch.int32, device="npu")
metadata = flash_kda_metadata(cu, batch_size=1, nheads_qk=2, nheads_v=2, seqlens=64)
print(metadata.shape, metadata.dtype)
```
