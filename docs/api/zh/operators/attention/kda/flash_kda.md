# flash_kda

仅支持 ARCH35 推理，依赖 CANNBot DSL。`auto` 和 `cannbot_dsl` 均调用打包的 ops-transformer 实现，无需单独安装 ops-transformer。

## 硬件支持

| 实现 | ARCH22 | ARCH35 |
| --- | --- | --- |
| `auto` | Unsupported | Supported |
| `cannbot_dsl` | Unsupported | Supported |

## 函数签名

```python
from sgl_kernel_npu.operators.attention.kda import flash_kda

def flash_kda(
    q,
    k,
    v,
    g,
    beta,
    metadata,
    initial_state=None,
    A_log=None,
    dt_bias=None,
    cu_seqlens=None,
    cu_seqlens_cpu=None,
    seqused=None,
    *,
    scale=128**-0.5,
    output_final_state=False,
    return_intermediate_states=False,
    use_qk_l2norm_in_kernel=True,
    use_gate_in_kernel=True,
    use_beta_sigmoid_in_kernel=True,
    allow_neg_eigval=False,
    disable_recompute=False,
    lower_bound=None,
    layout="TND",
    impl="auto",
):
    ...
```

## 参数

| 名称 | 类型与形状 | 说明 |
| --- | --- | --- |
| `q, k` | `BF16 [T, Hq, 128]` | 连续的查询和键。 |
| `v` | `BF16 [T, Hv, 128]` | 连续的值。 |
| `g` | `BF16 / FP32 [T, Hv, 128]` | 门控输入。 |
| `beta` | `BF16 / FP32 [T, Hv]` | 更新权重，可在核内执行 sigmoid。 |
| `metadata` | `INT32` | 由 flash_kda_metadata 生成的调度张量。 |
| `initial_state` | `FP32 [B, Hv, 128, 128]` | 可选初始状态，值维在键维之前。 |
| `A_log` | `FP32 [Hv]` | 融合门控所需的对数衰减率。 |
| `dt_bias` | `FP32 [Hv * 128]` | 可选的展平门控偏置。 |
| `cu_seqlens_cpu` | `optional` | 设备端调度时留空。 |
| `cu_seqlens` | `INT32 [B+1]` | NPU 上从 0 到 T 的打包偏移。 |
| `seqused` | `INT32 [B]` | 可选的实际长度，打包 TND 时留空。 |
| `scale` | `float` | 查询缩放系数。 |
| `output_final_state` | `bool` | 返回各序列的最终状态。 |
| `return_intermediate_states` | `bool` | 返回各分块入口状态。 |
| `use_qk_l2norm_in_kernel` | `bool` | 在核内对查询和键做 L2 归一化。 |
| `use_gate_in_kernel` | `bool` | 在核内根据原始输入计算门控。 |
| `use_beta_sigmoid_in_kernel` | `bool` | 对 beta 应用 sigmoid。 |
| `allow_neg_eigval` | `bool` | 允许更新矩阵出现负特征值。 |
| `disable_recompute` | `bool` | 上游重计算开关，推理时保留默认值。 |
| `lower_bound` | `float / None` | 可选的门控下界。 |
| `layout` | `str` | 打包输入使用 TND。 |
| `impl` | `str` | auto 选择 cannbot_dsl。 |

## 返回值

| 名称 | 类型与形状 | 说明 |
| --- | --- | --- |
| `out` | `BF16 [T, Hv, 128]` | 注意力输出。 |
| `final_state` | `FP32 [B, Hv, 128, 128]` | 未请求时为 None。 |
| `chunk_states` | `BF16 [capacity, Hv, 128, 128]` | 带填充的分块入口状态或 None。 |

## `cannbot_dsl`

在启用门控融合的 TND eager 推理中，本地 Host 代码校验原始调度并直接调用上游 staged 或 persistent kernel。图捕获、其他布局、已预处理的门控输入以及调度未命中时均使用上游 forward 入口。

TND 输入为连续的 BF16 Q/K [T, Hq, 128] 和 V [T, Hv, 128]。Hv 必须是 Hq 的整数倍且不超过 96。融合路径接收 BF16 或 FP32 的原始 G [T, Hv, 128] 和 beta [T, Hv]、FP32 A_log [Hv] 及可选的 FP32 dt_bias。传入原始[调度元数据](flash_kda_metadata.md)和设备端偏移，保持 cu_seqlens_cpu 为空。

返回 BF16 输出、可选 FP32 最终状态 [B, Hv, 128, 128] 和可选 BF16 分块入口状态。未请求的状态为 None。TND 下第 i 条序列第 j 块的状态索引为 `cu_seqlens[i] // 64 + i + j`，均从零开始。不要读取未使用的槽位。

CANN 9.2.0 和 9.3.0 构建配置仅在 ARCH35 上打包 FlashKDA。

在 Ascend 950 上，需单独执行 `pip install cannbot-dsl==0.8.5` 安装 DSL 运行时。0.8.0 缺少 `from_tensor` 和 `cube_fill_l1_zero`。

## 使用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention.kda import flash_kda, flash_kda_metadata

cu = torch.tensor([0, 64], dtype=torch.int32, device="npu")
metadata = flash_kda_metadata(cu, batch_size=1, nheads_qk=2, nheads_v=2, seqlens=64)
q, k, v, g = torch.randn(4, 64, 2, 128, device="npu", dtype=torch.bfloat16)
beta = torch.zeros(64, 2, device="npu", dtype=torch.float32)
out, final, _ = flash_kda(
    q, k, v, g, beta, metadata,
    A_log=torch.zeros(2, device="npu", dtype=torch.float32),
    cu_seqlens=cu,
    output_final_state=True,
)
print(out.shape, final.shape)
```
