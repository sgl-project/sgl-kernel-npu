# flash_kda

仅支持 ARCH35 推理，依赖 CANNBot DSL。`auto` 和 `cannbot_dsl` 均调用打包的 ops-transformer 实现，无需单独安装 ops-transformer。

在启用门控融合的 TND eager 推理中，本地 Host 代码校验原始调度并直接调用上游 staged 或 persistent kernel。图捕获、其他布局、已预处理的门控输入以及调度未命中时均使用上游 forward 入口。

TND 输入为连续的 BF16 Q/K [T, Hq, 128] 和 V [T, Hv, 128]。Hv 必须是 Hq 的整数倍且不超过 96。融合路径接收 BF16 或 FP32 的原始 G [T, Hv, 128] 和 beta [T, Hv]、FP32 A_log [Hv] 及可选的 FP32 dt_bias。传入原始[调度元数据](flash_kda_metadata.md)和设备端偏移，保持 cu_seqlens_cpu 为空。

返回 BF16 输出、可选 FP32 最终状态 [B, Hv, 128, 128] 和可选 BF16 分块入口状态。未请求的状态为 None。TND 下第 i 条序列第 j 块的状态索引为 `cu_seqlens[i] // 64 + i + j`，均从零开始。不要读取未使用的槽位。

CANN 9.2.0 和 9.3.0 构建配置仅在 ARCH35 上打包 FlashKDA。

在 Ascend 950 上，需单独执行 `pip install cannbot-dsl==0.8.5` 安装 DSL 运行时。0.8.0 缺少 `from_tensor` 和 `cube_fill_l1_zero`。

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
