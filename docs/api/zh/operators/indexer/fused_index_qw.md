# fused_index_qw

适用于 Ascend 950（arch35）上的 DeepSeek-V4.1。`auto` 和 `tilelang` 依赖 TileLang-Ascend。
`torch_native` 用于图外精度对比，在 CPU 上计算并将结果拷回输入所在的 NPU。

```python
from sgl_kernel_npu.operators.indexer import fused_index_qw

packed, scales, weights = fused_index_qw(
    q, cos, sin, w, weight_scale, native_weights=False, impl="auto"
)
```

| 参数 | 类型 | 形状 | 含义 |
| --- | --- | --- | --- |
| `q` | BF16 | [T,32,128] | 已投影的 Q，步长为 [R,128,1]，R ≥ 4096 |
| `cos`、`sin` | BF16 | [T,64] | 交错 RoPE 系数，每个角度连续重复两次 |
| `w` | BF16 | [T,32] | 缩放前的各头投影权重 |
| `weight_scale` | float | 标量 | 有限缩放系数 |
| `native_weights` | bool | 标量 | 为真时输出 BF16 权重，默认输出 FP32 |

所有张量均在同一 NPU 上，仅 `q` 允许非连续。支持 T 为 0。输入不会被修改。
输入应为正常 MXFP4 激活范围内的有限值。

最后 64 维按相邻两维旋转，FP32 计算后舍入为 BF16，再对全部 128 维按每 32 个元素一组量化。
每组的 E8M0 字节为组内绝对值最大值的指数域减 2，最小为 0。
用对应的 2 的整数次幂归一化后，以最近偶数舍入至 E2M1，饱和范围为 ±6，无零点。
第一个值占低四位。返回 UINT8 格式的 Q [T,32,64]、UINT8 缩放因子 [T,32,2,2] 及权重 [T,32]。
权重缩放后先舍入到 BF16，再按需转为 FP32。
