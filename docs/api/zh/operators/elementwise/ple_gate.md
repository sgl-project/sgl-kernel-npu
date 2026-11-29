# ple_gate

计算 Qwen PLE 四条流的门控。键和查询分别做带权重偏移的 Gemma RMSNorm，转为 BF16 后求点积，除以 2560 的平方根，再依次做带符号平方根和 sigmoid。门控乘以 value 后得到 BF16 结果，再做一次归一化供短卷积使用。

```python
from sgl_kernel_npu.operators.elementwise import ple_gate

ple_gate(key, value, hidden, norm_key_w, norm_query_w, norm_conv_w, eps, impl="auto")
```

## 输入和输出

key、hidden 为 [R,10240]，value 为 [R,2560]，三组权重各含 10240 个元素，全部在同一张 NPU 上且为 BF16。hidden 和权重连续，key、value 的列步幅为 1。返回两个新的 [R,10240] BF16 张量，支持零行。

ARCH22 上 `auto` 默认选择 `triton`，`torch_native` 提供独立的 PyTorch 参考实现。

## 延迟样例

在一颗 ARCH22 die 上使用 CANN 9.2，输入 128 行。预热 3 次后用 NPU event 计时，七组各调用 20 次。按每次调用折算的中位数为 `auto` 78.10 µs，`torch_native` 712.39 µs。
