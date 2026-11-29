# hc_prefill_combine_norm

对四条残差流分别计算 2 × sigmoid(injection_logits / 4)，用门控乘以 block_output 并加上原残差。先舍入到 BF16，再对每条流做 RMS 归一化并乘以 1 + norm_weight。

```python
from sgl_kernel_npu.operators.hyper_conn import hc_prefill_combine_norm

hc_prefill_combine_norm(residual, block_output, injection_logits, norm_weight, eps, hc_count, impl="auto")
```

## 输入和输出

residual [R,10240]、block_output [R,2560] 为 BF16，injection_logits [R,4] 为 FP32，三者列步幅为 1。连续 BF16 的 norm_weight 可以是 2560 个共享元素或 10240 个分流元素。hc_count 为 4。所有张量在同一张 NPU 上，返回两个 [R,10240] BF16 张量，分别为残差合并结果和归一化结果。

ARCH22 上 `auto` 默认选择 `triton`，`torch_native` 提供独立的 PyTorch 参考实现。

## 延迟样例

在一颗 ARCH22 die 上使用 CANN 9.2，输入 512 行。预热 3 次后用 NPU event 计时，七组各调用 20 次。按每次调用折算的中位数为 `auto` 78.19 µs，`torch_native` 336.21 µs。
