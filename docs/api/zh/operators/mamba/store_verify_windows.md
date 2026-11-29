# store_verify_windows

写入四步推测解码各步结束后的九个卷积历史值。每个窗口从源张量的 step+1 开始。无效步写零，只原地更新中间缓存中选定的行和步。

```python
from sgl_kernel_npu.operators.mamba import store_verify_windows

store_verify_windows(source, valid, cache, width, destinations, impl="auto")
```

## 输入和输出

连续 BF16 source 为 [R,C,13]，C 是 128 的正整数倍。连续布尔 valid 有 4R 个元素。cache 为 BF16 或 FP32 的 [slots,steps,C,9]，末两维连续，steps 至少为 4。width 为 4。destinations 为 None 时写前 R 行，也可传连续的 [R] int32/int64 指定互异的有效槽位。所有张量在同一张 NPU 上，返回 None。

ARCH22 上 `auto` 默认选择 `triton`，`torch_native` 提供独立的 PyTorch 参考实现。

## 延迟样例

在一颗 ARCH22 die 上使用 CANN 9.2，输入 32 × 4 行。预热 3 次后用 NPU event 计时，七组各调用 20 次。按每次调用折算的中位数为 `auto` 172.01 µs，`torch_native` 1187.48 µs。
