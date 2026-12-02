# ple_window_ids

每行计算 8 个二元和 8 个三元 embedding ID。从请求历史读取当前 token 和前两个 token，遇到 EOS 时，更早的 token 按 EOS 处理。使用有符号 64 位乘法和异或生成哈希，对各 head 的词表大小取正余数后加上分区偏移。

```python
from sgl_kernel_npu.operators.embedding import ple_window_ids

ple_window_ids(contexts, request_rows, offsets, multipliers, sizes, head_offsets, eos, impl="auto")
```

## 输入和输出

contexts 为 [B,L+2] 的 int32/int64 张量，列步幅为 1。request_rows 和 offsets 是连续的 [R] 整数，指向有效请求行与 token 位置。multipliers [3]、正词表大小 sizes [16]、head_offsets [16] 均为同设备上的连续 int64 张量。返回新的 [R,16] int64 ID。

ARCH22 上 `auto` 默认选择 `triton`，`torch_native` 提供独立的 PyTorch 参考实现。

## 延迟样例

在一颗 ARCH22 die 上使用 CANN 9.2，输入 8192 行。预热 3 次后用 NPU event 计时，七组各调用 20 次。按每次调用折算的中位数为 `auto` 713.54 µs，`torch_native` 685.85 µs。
