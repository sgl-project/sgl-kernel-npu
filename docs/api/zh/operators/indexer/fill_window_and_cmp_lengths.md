# fill_window_and_cmp_lengths

在 Ascend 950（ARCH35）上，`impl="auto"` 选择 `triton`，使用 `impl="torch_native"` 对照。所有张量须位于同一张 NPU 上，输出缓冲区须独立。

```python
from sgl_kernel_npu.operators.indexer import fill_window_and_cmp_lengths

fill_window_and_cmp_lengths(
    positions=positions, live_mask=live_mask, win_indices=win_indices,
    win_lengths=win_lengths, cmp_c1=c1, cmp_c2=c2, index_topk=2048,
)
```

为 DeepSeek V4.1 Prefill 准备滑动窗口和压缩长度。对位置 p，按升序写入截至 p
的最近 W 个位置，起点受可选的 floor 限制，右侧用 −1 补齐。压缩比 r 的长度为
min((p+1)//r, index_topk)，不受窗口起点影响。非活动行的长度为 0，索引全为 −1。

| 参数 | 约束 |
| --- | --- |
| positions | int32 或 int64 [T]，位置从 0 开始，p+1 在 int32 范围内 |
| win_indices | 连续 int32 [T, 1, W]，1 ≤ W ≤ 1024 |
| win_lengths | 连续 int32 [T, 1] |
| index_topk | 非负 int32 上限 |
| live_mask | 可选 bool [T]，默认全部有效 |
| floor | 可选 int32 或 int64 [T]，限制窗口起点 |
| cmp_c1、cmp_c2 | 分别为压缩比 1 和 2 的可选连续 int32 [T, 1] 输出 |
| emit_unclamped | 默认为 `False`，传 `True` 时返回原始长度 |

原地写入传入的输出张量，默认返回空字典。按需返回以已提供的压缩比为键的字典，
值为应用掩码和上限前的 int32 [T] 长度。
