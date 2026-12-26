# longcat_lsa

## 硬件支持

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `ascendc` | — | ✓ |
| `torch_native` | ✓ | ✓ |

## 接口

`auto` 选择 `ascendc`。

```python
from sgl_kernel_npu.operators.indexer import longcat_lsa

def longcat_lsa(query, key, weights, pages, lengths, width, *, metadata=None, impl='auto'): ...
```

在 28 核 Ascend 950 DT 9572 上使用 CANN 9.2 的 LightningIndexerV2 设备头文件。构建命令为 `SGL_KERNEL_NPU_LONGCAT_LSA=1 python3 setup.py --arch-version 3510`。图捕获前调用 `load_longcat_lsa()`，未安装扩展时返回 False。

输入为 BF16 查询 [T,32,128]、键缓存 [P,128,1,128]、FP32 权重 [T,32]、int32 页表 [B,N] 和包含当前查询的 KV 长度 [B]。同一设备上各张量连续存储。支持 1 至 4 个请求，每请求查询宽度为 1 或 4，T = B × width。每个请求至少分配一页，并保证可见位置对应的物理页有效。可在单次前向内复用 `prepare_longcat_lsa(lengths, width)` 的结果。

输出 int32 逻辑位置 [T,2048]。保留前 16 个和最近 1024 个 token，历史候选取 1024 个，排除开头后选出 1008 个。长度不足时填 -1。分数相同的边界位置可能有多个有效结果。
