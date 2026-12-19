# longcat_restore_windows

```python
from sgl_kernel_npu.operators.indexer import longcat_restore_windows

positions = longcat_restore_windows(indices, scores, visible, impl="auto")
```

On Ascend 950 (arch35), `auto` selects `ascendc`. Build with
`python3 setup.py --arch-version 3510 --ops longcat_restore_windows`.
Use `torch_native` for the PyTorch reference.

Pass contiguous LightningIndexerV2 indices (int32) and scores (float32) of shape
`[rows, 1, 1024]`, plus visible causal lengths (int32) of shape `[rows]` on the
same device. Each row must contain unique valid history candidates with finite
scores. Invalid candidates use index -1. The result is an int32 tensor of shape
`[rows, 2048]`. Up to 1040 visible tokens are emitted in sequence order. Longer
rows contain the first 16 positions, the last 1024 visible positions, and up to
1008 remaining candidates in descending score order. Tied scores may reorder.
Missing positions are padded with -1.
