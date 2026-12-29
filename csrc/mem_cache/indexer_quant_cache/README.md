# Packed Indexer cache

`indexer_quant_cache_packed_` dynamically quantizes each BF16 key and updates its cache slot in place. Each page stores 128 keys followed by their 128 scales.

| Device | Key | Scale | Bytes per page |
| --- | --- | --- | ---: |
| Ascend 910_93 (A3) | INT8 | FP16 | 16640 |
| Ascend 950 (A5) | FP8 E4M3FN | FP32 | 16896 |

```python
from sgl_kernel_npu.operators.mem_cache import indexer_quant_cache_packed_

indexer_quant_cache_packed_(x, slots, cache, prefer_grouped=True)
```

Use contiguous BF16 `x[T, 128]`, INT32 `slots[T]` and uint8 `cache[P, page_bytes]` on the same NPU. Keep the buffers disjoint and the bases of `x` and `cache` aligned to 32 bytes. Valid slots must be unique. Out-of-range slots are skipped.

Use `prefer_grouped=True` for contiguous prefill and the default `False` for scattered decode. Groups of 32 contiguous slots within one page allow grouped writes. Other groups use individual writes.

## Build and test

The full wheel includes this operator. To build only this operator for A3, run the following command from the repository root. For A5 use `--arch-version 3510`.

```bash
python3 setup.py --arch-version 2201 --ops indexer_quant_cache_packed --without-third-party --artifact wheel -j 6
```

After installing the wheel in a clean A3 environment, run the cache correctness and ACLGraph checks.

```bash
python3 -m pytest -q tests/python/operators/mem_cache/test_indexer_quant_cache_packed.py
```
