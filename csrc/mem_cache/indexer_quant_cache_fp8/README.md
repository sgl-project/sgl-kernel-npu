# Ascend 950 FP8 Indexer cache write prototype

This opt-in Ascend C kernel quantizes BF16 indexer keys and writes paged FP8 keys and FP32 scales in one device launch. It runs outside the package build and leaves the existing operator and SGLang dispatch unchanged. The Python module uses a direct stream launch through a shared library. It has no ACLNN registration or PyTorch dispatcher schema.

## Contract

- Use contiguous BF16 input `[T, 128]`, contiguous int32 physical slots `[T]`, and a contiguous uint8 cache `[P, 16896]` on the same Ascend 950 device. Align input and cache bases to 32 bytes. Do not alias any inputs or outputs.
- Each page contains 128 rows of 128 FP8 E4M3FN values, then 128 FP32 scales. The scale at byte `16384 + 4 * row` is the per-token unrounded scale. Each page has the original 16896 bytes. The operator has no separate scale padding in GM.
- Supply unique destination slots in `[0, P * 128)`. Use `-1` for a skipped token. The kernel guards out-of-range slots and leaves those destinations untouched. Repeated valid slots have no defined write order.
- Only the equivalent of `quant_mode="fp8", round_scale=False` is implemented here. The cache is updated in place. Keep all tensors alive on the current stream until completion and retain stable buffers during graph replay.
- The Python symbol is a development entry point. Build and import it explicitly. Running it does not redirect any model calls.

## Build and run

Source the matching CANN environment first. Development used CANN 9.2.0 B064, torch 2.13, torch_npu 2.13 on Ascend950DT_9572. The fixed-group comparison and single-scale verification used Ascend950DT_9582. The tests also require a working sgl_kernel_npu with indexer_quant_cache and scatter_nd_update_.

```bash
bash build.sh
python3 verify_iq8.py --out correctness.jsonl
for seed in 42 43 44; do
    python3 bench_iq8.py --seed "$seed" --out "timing-$seed.jsonl"
done
```

Use fresh output names for reruns. The scripts open output files in exclusive mode.

```python
from iq8 import quant_cache_fp8_
quant_cache_fp8_(packed, x, slots)
```

## Write policies

The kernel calculates one unrounded FP32 scale per token and stores it once, at the start of an aligned 32-byte UB block. There is no second scale buffer. A single DataCopyPad call with blockCount equal to the group size, blockLen of 4 and both strides zero reads the first FP32 of each successive UB block and packs the results contiguously in GM. The layout of the cache is unchanged.

The group size is a build-time constant. Running `bash build.sh` selects 32 by default. To override it, run a command such as `IQ8_GROUP=8 bash build.sh` and start a fresh Python process. The other supported values are 16, 64 and 128. All groups are independent. Grouping applies only when every destination in a full group is valid, consecutive, and in the same physical page. Any other group falls back to per-token writes. Inputs below one page with at most two rows per core keep their small tiles. For larger inputs the launcher rounds rows per tile up to a multiple of the fixed group size and limits each tile to at most 320 rows.

The following table uses the default group size. Counts refer to data-copy API calls and logical GM payloads.

| Policy | K for 32 eligible rows | Scale for 32 eligible rows |
| --- | --- | --- |
| 0 | 32 × 128 B | 32 × 4 B |
| 1 | 32 × 128 B | 1 × 128 B |
| 2 (default) | 1 × 4096 B | 1 × 128 B |

The compact K and scale regions are disjoint. The two grouped writes target separate GM addresses. Each row retains its own quantization scale.

## Measurement

A is separate dynamic quantization followed by scale and K scatters. D is the original fused packed IndexerQuantCache. P0 through P2 run the new kernel with the corresponding policy. P0 already includes changes to input copies, slot handling, quantization and tiling. Compare P0 with P1 to isolate the effect of grouping scale stores in this implementation. Each recorded device time uses 18 graph replays of 12 identical calls. Operators rotate between runs. Writes repeatedly target the same buffers. These numbers exclude subsequent indexer reads, Python overhead and model execution.

The verification script compares all bytes of the cache, including untouched slots, with the existing packed operator. It resets the cache after capture and before the graph replay check.
