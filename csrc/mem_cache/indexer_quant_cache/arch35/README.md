# Ascend 950 FP8 Indexer cache write prototype

The arch35 backend of the [packed Indexer cache operator](../README.md) writes paged FP8 keys and unrounded FP32 scales in one device launch. Run the commands below from csrc/mem_cache.

## Contract

- Use contiguous BF16 input `[T, 128]`, contiguous int32 physical slots `[T]`, and a contiguous uint8 cache `[P, 16896]` on the same Ascend 950 device. Align input and cache bases to 32 bytes. Do not alias any inputs or outputs.
- Each page contains 128 rows of 128 FP8 E4M3FN values, then 128 FP32 scales. The scale at byte `16384 + 4 * row` is the per-token unrounded scale. Each page has the original 16896 bytes. The operator has no separate scale padding in GM.
- Supply unique destination slots in `[0, P * 128)`. Use `-1` for a skipped token. The kernel guards out-of-range slots and leaves those destinations untouched. Repeated valid slots have no defined write order.
- Only the equivalent of `quant_mode="fp8", round_scale=False` is implemented here. The cache is updated in place. Keep all tensors alive on the current stream until completion and retain stable buffers during graph replay.
- The Python function forwards to the installed packed operator. Existing model calls stay on their current path.

## Build and run

Source the matching CANN environment first. Development used CANN 9.2.0 B064, torch 2.13, torch_npu 2.13 on Ascend950DT_9572. The fixed-group comparison and single-scale verification used Ascend950DT_9582. The tests require a full wheel with indexer_quant_cache and scatter_nd_update_ as references. Use the single-operator build only for compilation checks.

```bash
(cd ../.. && python3 setup.py --arch-version 3510)
python3 -m indexer_quant_cache.arch35.verify_iq8 --out correctness.jsonl
for seed in 42 43 44; do
    python3 -m indexer_quant_cache.arch35.bench_iq8 --seed "$seed" --out "timing-$seed.jsonl"
done
```

Use fresh output names for reruns. The scripts open output files in exclusive mode.

```python
from indexer_quant_cache import quant_cache_fp8_
quant_cache_fp8_(packed, x, slots)
```

## Write policies

The kernel calculates one unrounded FP32 scale per token and stores it once, at the start of an aligned 32-byte UB block. There is no second scale buffer. A single DataCopyPad call with blockCount equal to the group size, blockLen of 4 and both strides zero reads the first FP32 of each successive UB block and packs the results contiguously in GM. The layout of the cache is unchanged.

The native build uses groups of 32. All groups are independent. Grouping applies only when every destination in a full group is valid, consecutive, and in the same physical page. Any other group falls back to per-token writes. By default, inputs below one page with at most two rows per core keep their small tiles. The shared prefer_grouped hint requests group alignment whenever a full group exists. For larger inputs the launcher rounds rows per tile up to a multiple of the fixed group size and limits each tile to at most 320 rows.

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
