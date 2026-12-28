# Packed BF16 MLA on Ascend 950

These four operators use a single BF16 cache row per slot. The first 512 values
hold the normalized latent vector and the last 64 hold the rotated key. Build
from the repository root inside a compatible Ascend 950 environment with
CANN, PyTorch and TorchNPU installed.

```bash
python setup.py --arch-version 3510 --without-third-party \
    --ops packed_kv_rmsnorm_rope_cache,packed_mla_decode,packed_mla_prolog,sparse_flash_attention -j 4
```

When reusing a build tree with a different operator selection, add
`--make-clean`. The wheel in `output/` contains only the selected native
operators. For an application requiring additional operators, include those
operator IDs in the same build.

## API

Import from `sgl_kernel_npu.operators.attention`. All four functions support
`impl="auto"` and `impl="ascendc"`. The underlying Torch schemas use the same
names with the `torch.ops.npu.sgl_` prefix. Existing TorchNPU calls and SGLang
dispatch are unchanged. Use contiguous inputs on one NPU, except for the
documented NZ weights and Prolog page stride.

| Function | Inputs | Result |
|---|---|---|
| `packed_kv_rmsnorm_rope_cache` | BF16 projected KV `[B,1,S,576]`, gamma, cosine, sine, INT64 flat slots, cache `[P,L,1,576]` | Updates the cache in place and returns its alias, then optional dense RoPE and latent outputs |
| `packed_mla_prolog` | Activations, NZ projection weights and scales as listed below, BF16 key absorption weight, norm and RoPE inputs, cache and INT64 slots | Updates the cache in place and returns BF16 Query and QueryRoPE, QueryNorm and its optional scale |
| `packed_mla_decode` | Separate BF16 Query `[B,1,H,512]` and QueryRoPE `[B,1,H,64]`, cache, INT32 block table, a Python list of KV lengths, scale | BF16 output `[B,1,H,512]` |
| `sparse_flash_attention` | BF16 Query `[T,H,512]` and QueryRoPE `[T,H,64]`, shared paged cache, INT32 sparse indices, block table, query prefix sums and KV lengths, scale | BF16 output `[T,H,512]` and optional FP32 softmax maximum and sum |

- The two writers are alternative ways of generating rows. Each selected slot
  must have a single writer within a launch. Out-of-range slot IDs are skipped.
- Prolog accepts `[T,hidden]` or `[B,S,hidden]`. The supported combinations of
  hidden size, query rank and content-head dimension are `6144/2048/192` and
  `7168/1536/128`. The three projection weights use FRACTAL_NZ (format 29).
  The key absorption weight is BF16. Padding is allowed between cache pages.
- Decode uses a single KV head and 128 tokens per page. The contiguous cache
  can have shape `[P,128,576]`, `[P,128,1,576]` or `[P,1,128,576]`. Lengths
  must be positive and fit in the block table. Active block table entries
  must be valid physical page IDs. The host uses lengths when assigning work
  and choosing Flash Decode. Do not assume that changing a Python list
  changes a previously captured graph.
- For packed SFA, pass the same contiguous BF16 `[P,L,1,576]` tensor as both
  `key` and `value`. Set `layout_query="TND"`, `layout_kv="PA_BSND"`,
  `key_rope=None`, `sparse_block_size=1` and `attention_mode=2`. Use 8, 16,
  32 or 64 query heads. Keep page strides contiguous when sharing with
  Prolog. Provide logical token indices in each request. For a partial
  selection use `sparse_mode=0` with trailing `-1` entries. Mode 3 expects
  `min(visible_tokens, top_k)` valid indices per query.
- The installed SDK and device runtime are required. No ops-transformer checkout,
  source overlay, TileLang package or third-party operator profile is needed
  for these four native operators.

### Projection modes

The public API selects the specialization from the dtypes of `token_x` and
`weight_uq_qr`. The numbers below correspond to the reference operator's
`weight_quant_mode`. All four use BF16 storage for the latent and rotated key.

| Mode | X, Dq and DkvKr | UqQr | Required scales | QueryNorm | QueryNorm scale |
|---|---|---|---|---|---|
| 0 | BF16 | BF16 | None | BF16 | None |
| 1 | BF16 | INT8 | UqQr only, FP32 | INT8 | FP32, one per token |
| 2 | INT8 | INT8 | X per token, three weights per output channel, FP32 | INT8 | FP32, one per token |
| 3 | E4M3 | E4M3 | X and three weights, E8M0 per group of 32 | E4M3 | E8M0 per group of 32 |

Omit unused scales or pass `None`. INT8 input scales have shapes `[T,1]`
for activations and `[1,N]` for each matrix with N output channels.
MXFP8 scales have shapes `[T,K/32]` and `[N,K/32]` for the corresponding
reduction dimension K. Inputs are already quantized. Static INT8 activation
offsets, FP16 projections and quantized KV caches are outside this interface.

## Verification

After installing the wheel into a test environment, run the following from the
repository root. Select an available device. The Prolog comparison and the
optional cache comparison use the SDK's split-cache operators as references.

```bash
device=2
python tests/packed_bf16/check_ascendc_kv.py --device "$device" --compare-split
python tests/packed_bf16/check_ascendc_fia.py --device "$device"
python tests/packed_bf16/check_ascendc_prolog.py --device "$device"
python tests/packed_bf16/check_ascendc_prolog.py --device "$device" --deepseek --tokens 1 32 129
python tests/packed_bf16/bench_ascendc_prolog.py --device "$device" --profile ds glm \
    --modes 0 1 2 3 --tokens 1 2 4 8 16 32 64 65 96 127 128 129 256 --rounds 12 --csv graph.csv
python tests/packed_bf16/check_ascendc_chain.py --device "$device" --sfa
ASCEND_RT_VISIBLE_DEVICES="$device" python -m pytest -q tests/packed_bf16/test_sfa.py
```

The paired benchmark uses `torch_npu.npu_mla_prolog_v3` with separate caches.
It verifies all outputs and cache bytes before timing. The default timer
measures NPU events around repeated ACL graph replays, alternating the order
of the two implementations. A positive `latency_reduction_pct` means lower
latency for packed storage. Use `--check-only` to skip graph capture and timing.

The example in `check_ascendc_chain.py` writes prefix rows, appends projected
tokens to the same pages, then runs single-token attention. With `--sfa`,
both Decode and SFA read the same allocation and are checked against a CPU
FP32 calculation. The SFA tests also check sparse selections, page tails,
prefill and softmax statistics against split storage and a CPU reference.

## Origin

The packed SFA path extends the existing AscendC operator in
`csrc/attention/sparse_flash_attention`. Its Vector kernels gather selected
rows, convert ND to NZ and transfer the tiles from UB directly to L1.

The AscendC kernels specialize the arch35 implementations of
`fused_infer_attention_score`, `mla_prolog_v3` and
`kv_rms_norm_rope_cache` from ops-transformer, based on revision
`3170f6974a94c30cefdf73f2248aa22fb97835fb` with the packed-cache changes.
The files retain their upstream notices. The CANN Open Software License
Agreement 2.0 is included in
`python/sgl_kernel_npu/sgl_kernel_npu/operators/attention/LICENSE.cann-packed-mla`.
