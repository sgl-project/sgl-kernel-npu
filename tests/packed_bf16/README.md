# Packed BF16 MLA on Ascend 950

These three operators use a single BF16 cache row per slot. The first 512 values
hold the normalized latent vector and the last 64 hold the rotated key. Build
from the repository root inside a compatible Ascend 950 environment with
CANN, PyTorch and TorchNPU installed.

```bash
python setup.py --arch-version 3510 --without-third-party \
    --ops packed_kv_rmsnorm_rope_cache,packed_mla_decode,packed_mla_prolog -j 3
```

When reusing a build tree with a different operator selection, add
`--make-clean`. The wheel in `output/` contains only the selected native
operators. For an application requiring additional operators, include those
operator IDs in the same build. This selection does not include sparse flash
attention or the other SGLang kernels.

## API

Import from `sgl_kernel_npu.operators.attention`. All three functions support
`impl="auto"` and `impl="ascendc"`. The underlying Torch schemas use the same
names with the `torch.ops.npu.sgl_` prefix. Existing TorchNPU calls and SGLang
dispatch are unchanged. Use contiguous inputs on one NPU, except for the
documented NZ weights and Prolog page stride.

| Function | Inputs | Result |
|---|---|---|
| `packed_kv_rmsnorm_rope_cache` | BF16 projected KV `[B,1,S,576]`, gamma, cosine, sine, INT64 flat slots, cache `[P,L,1,576]` | Updates the cache in place and returns its alias, then optional dense RoPE and latent outputs |
| `packed_mla_prolog` | MXFP8 activations and NZ projection weights, E8M0 scales, BF16 up-projection, norm and RoPE inputs, cache and INT64 slots | Updates the cache in place and returns BF16 Query and QueryRoPE, FP8 QueryNorm and E8M0 QueryNorm scales |
| `packed_mla_decode` | Separate BF16 Query `[B,1,H,512]` and QueryRoPE `[B,1,H,64]`, cache, INT32 block table, a Python list of KV lengths, scale | BF16 output `[B,1,H,512]` |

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
- The installed SDK and device runtime are required. No ops-transformer checkout,
  source overlay, TileLang package or third-party operator profile is needed
  for these three native operators.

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
python tests/packed_bf16/check_ascendc_chain.py --device "$device"
```

The example in `check_ascendc_chain.py` writes prefix rows, appends projected
tokens to the same pages, then runs single-token attention. It compares the
output with a CPU FP32 calculation on the selected rows.

## Origin

The AscendC kernels specialize the arch35 implementations of
`fused_infer_attention_score`, `mla_prolog_v3` and
`kv_rms_norm_rope_cache` from ops-transformer, based on revision
`3170f6974a94c30cefdf73f2248aa22fb97835fb` with the packed-cache changes.
The files retain their upstream notices. The CANN Open Software License
Agreement 2.0 is included in
`python/sgl_kernel_npu/sgl_kernel_npu/operators/attention/LICENSE.cann-packed-mla`.
