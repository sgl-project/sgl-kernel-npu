# AscendC W8A8 output projection and TP AllReduce

This A3 operator combines activation quantization, the local attention output
projection and a BF16 butterfly sum. The implementation is adapted from
`vllm-ascend` commit `c3d9d04a7`. SGLang enables it explicitly with
`SGLANG_NPU_ENABLE_FUSED_O_PROJ_ALLREDUCE=1` for GLM DSA decode with ModelSlim W8A8 projections.

## Build

Use the SGLang A3 PR environment on Linux. Both repositories target CANN
9.2.0, Python 3.12, PyTorch 2.13.0 and torch-npu 2.13.0. Build and run with
the same host architecture and framework versions. The arch 2201 AICORE
declaration builds `SglOprojAllreduce` through the CANN operator project.
The Torch adapter in `libsgl_kernel_npu.so` calls the generated ACLNN API
and owns the HCCL context. It requires the HCCL channel headers, `libc_sec`
and the torch-npu development headers. Runtime availability is limited to A3.

Use a fresh checkout for the single-operator build below. The temporary
installation keeps the existing Python environment intact. For SGLang
integration, build the full wheel with `python3 setup.py --make-clean --arch-version 2201`.

```bash
git submodule update --init --recursive
source /usr/local/Ascend/cann/set_env.sh
set -eo pipefail
python3 setup.py --make-clean --arch-version 2201 --ops o_proj_allreduce --without-third-party
grep -Fx o_proj_allreduce build/cann/selected-operators.txt
wheel_dir=$(mktemp -d)
python3 -m pip install --no-deps --target "$wheel_dir" output/sgl_kernel_npu-*.whl
export PYTHONPATH="$wheel_dir${PYTHONPATH:+:$PYTHONPATH}"
lib="$wheel_dir/sgl_kernel_npu/lib"
test -f "$lib/libsgl_kernel_npu.so"
vendor="$wheel_dir/sgl_kernel_npu/_cann/vendors/sgl_kernel_npu"
export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
opapi="$vendor/op_api/lib/libcust_opapi.so"
nm -D --defined-only "$opapi" | grep -w aclnnSglOprojAllreduceGetWorkspaceSize
nm -D --defined-only "$opapi" | grep -w aclnnSglOprojAllreduce
if readelf -d "$lib/libsgl_kernel_npu.so" | grep -E 'NEEDED.*libhcomm\.so'; then
    echo "Unexpected direct HCOMM dependency"
    exit 1
fi
```

If the operator is missing, check `build/cann/configure.log` and the CANN
operator selection. With an older toolkit layout, source
`/usr/local/Ascend/ascend-toolkit/set_env.sh` instead.

On A3, check import before device selection. The context resolves the HCCL
entry points from `libhcomm.so` on the first availability check. If any rank
lacks an entry point, all ranks fall back before communicator initialization.

```bash
python3 - <<'PY'
import sgl_kernel_npu
import torch

print(sgl_kernel_npu.__file__)
assert hasattr(torch.ops.npu, "o_proj_allreduce"), "Missing operator registration"
torch.npu.set_device(0)
assert torch.classes.npu.OProjHcclContext().available(), "Check A3 SoC and HCOMM APIs"
print("Main library and o_proj context ready")
PY
```

## Calling the operator

All TP ranks must run on one A3 host with HCCS access to their XOR neighbors.
The operator supports 2, 4, 8 or 16 ranks. Check the local INT8 weight with
`OProjAllReduce.max_batch_size(weight, world_size)` before packing. It returns
the maximum physical row count, or zero for an unsupported shape or TP size.
Create the context on every rank with the same ordered CPU group after setting
the current NPU. Keep it alive until all graphs referencing the HCCL window
have been released.

```python
from sgl_kernel_npu.operators.attention import (
    OProjAllReduce, o_proj_allreduce, pack_o_proj_weight,
)

ctx = OProjAllReduce.create(tp_cpu_group, tp_device_group)
if ctx is not None:
    try:
        packed = pack_o_proj_weight(weight)
        out = o_proj_allreduce(x, packed, scale, offset, deq_scale, quant_bias, dynamic, ctx)
    finally:
        ctx.close()
```

Pack each logical INT8 weight `[K, N]` once. K must be a multiple of 64 up to
2048 and N a multiple of 256 up to 6144. The layout is
`[N/256, K/32, 256, 32]` flattened into contiguous INT8 storage. Supply BF16 or
prepared INT8 input `[M, K]` with M from 1 through 8. Output is BF16 `[M, N]`.

The standard GLM-5.2 and GLM-5.3 DSA models have 64 attention heads with
256 value channels per head. Their local projection has `K = 64 * 256 / attention_tp_size`
and `N = 6144`. TP16 gives `[1024, 6144]` and TP8 gives `[2048, 6144]`.
These are shape limits. Check separately that the checkpoint fits on the node
and that its output projections use ModelSlim W8A8. Graph padding counts toward M.

For K above 1024, the Cube core reloads its 1024-channel weight panel and keeps
the INT32 accumulator across panels. Each vector core quantizes up to 8192
elements per pass, keeping each row intact for per-token scaling. Rebuild and
install the wheel as a unit because the per-tile activation workspace has grown.

| Argument | Static W8A8 | Dynamic W8A8 |
| --- | --- | --- |
| `scale` | FP32 reciprocal activation scale, one element | FP32 per-token scales for INT8 input, one unused FP32 element for BF16 input |
| `offset` | One FP32 activation offset | One unused FP32 element |
| `deq_scale` | FP32 dequantization scales, N elements | FP32 channel weight scales, N elements |
| `quant_bias` | INT32 correction, N elements, applied only on rank 0 | N unused INT32 elements |

All operands live on the same NPU. Use contiguous parameters with 32-byte
alignment for packed weights, channel scales and bias. Submit identical shapes,
modes and layer order on one stream across ranks. Call `ctx.reset_stream()`
before graph capture on another stream. The context keeps its window and
counters at fixed addresses. If setup returns `None`, use ordinary TP on all
ranks. A failure during a collective must propagate to the worker.

## Verification

Run from the repository root in the same shell. Start with two ranks, then
repeat at the deployment TP size. Device-side polling has no timeout, so
bound the test externally.

```bash
for tp in 2 8 16; do
    timeout --kill-after=30s 600s torchrun --standalone --nproc-per-node="$tp" \
        -m pytest --noconftest -qs -x tests/python/sgl_kernel_npu/test_o_proj_allreduce.py
done
```

The test checks eager execution and graph recapture against native quantized
matmul, a BF16 sum rounded after each exchange and HCCL SUM. It also replays
padded graphs with both local K sizes. Run each wheel in a fresh process.
For GLM-5.2 or GLM-5.3, use the full wheel and
compare the same requests with the switch off and on. Check the profiler for
one `SglOprojAllreduce` kernel per eligible layer without a second attention
AllReduce. Compare decode latency and peak memory at batch sizes 1, 3, 8 and 9.
