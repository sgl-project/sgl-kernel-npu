# SPDX-License-Identifier: Apache-2.0
"""Ascend 950 dense GEMMs with row-major weights."""

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_BF16 = "matmul.bf16_gemm_nt"
_FP8 = "matmul.fp8_gemm_nt"
_ARCH35 = {Generation.ARCH35}
_bf16_fn = None
_fp8_fn = None


@register_impl(_BF16, "auto", supported_generations=_ARCH35)
@register_impl(_BF16, "deepgemm", supported_generations=_ARCH35)
def _bf16(x, weight, out):
    global _bf16_fn
    if _bf16_fn is None:
        from deep_gemm import bf16_gemm_nt

        _bf16_fn = bf16_gemm_nt
    _bf16_fn(x, weight, out)


@register_impl(_BF16, "torch_native", supported_generations=_ARCH35)
def _bf16_native(x, weight, out):
    from ...implementation.torch_native.matmul.gemm_nt import bf16_gemm_nt

    bf16_gemm_nt(x, weight, out)


@register_operator(_BF16)
def bf16_gemm_nt(x, weight, *, out_dtype=torch.float32, out=None, impl="auto"):
    """Compute BF16 [M,K] @ [N,K].T into contiguous FP32 or BF16 [M,N]."""
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise ValueError("x and weight must be BF16")
    if out_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("out_dtype must be float32 or bfloat16")
    shape = _output_shape(x, weight)
    if out is None:
        out = x.new_empty(shape, dtype=out_dtype)
    elif (
        out.shape != shape
        or out.dtype != out_dtype
        or out.device != x.device
        or not out.is_contiguous()
    ):
        raise ValueError("out must match the output shape, dtype, device and layout")
    fn = get_impl_by_name(_BF16, impl)
    if out.numel():
        fn(x, weight, out)
    return out


def _output_shape(x, weight):
    if (
        x.ndim != 2
        or weight.ndim != 2
        or x.size(1) != weight.size(1)
        or x.device != weight.device
        or not x.is_contiguous()
        or not weight.is_contiguous()
    ):
        raise ValueError("expected contiguous [M,K] and [N,K] on one device")
    return x.size(0), weight.size(0)


@register_impl(_FP8, "auto", supported_generations=_ARCH35)
@register_impl(_FP8, "deepgemm", supported_generations=_ARCH35)
def _fp8(x, weight, out):
    global _fp8_fn
    if _fp8_fn is None:
        from deep_gemm import fp8_gemm_nt

        _fp8_fn = fp8_gemm_nt
    _fp8_fn(x, weight, out, recipe=(1, 1, 32))


@register_impl(_FP8, "torch_native", supported_generations=_ARCH35)
def _fp8_native(x, weight, out):
    from ...implementation.torch_native.matmul.gemm_nt import fp8_gemm_nt

    fp8_gemm_nt(x, weight, out)


def _check_mxfp8(data, scales):
    rows, k = data.shape
    if (
        data.dtype != torch.float8_e4m3fn
        or k % 64
        or scales.dtype != torch.int16
        or scales.device != data.device
        or scales.shape != (rows, k // 64)
        or (rows and scales.stride() != (1, rows))
    ):
        raise ValueError("expected E4M3 data and MN-major packed int16 UE8M0 scales")


@register_operator(_FP8)
def fp8_gemm_nt(x, weight, *, impl="auto"):
    """Compute MXFP8 [M,K] @ [N,K].T with one UE8M0 scale per 32 values."""
    shape = _output_shape(x[0], weight[0])
    _check_mxfp8(*x)
    _check_mxfp8(*weight)
    fn = get_impl_by_name(_FP8, impl)
    out = x[0].new_empty(shape, dtype=torch.bfloat16)
    if out.numel():
        fn(x, weight, out)
    return out


def precompile_gemm_nt(bf16_shapes, fp8_shapes):
    """Compile a rank's GEMMs at startup without allocating device operands."""
    import deep_gemm

    # DeepGEMM-Ascend exposes this switch in different places across releases.
    dry_run = getattr(deep_gemm, "set_dry_run", None)
    if dry_run is None:
        dry_run = getattr(getattr(deep_gemm, "_C", None), "set_dry_run", None)
    if dry_run is None:
        return

    def fp8_operand(rows, k):
        data = torch.empty((rows, k), dtype=torch.float8_e4m3fn, device="meta")
        scales = torch.empty_strided(
            (rows, k // 64), (1, rows), dtype=torch.int16, device="meta"
        )
        return data, scales

    dry_run(True)
    try:
        for m, n, k, dtype in bf16_shapes:
            x = torch.empty((m, k), dtype=torch.bfloat16, device="meta")
            w = torch.empty((n, k), dtype=torch.bfloat16, device="meta")
            bf16_gemm_nt(x, w, out_dtype=dtype)
        for m, n, k in fp8_shapes:
            fp8_gemm_nt(fp8_operand(m, k), fp8_operand(n, k))
    finally:
        dry_run(False)
