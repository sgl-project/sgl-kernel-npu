import torch

from . import kernel

# One scale per row per 32 contraction elements in both operands.
_MX_BLOCK = 32
_MX_RECIPE = (1, 1, _MX_BLOCK)
# The upstream M-grouped kernel rounds each group start up to this boundary.
_GROUP_ALIGNMENT = 256


def _check_mx(pair):
    data, scales = pair
    if data.dtype not in (torch.float8_e4m3fn, torch.int8):
        raise TypeError("Expected E4M3 or packed E2M1 data")
    k = data.size(-1) * (2 if data.dtype == torch.int8 else 1)
    if (
        k % _MX_BLOCK
        or scales.dtype != torch.float32
        or scales.shape != (*data.shape[:-1], k // _MX_BLOCK)
    ):
        raise ValueError("Expected one FP32 scale per 32 contraction elements")
    return k


def _operands(a, b):
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        if a.device.type != "npu" or a.device != b.device:
            raise ValueError("Both operands must be on the same NPU")
        if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
            raise TypeError("Unscaled operands must both be BF16")
        return a, b, False
    if not all(isinstance(pair, tuple) and len(pair) == 2 for pair in (a, b)):
        raise TypeError("Scaled operands must both be (data, scale) pairs")
    if a[0].device.type != "npu" or not (
        a[0].device == a[1].device == b[0].device == b[1].device
    ):
        raise ValueError("Data and scales must be on the same NPU")
    if _check_mx(a) != _check_mx(b):
        raise ValueError("Logical contraction dimensions must match")
    if a[0].dtype == torch.int8 and b[0].dtype != torch.int8:
        raise TypeError("Packed FP4 activations require packed FP4 weights")
    return a[0], b[0], True


def gemm_nt(a, b, group_ends):
    x, weight, scaled = _operands(a, b)
    if x.ndim != 2 or weight.ndim != (2 if group_ends is None else 3):
        raise ValueError("Expected A[M,K] and B[N,K] or grouped B[G,N,K]")
    if group_ends is not None:
        # Reading individual ends here would synchronize the device.
        if x.size(0) % _GROUP_ALIGNMENT:
            raise ValueError("Grouped GEMM requires M to be a multiple of 256")
        if (
            group_ends.shape != (weight.size(0),)
            or group_ends.device != x.device
            or group_ends.dtype != torch.int32
            or not group_ends.is_contiguous()
        ):
            raise ValueError(
                "Expected contiguous int32 group_ends[G] on the input device"
            )
    out = x.new_empty((x.size(0), weight.size(-2)), dtype=torch.bfloat16)
    if group_ends is None:
        if scaled:
            kernel("fp8_fp4_gemm_nt")(a, b, out, recipe=_MX_RECIPE)
        else:
            kernel("bf16_gemm_nt")(a, b, out)
    elif scaled:
        kernel("m_grouped_fp8_fp4_gemm_nt_contiguous")(
            a, b, out, group_ends, recipe=_MX_RECIPE
        )
    else:
        kernel("m_grouped_bf16_gemm_nt_contiguous")(a, b, out, group_ends)
    return out


def einsum_bhr_hdr(a, b):
    x, weight, scaled = _operands(a, b)
    if scaled and (
        x.dtype != torch.float8_e4m3fn or weight.dtype != torch.float8_e4m3fn
    ):
        raise TypeError("Scaled einsum requires two FP8 operands")
    if (
        x.ndim != 3
        or weight.ndim != 3
        or x.shape[1:] != (weight.size(0), weight.size(2))
    ):
        raise ValueError("Expected A[B,H,R] and B[H,D,R]")
    out = x.new_empty((*x.shape[:2], weight.size(1)), dtype=torch.bfloat16)
    if scaled:
        kernel("fp8_einsum")("bhr,hdr->bhd", a, b, out, recipe=_MX_RECIPE)
    else:
        kernel("einsum")("bhr,hdr->bhd", a, b, out)
    return out
