"""Independent PyTorch reference for Soft-FP8 W8A16 blockwise-scaled matmul."""

import torch

_BLOCK_SIZE = 128
_UINT32_MAX = 2**32 - 1


def _dequant_fp8_e4m3fn_blockwise(
    weight_u8: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """Dequantize uint8-packed FP8 E4M3FN [K, N] with 128x128 FP32 scales to BF16."""
    k, n = weight_u8.shape
    scale_k, scale_n = scale.shape
    # Decode raw FP8 E4M3FN bytes on CPU so reference execution works even when
    # the target NPU lacks native FP8-to-FP32 cast kernels.
    weight_fp32 = (
        weight_u8.detach()
        .cpu()
        .view(torch.float8_e4m3fn)
        .to(torch.float32)
        .to(weight_u8.device)
    )
    k_pad = scale_k * _BLOCK_SIZE
    n_pad = scale_n * _BLOCK_SIZE
    if k_pad != k or n_pad != n:
        padded = torch.zeros(
            (k_pad, n_pad), dtype=torch.float32, device=weight_u8.device
        )
        padded[:k, :n] = weight_fp32
    else:
        padded = weight_fp32
    scaled = padded.view(scale_k, _BLOCK_SIZE, scale_n, _BLOCK_SIZE) * scale.to(
        torch.float32
    ).view(scale_k, 1, scale_n, 1)
    return scaled.view(k_pad, n_pad)[:k, :n].to(torch.bfloat16)


def softfp8_w8a16_matmul(mat1, mat2, scale, out_dtype="bf16"):
    """Compute BF16 x blockwise-scaled FP8 E4M3FN matmul with FP32 accumulation."""
    if not all(isinstance(t, torch.Tensor) for t in (mat1, mat2, scale)):
        raise TypeError("mat1, mat2 and scale must be torch.Tensor instances")
    if out_dtype not in ("bf16", "bfloat16"):
        raise ValueError(
            f"softfp8_w8a16_matmul only supports bf16 output dtype, got {out_dtype!r}"
        )
    if mat2.device != mat1.device or scale.device != mat1.device:
        raise ValueError("mat1, mat2 and scale must be on the same device")
    if mat1.dtype != torch.bfloat16:
        raise ValueError(f"mat1 must be bfloat16, got {mat1.dtype}")
    if mat2.dtype != torch.uint8:
        raise ValueError(
            f"mat2 must be uint8 storing fp8 e4m3fn bits, got {mat2.dtype}"
        )
    if scale.dtype != torch.float32:
        raise ValueError(f"scale must be float32, got {scale.dtype}")
    if mat1.ndim != 2 or mat2.ndim != 2 or scale.ndim != 2:
        raise ValueError("mat1, mat2 and scale must be 2D tensors")
    if not (mat1.is_contiguous() and mat2.is_contiguous() and scale.is_contiguous()):
        raise ValueError("mat1, mat2 and scale must be contiguous")

    m, k = mat1.shape
    w_k, n = mat2.shape
    if k <= 0 or n <= 0:
        raise ValueError(f"K and N must be positive, got K={k}, N={n}")
    if w_k != k:
        raise ValueError(
            f"weight shape mismatch: expect mat2.shape[0] == {k}, got {w_k}"
        )
    scale_k = (k + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    scale_n = (n + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    if tuple(scale.shape) != (scale_k, scale_n):
        raise ValueError(
            f"scale shape mismatch: expect {(scale_k, scale_n)}, got {tuple(scale.shape)}"
        )
    if any(dim > _UINT32_MAX for dim in (m, k, n)):
        raise ValueError("M, K and N must fit uint32_t")

    if m == 0:
        return torch.empty((0, n), dtype=torch.bfloat16, device=mat1.device)

    weight_bf16 = _dequant_fp8_e4m3fn_blockwise(mat2, scale)
    output = mat1.to(torch.float32) @ weight_bf16.to(torch.float32)
    return output.to(torch.bfloat16).contiguous()
