"""PyTorch reference implementation for gather_strided_block_table."""

import torch

_UINT32_MAX = (1 << 32) - 1


def _check_fits_uint32(value: int, name: str) -> None:
    if value < 0 or value > _UINT32_MAX:
        raise RuntimeError(f"{name} exceeds uint32 range: {value}")


def _compute_page_shift(page_size: int) -> int:
    if page_size < 8 or page_size > 65536 or (page_size & (page_size - 1)) != 0:
        raise RuntimeError(
            f"page_size must be a power of two in [8, 65536], got {page_size}"
        )
    return page_size.bit_length() - 1


def gather_strided_block_table(
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    out_block_tables: torch.Tensor,
    bs: int,
    max_seq_pages: int,
    page_size: int,
    block_dim: int = 0,
) -> torch.Tensor:
    """Gather strided page-aligned entries from req_to_token, shift by log2(page_size), and zero tails."""
    if req_to_token.device != req_pool_indices.device or (
        req_to_token.device != out_block_tables.device
    ):
        raise RuntimeError("all tensors must be on the same device as req_to_token")

    if not req_to_token.is_contiguous():
        raise RuntimeError("req_to_token must be contiguous")
    if not req_pool_indices.is_contiguous():
        raise RuntimeError("req_pool_indices must be contiguous")
    if not out_block_tables.is_contiguous():
        raise RuntimeError("out_block_tables must be contiguous")

    if req_to_token.dim() != 2:
        raise RuntimeError(f"req_to_token must be 2-D, got {req_to_token.dim()}")
    if req_pool_indices.dim() != 1:
        raise RuntimeError(
            f"req_pool_indices must be 1-D, got {req_pool_indices.dim()}"
        )
    if out_block_tables.dim() != 2:
        raise RuntimeError(
            f"out_block_tables must be 2-D, got {out_block_tables.dim()}"
        )

    if req_to_token.dtype != torch.int32:
        raise RuntimeError(f"req_to_token must be int32, got {req_to_token.dtype}")
    if req_pool_indices.dtype not in (torch.int32, torch.int64):
        raise RuntimeError(
            f"req_pool_indices must be int32 or int64, got {req_pool_indices.dtype}"
        )
    if out_block_tables.dtype != torch.int32:
        raise RuntimeError(
            f"out_block_tables must be int32, got {out_block_tables.dtype}"
        )

    max_reqs, req_stride = req_to_token.shape
    num_req_idx = req_pool_indices.shape[0]
    total_out_rows, out_cols = out_block_tables.shape

    _check_fits_uint32(max_reqs, "req_to_token.size(0)")
    _check_fits_uint32(req_stride, "req_to_token.size(1)")
    _check_fits_uint32(total_out_rows, "out_block_tables.size(0)")
    _check_fits_uint32(out_cols, "out_block_tables.size(1)")
    _check_fits_uint32(bs, "bs")
    _check_fits_uint32(max_seq_pages, "max_seq_pages")
    if block_dim < 0:
        raise RuntimeError(f"block_dim must be non-negative, got {block_dim}")
    _check_fits_uint32(block_dim, "block_dim")

    page_shift = _compute_page_shift(page_size)
    if max_reqs <= 0 or req_stride <= 0:
        raise RuntimeError(
            f"req_to_token dimensions must be positive, got [{max_reqs}, {req_stride}]"
        )
    if (req_stride & 7) != 0:
        raise RuntimeError(
            f"req_to_token.size(1) must be a multiple of 8, got {req_stride}"
        )
    if bs > total_out_rows:
        raise RuntimeError(
            f"bs ({bs}) must not exceed out_block_tables.size(0) ({total_out_rows})"
        )
    if bs > num_req_idx:
        raise RuntimeError(
            f"bs ({bs}) must not exceed req_pool_indices.size(0) ({num_req_idx})"
        )
    if (
        bs > 0
        and max_seq_pages > 0
        and ((max_seq_pages - 1) * page_size + 8) > req_stride
    ):
        raise RuntimeError(
            f"max_seq_pages={max_seq_pages} with page_size={page_size} "
            f"exceeds req_to_token row stride={req_stride}"
        )

    if total_out_rows == 0 or out_cols == 0:
        return out_block_tables

    if req_to_token.device.type == "npu" and block_dim > 0:
        max_aiv = torch.npu.get_device_properties(
            req_to_token.device.index
        ).vector_core_num
        if block_dim > max_aiv:
            raise RuntimeError(
                f"block_dim must not exceed the available AIV core count {max_aiv}, got {block_dim}"
            )

    out_block_tables.zero_()
    n_valid = min(max_seq_pages, out_cols)
    if bs > 0 and n_valid > 0:
        idx = req_pool_indices[:bs].to(torch.int64)
        valid_mask = (idx >= 0) & (idx < max_reqs)
        safe_idx = torch.where(valid_mask, idx, torch.zeros_like(idx))
        col_offsets = (
            torch.arange(n_valid, device=req_to_token.device, dtype=torch.int64)
            * page_size
        )
        gathered = (
            req_to_token[safe_idx.unsqueeze(1), col_offsets.unsqueeze(0)] >> page_shift
        )
        gathered = torch.where(
            valid_mask.unsqueeze(1), gathered, torch.zeros_like(gathered)
        )
        out_block_tables[:bs, :n_valid].copy_(gathered)

    return out_block_tables
