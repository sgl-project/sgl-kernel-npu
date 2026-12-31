"""Public strided paged-attention block-table gather operator."""

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP_NAME = "mem_cache.gather_strided_block_table"
_torch_native_fn = None


@register_impl(_OP_NAME, "auto", supported_generations={Generation.ARCH22})
@register_impl(_OP_NAME, "ascendc", supported_generations={Generation.ARCH22})
def _ascendc_impl(
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    out_block_tables: torch.Tensor,
    bs: int,
    max_seq_pages: int,
    page_size: int,
    block_dim: int = 0,
) -> torch.Tensor:
    return torch.ops.npu.gather_strided_block_table(
        req_to_token,
        req_pool_indices,
        out_block_tables,
        bs,
        max_seq_pages,
        page_size,
        block_dim,
    )


@register_impl(_OP_NAME, "torch_native", supported_generations={Generation.ARCH22})
def _torch_native_impl(
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    out_block_tables: torch.Tensor,
    bs: int,
    max_seq_pages: int,
    page_size: int,
    block_dim: int = 0,
) -> torch.Tensor:
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.mem_cache.gather_strided_block_table import (
            gather_strided_block_table as native_fn,
        )

        _torch_native_fn = native_fn
    return _torch_native_fn(
        req_to_token,
        req_pool_indices,
        out_block_tables,
        bs,
        max_seq_pages,
        page_size,
        block_dim,
    )


@register_operator(_OP_NAME)
def gather_strided_block_table(
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    out_block_tables: torch.Tensor,
    bs: int,
    max_seq_pages: int,
    page_size: int,
    block_dim: int = 0,
    *,
    impl: str = "auto",
) -> torch.Tensor:
    """Populate paged-attention block tables in-place from strided request token tables.

    For each active request `0 <= r < bs` with valid pool index `req_pool_indices[r]`,
    gathers `req_to_token[req_pool_indices[r], p * page_size] >> log2(page_size)` for
    `0 <= p < min(max_seq_pages, out_cols)` and writes zeros to both the trailing page
    columns `[max_seq_pages : out_cols]` and padded batch rows `[bs : total_out_rows]`.
    `auto` selects `ascendc`.

    Args:
        req_to_token (Tensor): Contiguous INT32 `[max_reqs, req_stride]` request-to-token
            pool table, where `req_stride` is a positive multiple of 8.
        req_pool_indices (Tensor): Contiguous INT32 or INT64 `[num_reqs]` request row
            indices into `req_to_token` (`num_reqs >= bs`).
        out_block_tables (Tensor): Contiguous INT32 `[total_out_rows, out_cols]` output
            block table mutated in-place (`total_out_rows >= bs`).
        bs (int): Number of active requests in the current batch (`0 <= bs <= total_out_rows`).
        max_seq_pages (int): Maximum valid page count to gather per active request.
        page_size (int): Power-of-two KV cache page size in `[8, 65536]`.
        block_dim (int): Optional AI Vector core count override; `0` uses `min(aiv_cores, total_out_rows)`.
        impl (str): Implementation selector (`"auto"`, `"ascendc"`, or `"torch_native"`).

    Returns:
        Tensor: Mutated `out_block_tables` INT32 `[total_out_rows, out_cols]` tensor.
    """
    return get_impl_by_name(_OP_NAME, impl)(
        req_to_token,
        req_pool_indices,
        out_block_tables,
        bs,
        max_seq_pages,
        page_size,
        block_dim,
    )
