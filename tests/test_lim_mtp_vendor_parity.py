"""Compare Q4 causal TopK source IDs through the public LI and LIM operators."""

import pytest
import torch

pytest.importorskip("torch_npu")
pytest.importorskip("sgl_kernel_npu")

from sgl_kernel_npu.operators.indexer import (
    fused_lightning_indexer_manage,
    lightning_indexer,
)

from tests.test_lim_mtp_full_visible import ROUTES, TOPK, _lim_case


@pytest.mark.parametrize("length", [16385, 64000])
def test_q4_causal_topk_source_ids_match_lightning_indexer(length):
    if not torch.npu.is_available():
        pytest.skip("NPU is required")
    args = _lim_case(length)
    rng = torch.Generator(device="cpu").manual_seed(20261028 + length)
    query = torch.rand(args[1].shape, device="cpu", generator=rng) / 32
    keys = torch.rand((args[2].shape[0] * 128, 128), device="cpu", generator=rng) / 32
    prefix = torch.randperm(length - ROUTES, device="cpu", generator=rng)[:TOPK]
    # The first channel gives each route a unique cutoff despite BF16 rounding.
    # Each newly visible tail token displaces the next lowest prefix score.
    query[..., 0] = 1
    keys[:, 0] = -8
    keys[prefix, 0] = 16
    keys[prefix[-ROUTES:], 0] = torch.arange(
        1, ROUTES + 1, device="cpu", dtype=keys.dtype
    )
    keys[length - ROUTES : length, 0] = 32
    args[1].copy_(query)
    args[2].copy_(keys.view_as(args[2]))

    fused_lightning_indexer_manage(*args)
    result = lightning_indexer(
        args[1],
        args[2],
        args[0],
        actual_seq_lengths_query=args[4],
        actual_seq_lengths_key=args[5],
        block_table=args[3],
        layout_query="TND",
        layout_key="PA_BSND",
        sparse_count=TOPK,
        sparse_mode=3,
    )
    indices = result if isinstance(result, torch.Tensor) else result[0]
    torch.testing.assert_close(
        args[11].cpu().sort().values,
        indices.reshape(ROUTES, TOPK).cpu().sort().values,
        rtol=0,
        atol=0,
    )
