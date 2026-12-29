"""Unit tests for sgl_kernel_npu.operators.mamba.inkling_update_sconv_cache."""

import numpy as np
import pytest
import torch
import torch_npu  # noqa: F401

from sgl_kernel_npu.operators.mamba import inkling_update_sconv_cache


@pytest.mark.parametrize(
    "lengths,has_state_list", [([5, 2, 7], [False, True, True]), ([1025], [False])]
)
def test_inkling_update_sconv_cache_parity(lengths, has_state_list):
    device = torch.device("npu:0")
    torch.manual_seed(42)
    B, T, D, W = len(lengths), sum(lengths), 768, 4
    x = torch.randn(T, D, dtype=torch.bfloat16, device=device)
    pool_triton = torch.randn(16, W - 1, D, dtype=torch.bfloat16, device=device)
    pool_ref = pool_triton.clone()
    slot0_before = pool_triton[0].clone()
    cache_indices = torch.tensor(
        list(range(1, B + 1)), dtype=torch.int64, device=device
    )
    has_state = torch.tensor(has_state_list, dtype=torch.bool, device=device)
    qsl = torch.tensor([0] + list(np.cumsum(lengths)), dtype=torch.int32, device=device)

    inkling_update_sconv_cache(
        x, pool_triton, cache_indices, has_state, qsl, impl="triton"
    )
    inkling_update_sconv_cache(
        x, pool_ref, cache_indices, has_state, qsl, impl="torch_native"
    )
    assert torch.equal(pool_triton, pool_ref)
    assert torch.equal(pool_triton[0], slot0_before)
