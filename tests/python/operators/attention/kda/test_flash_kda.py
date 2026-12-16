"""FlashKDA schedule reuse and eager fallback on Arch35."""

from importlib import import_module
from unittest.mock import patch

import pytest
import torch

from tests.python.utils.common import require_test_impl

_DSL = (
    "sgl_kernel_npu._third_party.sgl_ops_transformer.ops."
    "attention.flash_kda.op_dsl.arch35"
)


@pytest.mark.parametrize("chunks", [False, True])
@pytest.mark.parametrize("impl", ["auto", "cannbot_dsl"])
def test_flash_kda_schedule(impl, chunks):
    from sgl_kernel_npu.operators.attention.kda import flash_kda, flash_kda_metadata

    require_test_impl(flash_kda, impl)
    require_test_impl(flash_kda_metadata, impl)
    backend = import_module(f"{_DSL}.flash_kda")
    with torch.inference_mode(False):
        cu = torch.tensor([0, 65, 96], dtype=torch.int32, device="npu")
    with torch.inference_mode():
        metadata = flash_kda_metadata(
            cu, batch_size=2, nheads_qk=2, nheads_v=2, seqlens=96, impl=impl
        )
        assert not metadata.is_inference()
        q, k, v, g = torch.randn(4, 96, 2, 128, device="npu", dtype=torch.bfloat16)
        beta = torch.randn(96, 2, device="npu", dtype=torch.float32)
        options = dict(
            cu_seqlens=cu,
            initial_state=torch.randn(2, 2, 128, 128, device="npu", dtype=torch.float32),
            A_log=torch.zeros(2, device="npu", dtype=torch.float32),
            output_final_state=True,
            return_intermediate_states=chunks,
            impl=impl,
        )

        def run(schedule):
            return flash_kda(q, k, v, g, beta, schedule, **options)

        with patch.object(backend, "read_lengths", wraps=backend.read_lengths) as read:
            expected = run(metadata.clone())
            assert read.call_count == 1
            for _ in range(2):
                out, final, states = run(metadata)
                torch.testing.assert_close(out, expected[0])
                torch.testing.assert_close(final, expected[1])
                if chunks:
                    # Only compare valid entries, never uninitialized capacity.
                    torch.testing.assert_close(states[:3], expected[2][:3])
                else:
                    assert states is None
            assert read.call_count == 1
            cu.add_(0)
            run(metadata)
            assert read.call_count == 2


def test_flash_kda_metadata_tensor_identity():
    from sgl_kernel_npu.operators.attention.kda import flash_kda_metadata

    require_test_impl(flash_kda_metadata, "auto")
    backend = import_module(f"{_DSL}.flash_kda")
    with torch.inference_mode(False):
        cu = torch.tensor([0, 64], dtype=torch.int32, device="npu")
        metadata = flash_kda_metadata(
            cu, batch_size=1, nheads_qk=2, nheads_v=2, seqlens=64
        )
        spec = (1, 2, 2, 64, "TND")
        cores = backend._device_block_num(cu)

        def lookup(m, offsets):
            return backend._reuse_forward_schedule(
                m, spec, offsets, None, cu.device, cores
            )

        assert lookup(metadata, cu) is not None
        assert lookup(metadata.clone(), cu) is None
        assert lookup(metadata, cu.clone()) is None
        with torch.inference_mode():
            assert lookup(metadata, cu.clone()) is None
        metadata.add_(0)
        assert lookup(metadata, cu) is None


def test_flash_kda_single_token():
    """A unit key and query with sigmoid(0) write half the value."""
    from sgl_kernel_npu.operators.attention.kda import flash_kda, flash_kda_metadata

    require_test_impl(flash_kda, "auto")
    with torch.inference_mode(False):
        cu = torch.tensor([0, 1], dtype=torch.int32, device="npu")
    metadata = flash_kda_metadata(
        cu, batch_size=1, nheads_qk=2, nheads_v=2, seqlens=1
    )
    q = torch.zeros(1, 2, 128, dtype=torch.bfloat16, device="npu")
    q[..., 0] = 1
    out, final, chunks = flash_kda(
        q,
        q.clone(),
        torch.ones_like(q),
        torch.zeros_like(q),
        torch.zeros(1, 2, dtype=torch.bfloat16, device="npu"),
        metadata,
        A_log=torch.zeros(2, dtype=torch.float32, device="npu"),
        cu_seqlens=cu,
        scale=1.0,
        output_final_state=True,
        use_qk_l2norm_in_kernel=False,
    )
    assert chunks is None
    assert final.dtype == torch.float32
    assert final.shape == (1, 2, 128, 128)
    torch.testing.assert_close(out, torch.full_like(q, 0.5), atol=0.01, rtol=0)
