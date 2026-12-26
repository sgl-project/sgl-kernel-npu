"""FlashKDA schedule reuse and eager fallback on Arch35."""

from importlib import import_module
from time import perf_counter
from unittest.mock import patch

import pytest
import torch

from tests.python.utils.common import make_executor, require_test_impl
from tests.python.utils.performance import check_performance

_DSL = (
    "sgl_kernel_npu._third_party.sgl_ops_transformer.ops."
    "attention.flash_kda.op_dsl.arch35"
)


# Profile long prefill without optional checkpoint writes.
_PERF_SHAPES = [(4096, False)]


def _latency_us(fn, repeats=20):
    # Include host-side length reads and amortize the final synchronization.
    for _ in range(5):
        fn()
    torch.npu.synchronize()
    start = perf_counter()
    for _ in range(repeats):
        fn()
    torch.npu.synchronize()
    return (perf_counter() - start) * 1e6 / repeats


@pytest.mark.parametrize("chunks", [False, True], ids=["final-only", "checkpoints"])
@pytest.mark.parametrize(
    "impl,tokens,gate_dtype",
    [
        # Split at 65 to exercise a one-token tail after a full 64-token chunk.
        pytest.param("auto", 96, torch.bfloat16, id="auto-unaligned-65-31"),
        pytest.param("cannbot_dsl", 4096, torch.bfloat16, id="dsl-long-prefill-4096"),
        # The Arch35 kernel consumes FP32 gates without a BF16 round trip.
        pytest.param(
            "cannbot_dsl",
            96,
            torch.float32,
            id="dsl-fp32-gate",
            marks=pytest.mark.extra_checks,
        ),
    ],
)
def test_flash_kda_schedule(impl, tokens, gate_dtype, chunks):
    from sgl_kernel_npu.operators.attention.kda import flash_kda, flash_kda_metadata

    require_test_impl(flash_kda, impl)
    require_test_impl(flash_kda_metadata, impl)
    from sgl_kernel_npu._third_party.sgl_ops_transformer import ops

    backend = import_module(f"{_DSL}.flash_kda")
    with torch.inference_mode(False):
        cu = torch.tensor([0, 65, tokens], dtype=torch.int32, device="npu")
    with torch.inference_mode():
        metadata = flash_kda_metadata(
            cu, batch_size=2, nheads_qk=2, nheads_v=2, seqlens=tokens, impl=impl
        )
        assert not metadata.is_inference()
        q, k, v = torch.randn(3, tokens, 2, 128, device="npu", dtype=torch.bfloat16)
        g = torch.randn(tokens, 2, 128, device="npu", dtype=gate_dtype)
        beta = torch.randn(tokens, 2, device="npu", dtype=torch.float32)
        options = dict(
            cu_seqlens=cu,
            initial_state=torch.randn(
                2, 2, 128, 128, device="npu", dtype=torch.float32
            ),
            A_log=torch.zeros(2, device="npu", dtype=torch.float32),
            output_final_state=True,
            return_intermediate_states=chunks,
            dt_bias=torch.zeros(256, device="npu", dtype=torch.float32),
        )

        def run(schedule):
            return flash_kda(q, k, v, g, beta, schedule, impl=impl, **options)

        with patch.object(backend, "read_lengths", wraps=backend.read_lengths) as read:
            expected = ops.flash_kda(q, k, v, g, beta, metadata, **options)
            assert read.call_count == 1
            for _ in range(2):
                out, final, states = run(metadata)
                torch.testing.assert_close(out, expected[0])
                torch.testing.assert_close(final, expected[1])
                if chunks:
                    # Only compare valid entries, never uninitialized capacity.
                    valid = 2 + (tokens - 65 + 63) // 64
                    torch.testing.assert_close(states[:valid], expected[2][:valid])
                else:
                    assert states is None
            assert read.call_count == 1

        if (tokens, chunks) in _PERF_SHAPES:
            args = (q, k, v, g, beta, metadata)
            executor = make_executor(
                flash_kda,
                args,
                kwargs=options,
                impl=impl,
                impl_ref="ops.flash_kda",
                accuracy_checked=True,
            )
            if check_performance(executor, enable_perf=False) is not None:
                upstream = _latency_us(lambda: ops.flash_kda(*args, **options))
                cached = _latency_us(executor)
                print(f"End-to-end us: upstream={upstream:.2f}, cached={cached:.2f}")

        with patch.object(backend, "read_lengths", wraps=backend.read_lengths) as read:
            run(metadata.clone())
            assert read.call_count == 1
            cu.add_(0)
            run(metadata)
            assert read.call_count == 2


@pytest.mark.extra_checks
def test_flash_kda_metadata_tensor_identity():
    from sgl_kernel_npu.operators.attention.kda import flash_kda_metadata

    require_test_impl(flash_kda_metadata, "auto")
    backend = import_module(f"{_DSL}.flash_kda")
    host = import_module(
        "sgl_kernel_npu.implementation.cannbot-dsl.attention.flash_kda"
    )
    with torch.inference_mode(False):
        cu = torch.tensor([0, 64], dtype=torch.int32, device="npu")
        metadata = flash_kda_metadata(
            cu, batch_size=1, nheads_qk=2, nheads_v=2, seqlens=64
        )
        spec = (1, 2, 2, 64, "TND")
        cores = backend._device_block_num(cu)

        def lookup(m, offsets):
            return host._reuse_forward_schedule(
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
    metadata = flash_kda_metadata(cu, batch_size=1, nheads_qk=2, nheads_v=2, seqlens=1)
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


def test_flash_kda_recurrence():
    """Check packed sequences against an independent FP32 delta-rule recurrence."""
    from sgl_kernel_npu.operators.attention.kda import flash_kda, flash_kda_metadata

    require_test_impl(flash_kda, "auto")
    offsets = [0, 65, 68]
    rng = torch.Generator(device="cpu").manual_seed(1216)
    data = torch.randn(3, 68, 2, 128, device="cpu", generator=rng)
    q, k = torch.nn.functional.normalize(data[:2], dim=-1).bfloat16()
    v = data[2].bfloat16()
    expected = torch.empty_like(v, dtype=torch.float32)
    states = torch.zeros(2, 2, 128, 128, device="cpu")
    # Zero gate logits and A_log give exp(-softplus(0)) = 1/2.
    # Zero beta logits give sigmoid(0) = 1/2. State is [head, value, key].
    for state, start, end in zip(states, offsets, offsets[1:]):
        for t in range(start, end):
            key = k[t].float()
            state.mul_(0.5)
            delta = v[t].float() - (state * key[:, None, :]).sum(-1)
            state.add_(0.5 * delta[:, :, None] * key[:, None, :])
            expected[t] = (state * q[t].float()[:, None, :]).sum(-1)

    with torch.inference_mode(False):
        cu = torch.tensor(offsets, device="npu", dtype=torch.int32)
    metadata = flash_kda_metadata(cu, batch_size=2, nheads_qk=2, nheads_v=2, seqlens=68)
    out, final, _ = flash_kda(
        q.to("npu"),
        k.to("npu"),
        v.to("npu"),
        torch.zeros_like(v, device="npu"),
        torch.zeros(68, 2, device="npu", dtype=torch.float32),
        metadata,
        A_log=torch.zeros(2, device="npu", dtype=torch.float32),
        cu_seqlens=cu,
        scale=1.0,
        output_final_state=True,
        use_qk_l2norm_in_kernel=False,
    )
    torch.testing.assert_close(out.cpu().float(), expected, atol=0.003, rtol=0.02)
    torch.testing.assert_close(final.cpu(), states, atol=0.003, rtol=0.02)
