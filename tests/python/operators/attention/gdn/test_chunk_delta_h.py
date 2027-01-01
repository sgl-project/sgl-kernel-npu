"""Test chunk states, updated values and final state against torch."""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

# Qwen3-Next TP4: Hg=4, H=8, K=V=128; T=2048 is synthetic prefill.
perf_shape = [(1, 2048, 4, 8, 128, 128)]


def generate_test_data(length, varlen, dtype, head_dim):
    k = torch.randn(1, length, 4, head_dim, dtype=dtype) * 0.05
    w = torch.randn(1, length, 8, head_dim, dtype=dtype) * 0.05
    u = torch.randn(1, length, 8, head_dim, dtype=dtype) * 0.05
    g = -torch.rand(1, length, 8).cumsum(dim=1) * 0.01
    offsets = torch.tensor([0, 31, length], dtype=torch.int32) if varlen else None
    state = (
        torch.randn(2 if varlen else 1, 8, head_dim, head_dim, dtype=torch.float32)
        * 0.05
    )
    return k, w, u, g, state, offsets


@pytest.mark.parametrize(
    "length", [64, 129, 2048], ids=["single-chunk", "chunk-tail", "prefill-2048"]
)
@pytest.mark.parametrize("varlen", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "head_dim",
    [
        pytest.param(128, id="model-head-dim-128"),
        pytest.param(64, marks=pytest.mark.extra_checks, id="edge-head-dim-64"),
    ],
)
def test_chunk_delta_h(length, varlen, dtype, head_dim):
    from sgl_kernel_npu.operators.attention.gdn import chunk_delta_h

    k, w, u, g, state, offsets = generate_test_data(length, varlen, dtype, head_dim)

    executor = check_accuracy(
        chunk_delta_h,
        args=(k, w, u, g, state),
        kwargs={
            "cu_seqlens": offsets,
            "output_final_state": True,
        },
        # Compare against CPU FP64 with the same rounding points. Storage in
        # FP32 does not remove the BF16/FP16 error accumulated by final_state.
        standard={
            str(dtype): AccuracyStandard(atol=1e-3, rtol=0),
            "torch.float32": AccuracyStandard(atol=1e-3, rtol=0),
        },
    )
    check_performance(
        executor,
        enable_perf=(
            (1, length, 4, 8, head_dim, head_dim) in perf_shape
            and dtype == torch.bfloat16
            and not varlen
        ),
    )


def generate_batched_test_data(batch, length, head_dim, dtype, *, seed=42):
    """Build equal-length batched inputs with distinct per-(batch, head) gates."""
    torch.manual_seed(seed)
    groups, heads = 4, 8
    k = torch.randn(batch, length, groups, head_dim, dtype=dtype) * 0.05
    w = torch.randn(batch, length, heads, head_dim, dtype=dtype) * 0.05
    u = torch.randn(batch, length, heads, head_dim, dtype=dtype) * 0.05
    # Distinct per-(batch, head) decay rates so reading batch 0 or a shifted
    # head slice for batch >= 1 produces a large mismatch.
    batch_scale = torch.linspace(0.002, 0.25, batch, dtype=torch.float32).view(
        batch, 1, 1
    )
    head_scale = torch.linspace(0.5, 2.0, heads, dtype=torch.float32).view(1, 1, heads)
    g = torch.empty(batch, length, heads, dtype=torch.float32)
    for start in range(0, length, 64):
        end = min(start + 64, length)
        steps = -torch.rand(batch, end - start, heads) * batch_scale * head_scale
        g[:, start:end] = steps.cumsum(dim=1)
    state = torch.randn(batch, heads, head_dim, head_dim, dtype=torch.float32) * 0.04
    return k, w, u, g, state


@pytest.mark.parametrize(
    "batch,length,head_dim",
    [
        # Borrowed Qwen3-Next TP4 head dimensions (Hg=4, H=8, K=V=128), not captured
        # production calls; B=3 catches missing `* H` batch stride on [B, H, T] gates.
        pytest.param(3, 64, 128, id="batched-single-chunk-dim128"),
        pytest.param(3, 129, 128, id="batched-chunk-tail-dim128"),
        # Narrow K=V=64 with a chunk tail exercises zero-padded K loads on default CI.
        pytest.param(3, 129, 64, id="batched-chunk-tail-dim64"),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_chunk_delta_h_batched_gates(batch, length, head_dim, dtype):
    """Equal-length B > 1 batches must index their own [B, H, T] gate slices."""
    from sgl_kernel_npu.operators.attention.gdn import chunk_delta_h

    k, w, u, g, state = generate_batched_test_data(batch, length, head_dim, dtype)
    executor = check_accuracy(
        chunk_delta_h,
        args=(k, w, u, g, state),
        kwargs={"output_final_state": True},
        standard={
            str(dtype): AccuracyStandard(atol=1e-3, rtol=0),
            "torch.float32": AccuracyStandard(atol=1e-3, rtol=0),
        },
    )
    check_performance(executor, enable_perf=False)


@pytest.mark.parametrize(
    "batch,length,head_dim,varlen",
    [
        # Borrowed Qwen3-Next TP4 head dimensions (Hg=4, H=8, K=V=128), not captured
        # production calls; exercises both V<=64 and V>64 compile paths with v_new=None.
        pytest.param(2, 129, 128, False, id="batched-no-vnew-chunk-tail-dim128"),
        pytest.param(2, 129, 64, False, id="batched-no-vnew-chunk-tail-dim64"),
        # Packed varlen offsets [0, 31, 129] exercise IS_VARLEN=True with SAVE_NEW_VALUE=False.
        pytest.param(1, 129, 128, True, id="varlen-no-vnew-chunk-tail-dim128"),
        pytest.param(
            1,
            129,
            64,
            True,
            marks=pytest.mark.extra_checks,
            id="varlen-no-vnew-chunk-tail-dim64",
        ),
    ],
)
def test_chunk_delta_h_without_save_new_value(batch, length, head_dim, varlen):
    """save_new_value=False must compile cleanly and return v_new=None."""
    from sgl_kernel_npu.operators.attention.gdn import chunk_delta_h

    if varlen:
        torch.manual_seed(7)
        k, w, u, g, state, offsets = generate_test_data(
            length, True, torch.bfloat16, head_dim
        )
    else:
        k, w, u, g, state = generate_batched_test_data(
            batch, length, head_dim, torch.bfloat16, seed=7
        )
        offsets = None
    executor = check_accuracy(
        chunk_delta_h,
        args=(k, w, u, g, state),
        kwargs={
            "cu_seqlens": offsets,
            "output_final_state": True,
            "save_new_value": False,
        },
        standard={
            "torch.bfloat16": AccuracyStandard(atol=1e-3, rtol=0),
            "torch.float32": AccuracyStandard(atol=1e-3, rtol=0),
        },
    )
    check_performance(executor, enable_perf=False)
