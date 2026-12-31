# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V4.1 Flash routing on arch35."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")

from sgl_kernel_npu.operators.moe import bf16_mega_gate
from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

# Restore the single-device fixture overridden for distributed MoE workers.
from tests.python.conftest import configure_public_interface_test  # noqa: F401
from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance

perf_shape = [(1, 5120, 384, 6), (128, 5120, 384, 6)]


def generate_data(shape):
    rows, hidden, experts, k = shape
    # Exact BF16 projections and separated logits avoid ties at the cutoff.
    x = torch.zeros((rows, hidden), dtype=torch.bfloat16)
    x[:, 0] = 1
    weight = torch.zeros((experts, hidden), dtype=x.dtype)
    weight[:, 0] = torch.linspace(-2, 2, experts).bfloat16()
    bias = torch.arange(experts, dtype=torch.float32) / 16
    return (x, weight, k), bias


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param(perf_shape[0], id="decode-no-bias"),
        pytest.param(perf_shape[1], id="prefill-bias"),
        pytest.param((7, 5120, 384, 6), id="mixed-fixed-image-padding"),
        pytest.param((2, 5120, 384, 32), id="topk-32"),
    ],
)
def test_bf16_mega_gate(shape):
    if get_hardware().generation != Generation.ARCH35:
        pytest.skip("MegaGate requires arch35")
    if not hasattr(pytest.importorskip("deep_gemm"), "bf16_mega_gate"):
        pytest.skip("DeepGEMM-Ascend MegaGate is unavailable")
    args, bias = generate_data(shape)
    rows, _, experts, k = shape
    kwargs = dict(bias=bias if rows > 1 else None, routed_scaling_factor=2.5)
    if rows == 7:
        row = torch.arange(rows)
        kwargs.update(
            mask=row != 6,
            image_bias=-bias,
            image_token_mask=row % 2 == 1,
            fix_routing_mask=(row == 2) | (row == 6),
            unmapped_topk_idx=torch.arange(k).repeat(rows, 1),
            to_physical_map=torch.arange(experts * 3, dtype=torch.int32).view(
                experts, 3
            ),
            # Two replicas alone cannot distinguish odd replica multipliers.
            logical_count=2 + torch.arange(experts, dtype=torch.int32) % 2,
            ep_rank=1,
            out=(torch.empty((rows, k), dtype=torch.int64), torch.empty((rows, k))),
        )
    executor = check_accuracy(
        bf16_mega_gate,
        args=args,
        kwargs=kwargs,
        mutable_kwargs=("out", "unmapped_topk_idx") if rows == 7 else (),
    )
    if "out" in kwargs:
        ids, weights = executor()
        assert ids.data_ptr() == kwargs["out"][0].data_ptr()
        assert weights.data_ptr() == kwargs["out"][1].data_ptr()
    check_performance(executor, enable_perf=shape in perf_shape)


@pytest.mark.extra_checks
def test_unpaired_image_bias():
    args, bias = generate_data(perf_shape[0])
    with pytest.raises(ValueError, match="image_token_mask"):
        bf16_mega_gate(*args, image_bias=bias)


@pytest.mark.extra_checks
def test_overlapping_logical_and_output_ids():
    args, _ = generate_data(perf_shape[0])
    ids = torch.empty(7, dtype=torch.int64)
    with pytest.raises(ValueError, match="overlap"):
        bf16_mega_gate(
            *args,
            unmapped_topk_idx=ids[:6].view(1, 6),
            out=(ids[1:].view(1, 6), torch.empty(1, 6)),
        )
