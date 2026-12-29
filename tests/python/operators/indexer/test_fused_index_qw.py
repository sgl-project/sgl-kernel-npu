"""Check the public Index-Q operator against the unfused Ascend path."""

import pytest
import torch

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    require_distinct_impls,
)
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

EXACT = {
    dtype: AccuracyStandard(atol=0, rtol=0)
    for dtype in ("torch.float32", "torch.bfloat16")
}


perf_shape = [(32, 4096), (512, 4096), (32, 36864)]
WEIGHT_SCALE = 128**-0.5 * 32**-0.5


@pytest.fixture(autouse=True)
def require_arch35():
    from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware
    from sgl_kernel_npu.operators.utils.tilelang_utils import tilelang_arch35_api_ready

    if get_hardware().generation != Generation.ARCH35:
        pytest.skip("requires Ascend 950")
    if get_test_impls()[0] == "auto" and not tilelang_arch35_api_ready():
        pytest.skip("requires TileLang-Ascend with SimdVF")


def generate_data(rows, stride):
    joined = torch.randn(rows, stride, dtype=torch.bfloat16, device="npu")
    # The last 4096 features can be a view into a joint attention and Index-Q projection.
    q = joined[:, -4096:].view(rows, 32, 128)
    if rows:
        q[0, 0, :32] = 0
    phase = torch.randn(rows, 32).repeat_interleave(2, dim=-1)
    cos, sin = phase.cos().bfloat16().npu(), phase.sin().bfloat16().npu()
    w = torch.randn(rows, 32, dtype=torch.bfloat16, device="npu")
    return q, cos, sin, w, WEIGHT_SCALE


def _check(out, args, native_weights):
    from sgl_kernel_npu.operators.quant import dynamic_mx_quant
    from sgl_kernel_npu.operators.rope import inplace_partial_rotary_mul

    q, cos, sin, w, scale = args
    rows = q.shape[0]
    if rows:
        import torch_npu

        x = q.clone(memory_format=torch.contiguous_format)
        inplace_partial_rotary_mul(
            x.unsqueeze(1),
            cos[:, None, None, :],
            sin[:, None, None, :],
            rotary_mode="interleave",
            partial_slice=[64, 128],
        )
        packed, scales = dynamic_mx_quant(x, dst_type=torch_npu.float4_e2m1fn_x2)
    else:
        packed = q.new_empty((0, 32, 64), dtype=torch.uint8)
        scales = q.new_empty((0, 32, 4), dtype=torch.uint8)
    weights = w * scale
    expected = (
        packed.view(torch.uint8).view(rows, 32, 64),
        scales.view(torch.uint8).view(rows, 32, 2, 2),
        weights if native_weights else weights.float(),
    )
    for actual, ref in zip(out, expected, strict=True):
        torch.testing.assert_close(actual, ref, atol=0, rtol=0)


@pytest.mark.parametrize("native_weights", [False, True])
@pytest.mark.parametrize(
    "rows,stride",
    [(0, 4096), (1, 4096), (7, 36864), (32, 4096), (32, 36864), (512, 4096)],
)
def test_fused_index_qw(rows, stride, native_weights):
    from sgl_kernel_npu.operators.indexer import fused_index_qw

    args = generate_data(rows, stride)
    q_before = args[0].clone()
    executor = check_accuracy(
        fused_index_qw, args, kwargs={"native_weights": native_weights}, standard=EXACT
    )
    if executor.accuracy_checked:
        torch.testing.assert_close(args[0], q_before, rtol=0, atol=0)
        _check(executor(), args, native_weights)
    check_performance(executor, enable_perf=(rows, stride) in perf_shape)


@pytest.mark.extra_checks
@pytest.mark.parametrize("stride", [4096, 36864])
def test_fused_index_qw_replay(stride):
    from sgl_kernel_npu.operators.indexer import fused_index_qw

    impl, ref = get_test_impls()
    if get_skip_acc_check() or impl == "torch_native":
        pytest.skip("replay requires an independent accuracy check on NPU")
    require_distinct_impls(fused_index_qw, impl, ref)

    args = generate_data(32, stride)
    fused_index_qw(*args, impl=impl)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out = fused_index_qw(*args, impl=impl)
    for _ in range(2):
        for dst, src in zip(args[:4], generate_data(32, stride)[:4], strict=True):
            dst.copy_(src)
        graph.replay()
        torch.testing.assert_close(out, fused_index_qw(*args, impl=ref), rtol=0, atol=0)
        _check(out, args, False)


@pytest.mark.extra_checks
def test_fused_index_qw_invalid_inputs():
    from sgl_kernel_npu.operators.indexer import fused_index_qw

    q, c, s, w, scale = generate_data(2, 4096)
    for bad in [
        (q.float(), c, s, w, scale),
        (q[:, ::2], c, s, w, scale),
        (q, c[:1], s, w, scale),
        (q, c, s, w.float(), scale),
        (q, c, s, w, float("nan")),
    ]:
        with pytest.raises(ValueError):
            fused_index_qw(*bad)
