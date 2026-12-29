"""Compressed KV and Index-K use the same positions at different precision."""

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


perf_shape = [(32, 512), (512, 512)]


@pytest.fixture(autouse=True)
def require_arch35():
    from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

    if get_hardware().generation != Generation.ARCH35:
        pytest.skip("requires Ascend 950")


def generate_data(rows, width, index_dtype=torch.int32):
    latent = torch.randn(rows, width, dtype=torch.bfloat16, device="npu")
    phase = torch.randn(129, 32).repeat_interleave(2, -1)
    positions = torch.arange(rows, dtype=torch.int64) * 67 % 129
    slots = torch.arange(rows, dtype=index_dtype)
    slots[::3] = -1
    return latent, positions.npu(), slots.npu(), phase.cos().npu(), phase.sin().npu()


def _check_unfused(actual, args):
    x, pos, _, cos, sin = args
    if x.size(0) and x.size(1) == 512:
        from sgl_kernel_npu.operators.rope import inplace_partial_rotary_mul

        y = x.clone()
        inplace_partial_rotary_mul(
            y[:, None, None, :],
            cos.index_select(0, pos).bfloat16()[:, None, None, :],
            sin.index_select(0, pos).bfloat16()[:, None, None, :],
            rotary_mode="interleave",
            partial_slice=[448, 512],
        )
        torch.testing.assert_close(actual[0], y, rtol=0, atol=0)


@pytest.mark.parametrize(
    "rows,width", [(0, 512), (1, 64), (7, 128), (32, 512), (512, 512), (31, 1024)]
)
def test_compressed_index_rope(rows, width):
    from sgl_kernel_npu.operators.indexer import compressed_index_rope

    args = generate_data(rows, width, torch.int64 if rows == 7 else torch.int32)
    original = args[0].clone()
    executor = check_accuracy(compressed_index_rope, args, standard=EXACT)
    if executor.accuracy_checked:
        torch.testing.assert_close(args[0], original, rtol=0, atol=0)
        _check_unfused(executor(), args)
    check_performance(executor, enable_perf=(rows, width) in perf_shape)


@pytest.mark.extra_checks
def test_compressed_index_rope_replay():
    from sgl_kernel_npu.operators.indexer import compressed_index_rope

    impl, ref = get_test_impls()
    if get_skip_acc_check() or impl == "torch_native":
        pytest.skip("replay requires an independent accuracy check on NPU")
    require_distinct_impls(compressed_index_rope, impl, ref)

    args = generate_data(32, 512)
    compressed_index_rope(*args, impl=impl)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out = compressed_index_rope(*args, impl=impl)
    for offset in (1, 33):
        args[0].normal_()
        args[1].add_(offset).remainder_(129)
        args[2].copy_(torch.arange(32, dtype=torch.int32) + offset)
        graph.replay()
        torch.testing.assert_close(
            out, compressed_index_rope(*args, impl=ref), rtol=0, atol=0
        )
        _check_unfused(out, args)


@pytest.mark.extra_checks
def test_compressed_index_rope_padding_and_guards():
    from sgl_kernel_npu.operators.indexer import compressed_index_rope

    x, pos, slots, cos, sin = generate_data(3, 512)
    pos.copy_(torch.tensor([128, -1, 129], dtype=torch.int64))
    executor = check_accuracy(
        compressed_index_rope, (x, pos, slots, cos, sin), standard=EXACT
    )
    if executor.accuracy_checked:
        _, c, s, loc = executor()
        assert loc.tolist() == [-1, -1, -1]
        assert torch.equal(c.cpu(), cos.cpu()[[128, 0, 0]])
        assert torch.equal(s.cpu(), sin.cpu()[[128, 0, 0]])
    for bad in [
        (x.float(), pos, slots, cos, sin),
        (x, pos, slots[:1], cos, sin),
        (x[:, ::2], pos, slots, cos, sin),
        (x, pos, slots, cos, sin[:64]),
    ]:
        with pytest.raises(ValueError):
            compressed_index_rope(*bad)
