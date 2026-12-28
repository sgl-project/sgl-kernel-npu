"""A3 HC projection, public dispatch and live graph replay checks."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")
triton = pytest.importorskip("triton")

from sgl_kernel_npu.operators.hyper_conn import can_use_hc_mix_cube, hc_mix

from tests.python.utils.common import make_executor
from tests.python.utils.performance import check_performance

# Qwen4 with 64 requests and 8, 4, 2 or 1 attention groups.
perf_shape = [8, 16, 32, 64]


def generate_data(rows):
    torch.manual_seed(2026 + rows)
    x = torch.randn(rows, 8192, dtype=torch.bfloat16, device="npu")
    down = torch.randn(256, 8192, device="npu").div_(8192**0.5).bfloat16()
    up = torch.randn(8192, 256, device="npu").div_(16).bfloat16()
    return x, down, up, 4, 2048


@pytest.mark.parametrize("rows", perf_shape)
@torch.inference_mode()
def test_hc_cube(rows):
    if triton.runtime.driver.active.get_current_target().arch != "Ascend910_9362":
        pytest.skip("requires Ascend910_9362")
    from sgl_kernel_npu.implementation.triton.hyper_conn.hc_cube import project

    args = generate_data(rows)
    x, down = args[:2]
    assert can_use_hc_mix_cube(*args)
    assert not can_use_hc_mix_cube(x[:3], *args[1:])
    assert not can_use_hc_mix_cube(x, down[:, ::2], *args[2:])
    with pytest.raises(ValueError, match="triton_cube"):
        hc_mix(x[:3], *args[1:], impl="triton_cube")

    # Check raw projection independently of mix. Compare against a CPU FP32 sum.
    ref = torch.nn.functional.linear(x.cpu().float(), down.cpu().float())
    torch.testing.assert_close(
        project(x, down).cpu().float(), ref, atol=0.002, rtol=0.008
    )
    before = hc_mix(*args, impl="triton_cube")
    if rows in (8, 32):
        # A different K traversal can pass the FP32 tolerance yet flip a greedy token.
        # Make cancellation order observable even when random BF16 outputs agree.
        ones = torch.ones_like(x)
        probe = torch.zeros_like(down)
        probe[:, 0] = 2**42
        probe[:, 16] = -(2**42)
        probe[:, 2048] = 1
        torch.testing.assert_close(
            project(ones, probe),
            torch.nn.functional.linear(ones, probe),
            atol=0,
            rtol=0,
        )
        torch.testing.assert_close(
            project(x, down), torch.nn.functional.linear(x, down), atol=0, rtol=0
        )
        torch.testing.assert_close(before, hc_mix(*args), atol=0, rtol=0)
    torch.testing.assert_close(before, hc_mix(*args), atol=0.015625, rtol=0.016)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        y = hc_mix(*args, impl="triton_cube")
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(y, before, atol=0, rtol=0)

    # A stale prepacked weight or graph with a captured copy will fail here.
    down.neg_()
    graph.replay()
    torch.npu.synchronize()
    assert not torch.equal(y, before)
    if rows in (8, 32):
        torch.testing.assert_close(y, hc_mix(*args), atol=0, rtol=0)
    torch.testing.assert_close(y, hc_mix(*args, impl="triton_cube"), atol=0, rtol=0)
    torch.testing.assert_close(y, hc_mix(*args), atol=0.015625, rtol=0.016)
    executor = make_executor(
        hc_mix, args=args, impl="triton_cube", impl_ref="auto", accuracy_checked=True
    )
    check_performance(executor, enable_perf=rows in perf_shape)
