"""A3 HC projection, public dispatch and live graph replay checks."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")
pytest.importorskip("triton")

from sgl_kernel_npu.operators.hyper_conn import hc_mix

from tests.python.utils.common import make_executor
from tests.python.utils.performance import check_performance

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
    if not 250 <= torch.npu.get_soc_version() < 260:
        pytest.skip("requires A3")
    from sgl_kernel_npu.implementation.triton.hyper_conn.hc_cube import project

    args = generate_data(rows)
    x, down = args[:2]
    # A valid unsupported row count must keep the general projection.
    small = (x[:3], *args[1:])
    torch.testing.assert_close(
        hc_mix(*small, impl="triton"), hc_mix(*small), atol=0, rtol=0
    )
    with pytest.raises(ValueError, match="contiguous"):
        hc_mix(x, down[:, ::2], *args[2:], impl="triton")

    # Check raw projection independently of mix. Compare against a CPU FP32 sum.
    ref = torch.nn.functional.linear(x.cpu().float(), down.cpu().float())
    torch.testing.assert_close(
        project(x, down).cpu().float(), ref, atol=0.002, rtol=0.008
    )
    before = hc_mix(*args, impl="triton")
    if rows in (8, 32, 64):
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
        y = hc_mix(*args, impl="triton")
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(y, before, atol=0, rtol=0)

    # A stale prepacked weight or graph with a captured copy will fail here.
    down.neg_()
    graph.replay()
    torch.npu.synchronize()
    assert not torch.equal(y, before)
    if rows in (8, 32, 64):
        torch.testing.assert_close(y, hc_mix(*args), atol=0, rtol=0)
    torch.testing.assert_close(y, hc_mix(*args, impl="triton"), atol=0, rtol=0)
    torch.testing.assert_close(y, hc_mix(*args), atol=0.015625, rtol=0.016)
    executor = make_executor(
        hc_mix, args=args, impl="triton", impl_ref="auto", accuracy_checked=True
    )
    check_performance(executor, enable_perf=rows in perf_shape)


@pytest.mark.parametrize(
    "rows,hc,hs",
    [(17, 1, 256), (32, 2, 1024), (64, 4, 2048), (96, 4, 4096), (128, 8, 1024)],
)
@torch.inference_mode()
def test_hc_gate_combine_norm_replay(rows, hc, hs):
    from sgl_kernel_npu.operators.hyper_conn import hc_combine
    from sgl_kernel_npu.operators.norm import grouped_gemma_rmsnorm

    torch.manual_seed(123)
    block = torch.randn(rows, hs, dtype=torch.bfloat16, device="npu")
    residual = torch.randn(rows, hc * hs, dtype=torch.bfloat16, device="npu")
    normed = torch.randn_like(residual)
    gate = torch.randn(hc, hc * hs, dtype=torch.bfloat16, device="npu") / 90
    weight = torch.randn(hc * hs, dtype=torch.bfloat16, device="npu")
    args = (block, residual, normed, gate, hc, hs)

    def fused():
        return hc_combine(*args, norm_weight=weight, norm_eps=1e-6, impl="triton")

    fused()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        y, yn = fused()
    for _ in range(8):
        graph.replay()
        torch.npu.synchronize()
        ref = hc_combine(*args, impl="triton")
        ref_norm = grouped_gemma_rmsnorm(ref, weight, hs, 1e-6)
        torch.testing.assert_close(y, ref, atol=0, rtol=0)
        torch.testing.assert_close(yn, ref_norm, atol=0, rtol=0)
        normed.normal_()
        residual.normal_()
        gate.normal_().div_(90)
        weight.normal_()
