# SPDX-License-Identifier: Apache-2.0

import pytest

torch = pytest.importorskip("torch")
from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance
from tests.python.utils.vision import FULL_ROWS, LOCAL_ROWS, generate_data

_MLP_WIDTH = 2816
perf_shape = [(FULL_ROWS, _MLP_WIDTH)]


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((1, 1), id="edge-1x1"),
        pytest.param((137, 1056), marks=pytest.mark.extra_checks, id="tail-137x1056"),
        pytest.param((LOCAL_ROWS, _MLP_WIDTH), id="tp4-local-2148"),
        pytest.param((FULL_ROWS, _MLP_WIDTH), id="image-2400x1700"),
    ],
)
def test_swiglu(shape):
    from sgl_kernel_npu.operators.activation import swiglu

    tokens, width = shape
    x = generate_data(tokens, 2 * width)
    executor = check_accuracy(swiglu, args=(x,))
    check_performance(executor, enable_perf=shape in perf_shape)


def _bf16_reference(x):
    gate, up = x.chunk(2, dim=-1)
    return torch.nn.functional.silu(gate) * up


@pytest.mark.extra_checks
def test_silu_into_projection_grid():
    from sgl_kernel_npu.operators.activation import swiglu

    # A rank owns a contiguous interval. Test the tail of both tile axes
    # and ensure the kernel leaves adjacent ranks' rows untouched.
    rows, width = 67, 288
    x = generate_data(rows, 2 * width)
    grid = x.new_zeros(rows + 2, width)
    local = grid[1:-1]
    result = swiglu(x, out=local, impl="triton")
    assert result is local
    expected = _bf16_reference(x)
    torch.testing.assert_close(local, expected, rtol=0, atol=0)
    assert not grid[0].any() and not grid[-1].any()


@pytest.mark.extra_checks
def test_silu_rounds_before_multiply():
    from sgl_kernel_npu.operators.activation import swiglu

    # This pair distinguishes BF16 SiLU from a single final BF16 cast.
    x = torch.tensor([[-2.0, 5.0]], dtype=torch.bfloat16)
    gate, up = x.chunk(2, dim=-1)
    expected = _bf16_reference(x)
    late_cast = (torch.nn.functional.silu(gate.float()) * up).to(x.dtype)
    assert not torch.equal(expected, late_cast)
    torch.testing.assert_close(swiglu(x, impl="triton"), expected, atol=0, rtol=0)


@pytest.mark.parametrize("offset", [0, 1], ids=["aligned", "offset-one-bf16"])
@pytest.mark.extra_checks
def test_changing_grid_and_alignment(offset):
    from sgl_kernel_npu.operators.activation import swiglu

    # Offset one BF16 element without changing shape or contiguity.
    for tokens in (1, 128, 131, 32):
        x = (
            generate_data(tokens + 1, 512)
            .flatten()[offset : offset + tokens * 512]
            .view(tokens, 512)
        )
        torch.testing.assert_close(
            swiglu(x, impl="triton"),
            _bf16_reference(x),
            atol=0,
            rtol=0,
        )


@pytest.mark.extra_checks
def test_silu_launches_on_input_device():
    from sgl_kernel_npu.operators.activation import swiglu

    if torch.npu.device_count() < 2:
        pytest.skip("requires two NPUs")
    # Launch first on a different device, then reuse both compiled kernels.
    with torch.npu.device(0):
        for device in ("npu:1", "npu:0", "npu:1", "npu:0"):
            x = torch.randn(17, 512, device=device, dtype=torch.bfloat16)
            actual = swiglu(x, impl="triton")
            assert torch.npu.current_device() == 0
            expected = _bf16_reference(x)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.extra_checks
def test_cached_silu_follows_capture_stream():
    from sgl_kernel_npu.operators.activation import swiglu

    x = generate_data(17, 512)
    # Warm up on the default stream. A cached launch must still be captured
    # on the new stream and write the updated result on each replay.
    out = swiglu(x, impl="triton")
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=True):
        swiglu(x, out=out, impl="triton")
    torch.npu.synchronize()
    for _ in range(2):
        x.normal_()
        torch.npu.synchronize()
        graph.replay()
        torch.npu.synchronize()
        expected = _bf16_reference(x)
        torch.testing.assert_close(out, expected, atol=0, rtol=0)


@pytest.mark.extra_checks
def test_invalid_layouts():
    from sgl_kernel_npu.operators.activation import swiglu

    x = generate_data(7, 64)
    with pytest.raises(ValueError, match="even"):
        swiglu(generate_data(7, 65), impl="triton")
    with pytest.raises(ValueError, match="contiguous"):
        swiglu(x.T, impl="triton")
    with pytest.raises(ValueError, match="overlap"):
        swiglu(x, out=x.view(-1, 32)[:7], impl="triton")

    with pytest.raises(ValueError, match="last dimension"):
        swiglu(x, dim=0, impl="triton")
    with pytest.raises(ValueError, match="triton"):
        swiglu(x, out=x.new_empty(7, 32))
