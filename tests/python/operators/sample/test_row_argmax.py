import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance

perf_shape = [(8, 129280)]


def generate_test_data(rows, vocab):
    x = torch.randn(rows, vocab, dtype=torch.float32)
    if rows:
        x[:, 0] = 100
        x[:, -1] = 100
    return x


@pytest.mark.parametrize(
    "rows,vocab",
    [
        pytest.param(0, 17, id="empty-batch"),
        pytest.param(1, 8192, id="single-row-exact-tile"),
        pytest.param(1, 8193, id="single-row-cross-tile"),
        pytest.param(8, 4097, id="batched-odd-vocab"),
        # DeepSeek-V4-Flash DSpark vocabulary; batch is an example workload.
        pytest.param(8, 129280, id="deepseek-v4-flash-vocab-b8"),
        pytest.param(16, 248320, id="qwen4-vocab-b16"),
    ],
)
def test_row_argmax(rows, vocab):
    from sgl_kernel_npu.operators.sample import row_argmax

    x = generate_test_data(rows, vocab)
    executor = check_accuracy(row_argmax, args=(x,))
    check_performance(executor, enable_perf=(rows, vocab) in perf_shape)


def _assert_triton_matches_cpu_and_expected(x_npu, expected_idx=None):
    from sgl_kernel_npu.operators.sample import row_argmax

    ref_cpu = x_npu.cpu().argmax(dim=-1)
    out = row_argmax(x_npu, impl="triton")
    torch.npu.synchronize()
    out_cpu = out.cpu()
    assert torch.equal(out_cpu, ref_cpu)
    if expected_idx is not None:
        assert torch.all(out_cpu == int(expected_idx))


def test_row_argmax_triton_nan_inf_ties_and_non_contiguous():
    pytest.importorskip("torch_npu")
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("Requires Ascend NPU")

    device = torch.device("npu")
    rows, vocab = 8, 248320

    # Ties within the same tile and across tile boundaries select the leftmost index.
    x = torch.full((rows, vocab), -1.0, dtype=torch.float32, device=device)
    x[:, 50] = 9.0
    x[:, 5000] = 9.0
    _assert_triton_matches_cpu_and_expected(x, expected_idx=50)

    x = torch.full((rows, vocab), -1.0, dtype=torch.float32, device=device)
    x[:, 8190] = 9.0
    x[:, 240000] = 9.0
    _assert_triton_matches_cpu_and_expected(x, expected_idx=8190)

    # +inf mixed with NaN must select the first NaN (same tile and cross tile).
    x = torch.full((rows, vocab), -1.0, dtype=torch.float32, device=device)
    x[:, 10] = float("inf")
    x[:, 500] = float("nan")
    x[:, 600] = float("inf")
    _assert_triton_matches_cpu_and_expected(x, expected_idx=500)

    x = torch.full((rows, vocab), -1.0, dtype=torch.float32, device=device)
    x[:, 10] = float("inf")
    x[:, 12345] = float("nan")
    _assert_triton_matches_cpu_and_expected(x, expected_idx=12345)

    # All-NaN rows return index 0; multiple NaNs across tiles return global first NaN.
    x = torch.full((rows, vocab), float("nan"), dtype=torch.float32, device=device)
    _assert_triton_matches_cpu_and_expected(x, expected_idx=0)

    x = torch.randn((rows, vocab), dtype=torch.float32, device=device)
    x[:, 8192] = float("nan")
    x[:, 16384] = float("nan")
    x[:, vocab - 1] = float("nan")
    _assert_triton_matches_cpu_and_expected(x, expected_idx=8192)

    # Non-contiguous row strides with NaN-poisoned padding.
    full = torch.randn((rows, vocab + 128), dtype=torch.float32, device=device)
    full[:, vocab:] = float("nan")
    x = full[:, :vocab]
    x[:, vocab - 1] = float("nan")
    _assert_triton_matches_cpu_and_expected(x, expected_idx=vocab - 1)

    full = torch.full((rows, vocab + 128), -5.0, dtype=torch.float32, device=device)
    full[:, vocab:] = float("nan")
    x = full[:, :vocab]
    x[:, 42] = 3.0
    _assert_triton_matches_cpu_and_expected(x, expected_idx=42)

    # Uniform +/-inf rows return index 0.
    _assert_triton_matches_cpu_and_expected(
        torch.full((rows, vocab), float("-inf"), dtype=torch.float32, device=device),
        expected_idx=0,
    )
    _assert_triton_matches_cpu_and_expected(
        torch.full((rows, vocab), float("inf"), dtype=torch.float32, device=device),
        expected_idx=0,
    )


def test_row_argmax_triton_npu_graph_replay():
    pytest.importorskip("torch_npu")
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("Requires Ascend NPU")

    from sgl_kernel_npu.operators.sample import row_argmax

    device = torch.device("npu")
    x = torch.randn((128, 248320), dtype=torch.float32, device=device)
    _ = row_argmax(x, impl="triton")
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        y = row_argmax(x, impl="triton")
    torch.npu.synchronize()

    for step in range(4):
        x.normal_()
        if step == 1:
            x[:, 10] = float("inf")
            x[:, 777] = float("nan")
        elif step == 2:
            x.fill_(float("nan"))
        graph.replay()
        torch.npu.synchronize()
        assert torch.equal(y.cpu(), x.cpu().argmax(dim=-1))
