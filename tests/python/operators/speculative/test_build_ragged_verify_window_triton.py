import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance

perf_shape = [(8, 6, 48)]


def generate_test_data(bs, width, padded_total, *, int64_ids=False):
    max_seq = 128
    max_reqs = max(bs + 4, 8)
    gamma = max(width - 1, 0)
    verify_lens = (
        torch.tensor([(i % width) + 1 for i in range(bs)], dtype=torch.int32)
        if bs > 0
        else torch.empty((0,), dtype=torch.int32)
    )
    if bs > 0 and int(verify_lens.sum()) > padded_total:
        verify_lens = torch.ones((bs,), dtype=torch.int32)
    prefix_lens = torch.arange(bs, dtype=torch.int32) * 3 + 4
    req_pool_indices = torch.arange(bs, dtype=torch.int32) + 1
    req_to_token = (
        torch.arange(max_reqs * max_seq, dtype=torch.int32).reshape(max_reqs, max_seq)
        + 100
    )
    id_dtype = torch.int64 if int64_ids else torch.int32
    offset = 2**40 if int64_ids else 1000
    draft_block_ids = (
        torch.arange(bs * max(width, 1), dtype=id_dtype).reshape(bs, max(width, 1))
        + offset
    )
    draft_tokens = (
        torch.arange(bs * gamma, dtype=id_dtype).reshape(bs, gamma) + offset + 5000
    )
    return {
        "verify_lens": verify_lens,
        "prefix_lens": prefix_lens,
        "req_pool_indices": req_pool_indices,
        "req_to_token": req_to_token,
        "draft_block_ids": draft_block_ids,
        "draft_tokens": draft_tokens,
        "padded_total": padded_total,
        "verify_num_draft_tokens": width,
    }


@pytest.mark.parametrize(
    "bs,width,padded_total",
    [
        pytest.param(1, 1, 4, id="single-anchor-only"),
        pytest.param(4, 6, 24, id="dspark-compact-b4-t24"),
        pytest.param(8, 6, 48, id="dspark-compact-b8-t48"),
        pytest.param(16, 6, 64, id="dspark-compact-b16-t64"),
    ],
)
def test_build_ragged_verify_window(bs, width, padded_total):
    from sgl_kernel_npu.operators.speculative import build_ragged_verify_window_triton

    kwargs = generate_test_data(bs, width, padded_total)
    executor = check_accuracy(build_ragged_verify_window_triton, kwargs=kwargs)
    check_performance(executor, enable_perf=(bs, width, padded_total) in perf_shape)


@pytest.mark.extra_checks
@pytest.mark.parametrize("backend", ["triton", "torch_native"])
@pytest.mark.parametrize("int64_ids", [False, True], ids=["int32-ids", "int64-ids"])
@pytest.mark.parametrize(
    "verify_lens_list,width,padded_total",
    [
        pytest.param([], 6, 8, id="empty-batch-padded"),
        pytest.param([2, 0, 3], 6, 8, id="zero-length-row-and-tail-pad"),
        pytest.param([1, 1], 1, 4, id="anchor-only-width1"),
        pytest.param([6, 2, 4, 1], 6, 16, id="ragged-mixed-lengths"),
    ],
)
def test_build_ragged_verify_window_contract(
    backend, int64_ids, verify_lens_list, width, padded_total
):
    from sgl_kernel_npu.operators.speculative import build_ragged_verify_window_triton

    bs = len(verify_lens_list)
    kwargs = generate_test_data(bs, width, padded_total, int64_ids=int64_ids)
    kwargs["verify_lens"] = torch.tensor(verify_lens_list, dtype=torch.int32)
    ref_inputs = {
        k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in kwargs.items()
    }
    device = torch.get_default_device()
    inputs = {
        k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in kwargs.items()
    }

    expected = build_ragged_verify_window_triton(**ref_inputs, impl="torch_native")
    actual = build_ragged_verify_window_triton(**inputs, impl=backend)

    assert len(actual) == 4
    for out, ref in zip(actual, expected):
        assert out.dtype == torch.int64
        assert out.device == inputs["verify_lens"].device
        assert torch.equal(out.cpu(), ref.cpu())
