import pytest
import torch
from sgl_kernel_npu.operators.attention import (
    fused_quant_scatter_copy_sparse_flash_attention_v2,
)

from tests.python.utils.accuracy import assert_accuracy, check_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    make_executor,
    require_distinct_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance

perf_shapes = [(1, 0), (4, 126)]


@pytest.fixture(autouse=True)
def cpu_reference_device():
    with torch.device("cpu"):
        yield


@pytest.fixture
def arch35_device():
    pytest.importorskip("torch_npu")
    impl, _ = get_test_impls()
    require_test_impl(fused_quant_scatter_copy_sparse_flash_attention_v2, impl)
    if impl not in ("auto", "ascendc"):
        pytest.skip("The device test requires AscendC")
    return torch.device("npu", torch.npu.current_device())


@pytest.mark.parametrize(
    "graph",
    [
        pytest.param(False, id="npu-eager"),
        pytest.param(True, id="npu-graph-replay"),
    ],
)
@pytest.mark.parametrize("width,prefix", [(1, 0), (4, 126)], ids=["q1", "q4"])
def test_arch35_short_staging_matches_preloaded_attention(
    arch35_device, graph, width, prefix
):
    """Compare a single token and a Q4 request accepting one row across a page."""
    device = arch35_device
    impl, impl_ref = get_test_impls()
    op = fused_quant_scatter_copy_sparse_flash_attention_v2
    compare_reference = not get_skip_acc_check()
    if compare_reference:
        require_distinct_impls(op, impl, impl_ref)
    page = 128
    rng = torch.Generator().manual_seed(197)

    def packed_rows(rows):
        latent = torch.randn(rows, 512, generator=rng).to(torch.float8_e4m3fn)
        rope = torch.randn(rows, 64, generator=rng).to(torch.bfloat16)
        scales = torch.ones(rows, 4)
        return torch.cat([x.view(torch.int8) for x in (latent, rope, scales)], dim=1)

    def ids(values):
        return torch.tensor(values, dtype=torch.int32, device=device)

    logical = packed_rows(2 * page).to(device).view(2, page, 1, 656)
    host = logical.flip([0]).contiguous()
    hbm = torch.zeros_like(host)
    golden = logical.clone()
    query = torch.randn(width, 8, 576, generator=rng).to(device, torch.bfloat16)
    nope, rope = query[..., :512].contiguous(), query[..., 512:].contiguous()
    result = torch.empty_like(nope)
    expected = torch.empty_like(nope)
    topk = torch.full((width, 1, 2048), -1, dtype=torch.int32, device=device)
    ends, length = ids([width]), ids([prefix + width])
    hbm_pages, host_pages = ids([[0, 1]]), ids([[1, 0]])
    zero, row_misses = ids([0]), ids([0] * width)
    empty_union = torch.full((1, 32768), -1, dtype=torch.int32, device=device)
    current = torch.zeros((width, 656), dtype=torch.int8, device=device)
    position = torch.arange(prefix, prefix + width, device=device)
    extent = ids([-1, -1])
    req_to_token = torch.stack((ids([-1] * 256), ids([*range(128, 256), *range(128)])))
    resident = dict(
        current=current,
        positions=position,
        current_valid=torch.ones(width, device=device, dtype=torch.bool),
        request_slots=ids([1]),
        req_to_token=req_to_token,
        resident_end=extent,
        native_lim_plan=True,
    )

    def attention_args(cache, output):
        return (
            nope,
            rope,
            cache,
            host,
            host.data_ptr(),
            hbm_pages,
            host_pages,
            topk,
            topk,
            row_misses,
            ends,
            length,
            zero,
            empty_union,
            empty_union,
            zero,
            576**-0.5,
            output,
        )

    def attention(cache, output, *, backend=impl, **kwargs):
        inputs = attention_args(cache, output)
        if output.device.type == "cpu":
            inputs = tuple(
                value.cpu() if isinstance(value, torch.Tensor) else value
                for value in inputs
            )
        op(*inputs, impl=backend, **kwargs)

    def update(first):
        length.fill_(first + width)
        position.copy_(torch.arange(first, first + width, device=device))
        current.copy_(packed_rows(width).to(device))
        for row in range(width):
            visible = first + row + 1
            topk[row, 0, :visible] = torch.arange(visible, device=device)

    update(prefix)
    if graph:
        attention(hbm, result, **resident)
        torch.npu.synchronize()
        capture = torch.npu.NPUGraph()
        with torch.npu.graph(capture):
            attention(hbm, result, **resident)
        hbm.zero_()
        extent.fill_(-1)

    for first in (prefix, prefix + 1):
        update(first)
        stop = first + width
        golden.view(-1, 656)[first:stop].copy_(current)
        attention(golden, expected)
        if graph:
            capture.replay()
        else:
            attention(hbm, result, **resident)
        assert extent.tolist() == [-1, stop]
        assert torch.equal(hbm.view(-1, 656)[:stop], golden.view(-1, 656)[:stop])
        assert expected.isfinite().all() and expected.abs().max() > 0
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        if compare_reference:
            reference = torch.empty_like(result, device="cpu")
            attention(golden.cpu(), reference, backend=impl_ref)
            assert_accuracy(result.cpu(), reference)

    if not graph:
        # Keep the warmed resident extent and replay the final input values.
        executor = make_executor(
            op,
            attention_args(hbm, result),
            kwargs=resident,
            impl=impl,
            impl_ref=impl_ref,
            accuracy_checked=compare_reference,
        )
        check_performance(executor, enable_perf=(width, prefix) in perf_shapes)


def sparse_miss_inputs(device):
    """One Q1 decode request has 2047 resident hits and one historical C8 miss."""
    page, capacity, top_k = 128, 8192, 2048
    source, slot = capacity, 7
    current_position = source + 1

    def ids(values):
        return torch.tensor(values, device=device, dtype=torch.int32)

    # The extra history page contains a distinct record absent from resident HBM.
    history = torch.zeros((capacity // page + 1, page, 1, 656), dtype=torch.int8)
    history[..., 640:].view(torch.float32).fill_(1)
    record = history.view(-1, 656)[source]
    record[:512].copy_(torch.ones(512).to(torch.float8_e4m3fn).view(torch.int8))
    record[512:640].view(torch.bfloat16).fill_(0.5)
    record[640:].view(torch.float32).copy_(torch.tensor([0.5, 1.0, 1.5, 2.0]))

    # LIM places ordinary misses first. The remaining selected rows are hits.
    slots = torch.arange(slot, slot + top_k, device=device, dtype=torch.int32)
    sources = slots.clone()
    sources[0] = source
    miss_sources = torch.full((1, 32768), -1, dtype=torch.int32, device=device)
    miss_slots = torch.full_like(miss_sources, -1)
    miss_sources[0, 0], miss_slots[0, 0] = source, slot
    query = torch.ones((1, 8, 512), dtype=torch.bfloat16, device=device)
    dram = history.to(device)
    return dict(
        query_nope=query,
        query_rope=torch.zeros_like(query[..., :64]).contiguous(),
        hbm_kv_bytes=dram[:-1].clone(),
        dram_kv_bytes=dram,
        dram_kv_dev_ptr=dram.data_ptr(),
        hbm_block_table=ids([range(capacity // page)]),
        dram_block_table=ids([range(dram.shape[0])]),
        topk_dst_slots=slots.view(1, 1, top_k),
        topk_src_ids=sources.view(1, 1, top_k),
        topk_miss_counts=ids([1]),
        actual_seq_lengths_query=ids([1]),
        # Sparse Q1 schedules attention over the resident capacity (C + Q - 1).
        actual_seq_lengths_kv=ids([capacity]),
        num_cache_tokens=ids([capacity]),
        miss_src_ids=miss_sources,
        miss_dst_slots=miss_slots,
        miss_counts=ids([1]),
        scale_value=576**-0.5,
        attention_out=torch.empty_like(query),
        current=torch.zeros((1, 656), dtype=torch.int8, device=device),
        positions=torch.tensor([current_position], device=device, dtype=torch.int64),
        current_valid=torch.ones(1, device=device, dtype=torch.bool),
        request_slots=ids([1]),
        req_to_token=torch.zeros(
            (2, current_position + 1), device=device, dtype=torch.int32
        ),
        resident_end=ids([-1, -1]),
        native_lim_plan=True,
    )


def test_arch35_q1_sparse_miss_writeback(arch35_device):
    executor = check_accuracy(
        fused_quant_scatter_copy_sparse_flash_attention_v2,
        kwargs=sparse_miss_inputs(arch35_device),
        mutable_kwargs=("hbm_kv_bytes", "attention_out", "resident_end"),
    )
    if not executor.accuracy_checked:
        executor()
