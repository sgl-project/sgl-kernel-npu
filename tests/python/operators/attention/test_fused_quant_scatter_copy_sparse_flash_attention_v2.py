import pytest
import torch
from sgl_kernel_npu.operators.attention import (
    fused_quant_scatter_copy_sparse_flash_attention_v2,
)
from sgl_kernel_npu.operators.attention.fused_quant_scatter_copy_sparse_flash_attention_v2 import (
    validate_fused_fp8_kv_layout,
)

from tests.python.utils.accuracy import assert_accuracy, check_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    make_executor,
    require_distinct_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance

MUTABLE_OUTPUTS = ("hbm_kv_bytes", "attention_out", "resident_end")
PERF_CASES = [(1, 0, "eager"), (4, 126, "eager")]


@pytest.mark.extra_checks
def test_fused_fp8_kv_layout():
    validate_fused_fp8_kv_layout(
        kv_lora_rank=512, qk_rope_head_dim=64, index_head_dim=128, page_size=128
    )


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    ("field", "value"),
    [
        pytest.param("kv_lora_rank", 256, id="wrong_nope_width"),
        pytest.param("qk_rope_head_dim", 0, id="missing_rope"),
        pytest.param("index_head_dim", 64, id="wrong_index_width"),
        pytest.param("page_size", 64, id="short_page"),
    ],
)
def test_reject_invalid_fused_fp8_kv_layout(field, value):
    layout = dict(
        kv_lora_rank=512, qk_rope_head_dim=64, index_head_dim=128, page_size=128
    )
    layout[field] = value
    with pytest.raises(ValueError, match=f"{field}={value}"):
        validate_fused_fp8_kv_layout(**layout)


def generate_test_data(width, prefix, mode):
    device = torch.device("npu", torch.npu.current_device())
    if mode == "sparse":
        return sparse_miss_inputs(device, prefix), [{}]

    rng = torch.Generator(device="cpu").manual_seed(197)
    page = 128

    def packed_rows(rows):
        latent = torch.randn(rows, 512, generator=rng, device="cpu").to(
            torch.float8_e4m3fn
        )
        rope = torch.randn(rows, 64, generator=rng, device="cpu").to(torch.bfloat16)
        scales = torch.ones(rows, 4, device="cpu")
        return torch.cat(
            [x.view(torch.int8) for x in (latent, rope, scales)], dim=1
        ).to(device)

    def ids(values):
        return torch.tensor(values, dtype=torch.int32, device=device)

    history = packed_rows(2 * page).view(2, page, 1, 656).flip([0]).contiguous()
    query = torch.randn(width, 8, 576, generator=rng, device="cpu").to(
        device, torch.bfloat16
    )
    nope = query[..., :512].contiguous()
    topk = torch.full((width, 1, 2048), -1, dtype=torch.int32, device=device)
    empty_union = torch.full((1, 32768), -1, dtype=torch.int32, device=device)
    inputs = dict(
        query_nope=nope,
        query_rope=query[..., 512:].contiguous(),
        hbm_kv_bytes=torch.zeros_like(history),
        dram_kv_bytes=history,
        dram_kv_dev_ptr=history.data_ptr(),
        hbm_block_table=ids([[0, 1]]),
        dram_block_table=ids([[1, 0]]),
        topk_dst_slots=topk,
        topk_src_ids=topk,
        topk_miss_counts=ids([0] * width),
        actual_seq_lengths_query=ids([width]),
        actual_seq_lengths_kv=ids([prefix + width]),
        num_cache_tokens=ids([0]),
        miss_src_ids=empty_union,
        miss_dst_slots=empty_union,
        miss_counts=ids([0]),
        scale_value=576**-0.5,
        attention_out=torch.zeros_like(nope),
        current=torch.empty((width, 656), dtype=torch.int8, device=device),
        positions=torch.empty(width, dtype=torch.int64, device=device),
        current_valid=torch.ones(width, device=device, dtype=torch.bool),
        request_slots=ids([1]),
        req_to_token=ids([[-1] * 256, [*range(128, 256), *range(128)]]),
        resident_end=ids([-1, -1]),
        native_lim_plan=True,
    )
    # The second call accepts one token and reuses the first call's resident cache.
    steps = []
    for first in (prefix, prefix + 1):
        selected = torch.full_like(topk, -1)
        for row in range(width):
            visible = first + row + 1
            selected[row, 0, :visible] = torch.arange(visible, device=device)
        steps.append(
            dict(
                actual_seq_lengths_kv=ids([first + width]),
                positions=torch.arange(first, first + width, device=device),
                current=packed_rows(width),
                topk_dst_slots=selected,
            )
        )
    return inputs, steps


def sparse_miss_inputs(device, prefix):
    """One Q1 decode request has 2047 resident hits and one historical C8 miss."""
    page, capacity, top_k = 128, 8192, 2048
    source, slot = prefix - 1, 7
    current_position = prefix

    def ids(values):
        return torch.tensor(values, device=device, dtype=torch.int32)

    # The extra history page contains a distinct record absent from resident HBM.
    history = torch.zeros(
        (capacity // page + 1, page, 1, 656), dtype=torch.int8, device="cpu"
    )
    history[..., 640:].view(torch.float32).fill_(1)
    record = history[-1, source % page, 0]
    record[:512].copy_(
        torch.ones(512, device="cpu").to(torch.float8_e4m3fn).view(torch.int8)
    )
    record[512:640].view(torch.bfloat16).fill_(0.5)
    record[640:].view(torch.float32).copy_(
        torch.tensor([0.5, 1.0, 1.5, 2.0], device="cpu")
    )

    # LIM places ordinary misses first. The remaining selected rows are hits.
    slots = torch.arange(slot, slot + top_k, device=device, dtype=torch.int32)
    sources = slots.clone()
    sources[0] = source
    miss_sources = torch.full((1, 32768), -1, dtype=torch.int32, device=device)
    miss_slots = torch.full_like(miss_sources, -1)
    miss_sources[0, 0], miss_slots[0, 0] = source, slot
    query = torch.ones((1, 8, 512), dtype=torch.bfloat16, device=device)
    dram = history.to(device)
    # Map the last historical page to a distinct record without allocating a long KV pool.
    dram_table = torch.zeros((1, prefix // page + 1), dtype=torch.int32, device=device)
    dram_table[0, source // page] = dram.shape[0] - 1
    return dict(
        query_nope=query,
        query_rope=torch.zeros_like(query[..., :64]).contiguous(),
        hbm_kv_bytes=dram[:-1].clone(),
        dram_kv_bytes=dram,
        dram_kv_dev_ptr=dram.data_ptr(),
        hbm_block_table=ids([range(capacity // page)]),
        dram_block_table=dram_table,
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


def advance_inputs(inputs, updates):
    # Capture and replay use the same input storage, including the shared TopK tensor.
    for name, value in updates.items():
        inputs[name].copy_(value)


def check_graph_accuracy(inputs, steps):
    op = fused_quant_scatter_copy_sparse_flash_attention_v2
    executor = make_executor(op, kwargs=inputs)
    if executor.impl == "torch_native":
        pytest.skip("The CPU reference cannot be captured in an NPU graph")
    compare = not get_skip_acc_check()
    if compare:
        require_distinct_impls(op, executor.impl, executor.impl_ref)
    else:
        require_test_impl(op, executor.impl)
    initial = {name: inputs[name].clone() for name in MUTABLE_OUTPUTS}
    advance_inputs(inputs, steps[0])
    executor()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        executor()
    for name, value in initial.items():
        inputs[name].copy_(value)
    # Read-only inputs follow the replay updates. The reference owns its mutable state.
    reference = {**inputs, **initial}
    for updates in steps:
        advance_inputs(inputs, updates)
        graph.replay()
        if compare:
            op(**reference, impl=executor.impl_ref)
            for name in MUTABLE_OUTPUTS:
                assert_accuracy(inputs[name], reference[name], path=name)
    torch.npu.synchronize()


@pytest.mark.parametrize(
    "width,prefix,mode",
    [
        pytest.param(1, 0, "eager", id="arch35-q1-short-eager"),
        pytest.param(4, 126, "eager", id="arch35-q4-short-eager"),
        pytest.param(1, 0, "graph", id="arch35-q1-short-graph-replay"),
        pytest.param(4, 126, "graph", id="arch35-q4-short-graph-replay"),
        pytest.param(1, 8193, "sparse", id="arch35-q1-sparse-miss-writeback"),
        pytest.param(1, 2**20 - 1, "sparse", id="arch35-q1-1m-sparse-miss"),
    ],
)
def test_fused_quant_copy_sfa(
    width,
    prefix,
    mode,
):
    inputs, steps = generate_test_data(width, prefix, mode)
    if mode == "graph":
        check_graph_accuracy(inputs, steps)
        return

    for updates in steps:
        advance_inputs(inputs, updates)
        executor = check_accuracy(
            fused_quant_scatter_copy_sparse_flash_attention_v2,
            kwargs=inputs,
            mutable_kwargs=MUTABLE_OUTPUTS,
        )
        if not executor.accuracy_checked:
            executor()
    # Profile the warmed resident cache with the final step's inputs.
    check_performance(executor, enable_perf=(width, prefix, mode) in PERF_CASES)
