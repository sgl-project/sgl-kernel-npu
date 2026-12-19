"""Single-worker dynamic routing uses the public test context, not MoE workers."""

import pytest

torch = pytest.importorskip("torch")

from tests.python import conftest as public_tests
from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

configure_public_interface_test = public_tests.configure_public_interface_test
perf_shape = [(1, 384, 6), (128, 384, 6), (256, 384, 6)]


def generate_data(shape, rank_invariant, record, *, live=None, strided=False):
    rows, experts, topk = shape
    copies = min(16, experts)
    physical = experts + copies
    table_dtype = torch.int64 if strided else torch.int32
    mapping = torch.full((experts, physical), -1, dtype=table_dtype)
    mapping[:, 0] = torch.arange(experts, dtype=table_dtype)
    mapping[:copies, 1] = torch.arange(experts, physical, dtype=table_dtype)
    replicas = torch.ones(experts, dtype=table_dtype)
    replicas[:copies] = 2
    if strided:
        mapping = mapping[:, :2]
    columns = topk + 3 if strided else topk
    first = 1 if strided else 0
    offsets = torch.arange(rows * columns, dtype=torch.int32).view(rows, columns)
    ids = (offsets % experts)[:, first : first + topk]
    weights = (offsets.float() / 64)[:, :topk]
    if live is not None:
        ids[live::2] = -1
    kwargs = {
        "rank_invariant": rank_invariant,
        "samples": (
            None
            if rank_invariant
            else torch.arange(rows * topk, dtype=torch.int32) % 65536
        ),
        "num_token_non_padded": (
            None if live is None else torch.tensor([live], dtype=torch.int64)
        ),
        "count_buf": torch.arange(physical, dtype=torch.int32) if record else None,
    }
    return (ids, weights, mapping, replicas), kwargs


@pytest.mark.parametrize(
    "shape,live,strided",
    [
        pytest.param((1, 384, 6), None, False, id="dsv41-decode"),
        pytest.param((128, 384, 6), 121, False, id="dsv41-padded"),
        pytest.param((256, 384, 6), 256, False, id="dsv41-full"),
        pytest.param((0, 4, 1), None, False, id="empty"),
        pytest.param((1, 1, 1), 0, False, id="all-padding"),
        pytest.param((32, 384, 1), None, True, id="strided-single-column"),
        pytest.param((17, 13, 3), 11, True, id="strided-int64-table-tail"),
        pytest.param((33, 32, 16), None, False, id="largest-topk"),
        pytest.param((87, 513, 6), 86, False, id="large-table-and-counter"),
    ],
)
@pytest.mark.parametrize("rank_invariant", [False, True], ids=["samples", "by-row"])
@pytest.mark.parametrize("record", [False, True], ids=["no-count", "count"])
def test_dynamic_eplb_map(shape, live, strided, rank_invariant, record):
    from sgl_kernel_npu.operators.moe import dynamic_eplb_map

    args, kwargs = generate_data(
        shape, rank_invariant, record, live=live, strided=strided
    )
    executor = check_accuracy(
        dynamic_eplb_map,
        args=args,
        kwargs=kwargs,
        mutable_kwargs=("count_buf",) if record else (),
        standard={"torch.float32": AccuracyStandard(atol=0, rtol=0)},
    )
    check_performance(executor, enable_perf=shape in perf_shape and not rank_invariant)


@pytest.mark.parametrize("rows", [31, 32, 33])
def test_single_column_route_offsets(rows):
    from sgl_kernel_npu.operators.moe import dynamic_eplb_map

    args, kwargs = generate_data((rows, 384, 1), False, True, strided=True)
    ids, weights, mapping, replicas = args
    assert ids.stride(0) == weights.stride(0) == 4
    assert ids.storage_offset() == 1
    for shift in (0, 13, 1):
        logical = [row * 4 + 1 + shift for row in range(rows)]
        ids[:, 0] = torch.tensor(logical, dtype=torch.int32)
        kwargs["count_buf"].zero_()
        mapped, values = dynamic_eplb_map(ids, weights, mapping, replicas, **kwargs)
        expected = [
            expert + 384 if expert < 16 and row % 2 else expert
            for row, expert in enumerate(logical)
        ]
        assert mapped.flatten().tolist() == expected
        assert values.flatten().tolist() == [row / 16 for row in range(rows)]
        assert kwargs["count_buf"].tolist() == [
            expected.count(expert) for expert in range(400)
        ]


@pytest.mark.parametrize("impl", ["triton", "torch_native"])
@pytest.mark.parametrize("rank_invariant", [False, True])
def test_routing_contract(impl, rank_invariant):
    from sgl_kernel_npu.operators.moe import dynamic_eplb_map

    ids = torch.tensor([[0, 1], [1, 0], [1, -1]], dtype=torch.int32)
    weights = torch.tensor([[1.0, 0.0], [0.25, 0.75], [0.5, 0.5]], dtype=torch.float32)
    mapping = torch.tensor([[2, 0, -1], [4, 1, 3]], dtype=torch.int64)
    replicas = torch.tensor([2, 3], dtype=torch.int32)
    samples = torch.tensor([65535, 7, 5, 4, 0, 1], dtype=torch.int32)
    counter = torch.tensor([10, 20, 30, 40, 50], dtype=torch.int32)
    mapped, result = dynamic_eplb_map(
        ids,
        weights,
        mapping,
        replicas,
        rank_invariant=rank_invariant,
        samples=None if rank_invariant else samples,
        num_token_non_padded=torch.tensor(2, dtype=torch.int32),
        count_buf=counter,
        impl=impl,
    )
    assert mapped.dtype == torch.int32 and result.dtype == torch.float32
    assert mapped.data_ptr() != ids.data_ptr()
    assert result.data_ptr() != weights.data_ptr()
    assert weights[-1].cpu().tolist() == [0.5, 0.5]
    assert result.cpu().tolist() == [[1.0, 0.0], [0.25, 0.75], [0.0, 0.0]]
    if rank_invariant:
        assert mapped.cpu().tolist() == [[2, 4], [1, 0], [3, 3]]
        assert counter.cpu().tolist() == [11, 21, 31, 40, 51]
    else:
        assert mapped.cpu().tolist() == [[0, 1], [3, 2], [4, 1]]
        assert counter.cpu().tolist() == [11, 21, 31, 41, 50]


def test_dynamic_eplb_rejects_invalid_inputs():
    from sgl_kernel_npu.operators.moe import dynamic_eplb_map

    args, kwargs = generate_data((3, 8, 3), False, True)
    ids, weights, mapping, replicas = args
    with pytest.raises(ValueError, match="samples"):
        dynamic_eplb_map(*args)
    with pytest.raises(ValueError, match="samples"):
        dynamic_eplb_map(*args, rank_invariant=True, samples=kwargs["samples"])
    with pytest.raises(ValueError, match="samples"):
        dynamic_eplb_map(*args, samples=kwargs["samples"][:-1])
    with pytest.raises(TypeError, match="samples"):
        dynamic_eplb_map(*args, samples=kwargs["samples"].float())
    with pytest.raises(ValueError, match="replica_counts"):
        dynamic_eplb_map(ids, weights, mapping, replicas[:-1], **kwargs)
    with pytest.raises(ValueError, match="stride"):
        dynamic_eplb_map(ids.t(), weights, mapping, replicas, **kwargs)
    with pytest.raises(TypeError, match="weights"):
        dynamic_eplb_map(ids, weights.bfloat16(), mapping, replicas, **kwargs)
    with pytest.raises(TypeError, match="count_buf"):
        dynamic_eplb_map(*args, rank_invariant=True, count_buf=replicas.long())
    with pytest.raises(ValueError, match="count_buf"):
        dynamic_eplb_map(*args, rank_invariant=True, count_buf=replicas[::2])
    with pytest.raises(ValueError, match="num_token_non_padded"):
        dynamic_eplb_map(*args, num_token_non_padded=replicas, rank_invariant=True)
    with pytest.raises(ValueError, match="top-k"):
        wide_args, wide_kwargs = generate_data((1, 32, 17), True, False)
        dynamic_eplb_map(*wide_args, **wide_kwargs)


@pytest.mark.parametrize(
    "rows,experts,strided", [(8, 7, True), (128, 384, False), (256, 496, False)]
)
@pytest.mark.parametrize("rank_invariant", [False, True])
@pytest.mark.parametrize("record", [False, True])
def test_compact_dynamic_eplb(rows, experts, strided, rank_invariant, record):
    from sgl_kernel_npu.operators.moe import dynamic_eplb_map

    args, kwargs = generate_data(
        (rows, experts, 6), rank_invariant, record, live=rows - 2, strided=strided
    )
    ids, weights, mapping, counts = args
    compact = mapping[mapping >= 0].contiguous()
    starts = (counts.cumsum(0) - counts).int()
    executor = check_accuracy(
        dynamic_eplb_map,
        args=(ids, weights, compact, counts),
        kwargs=dict(kwargs, replica_offsets=starts),
        mutable_kwargs=("count_buf",) if record else (),
        standard={"torch.float32": AccuracyStandard(atol=0, rtol=0)},
    )
    check_performance(executor, enable_perf=not strided and not rank_invariant)


def test_invalid_compact_dynamic_eplb():
    from sgl_kernel_npu.operators.moe import dynamic_eplb_map

    args, kwargs = generate_data((2, 4, 6), False, False)
    ids, weights, mapping, counts = args
    starts = (counts.cumsum(0) - counts).int()
    compact = mapping[mapping >= 0].contiguous()
    with pytest.raises(ValueError, match="replica_offsets"):
        dynamic_eplb_map(ids, weights, compact, counts, **kwargs)
    with pytest.raises(ValueError, match="replica_offsets"):
        dynamic_eplb_map(
            ids, weights, compact, counts, replica_offsets=starts[:-1], **kwargs
        )
    with pytest.raises(TypeError, match="replica_offsets"):
        dynamic_eplb_map(
            ids, weights, compact, counts, replica_offsets=starts.long(), **kwargs
        )
    with pytest.raises(ValueError, match="compact mapping"):
        dynamic_eplb_map(
            ids, weights, compact.repeat(65), counts, replica_offsets=starts, **kwargs
        )


@pytest.mark.extra_checks
def test_compact_eplb_graph_refresh():
    from sgl_kernel_npu.operators.moe import dynamic_eplb_map

    args, kwargs = generate_data((128, 384, 6), False, True, live=121)
    ids, weights, mapping, counts = args
    compact = mapping[mapping >= 0].contiguous()
    starts = (counts.cumsum(0) - counts).int()
    for _ in range(3):
        dynamic_eplb_map(
            ids, weights, compact, counts, replica_offsets=starts, **kwargs
        )
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = dynamic_eplb_map(
            ids, weights, compact, counts, replica_offsets=starts, **kwargs
        )
    kwargs["count_buf"].zero_()
    expected_counts = torch.zeros_like(kwargs["count_buf"])
    for shift, live in [(5, 93), (37, 0), (11, 128)]:
        mapping.copy_(mapping.roll(shift, 0))
        counts.copy_(counts.roll(shift))
        compact.copy_(mapping[mapping >= 0])
        starts.copy_((counts.cumsum(0) - counts).int())
        kwargs["num_token_non_padded"].fill_(live)
        graph.replay()
        torch.npu.synchronize()
        reference = dict(kwargs, count_buf=expected_counts)
        expected = dynamic_eplb_map(*args, **reference, impl="torch_native")
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        torch.testing.assert_close(kwargs["count_buf"], expected_counts, rtol=0, atol=0)


@pytest.mark.extra_checks
def test_dynamic_eplb_graph_replay():
    from sgl_kernel_npu.operators.moe import dynamic_eplb_map

    args, kwargs = generate_data((17, 13, 3), False, True, live=17)
    for _ in range(3):
        dynamic_eplb_map(*args, **kwargs)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = dynamic_eplb_map(*args, **kwargs)
    kwargs["count_buf"].zero_()
    expected_counts = torch.zeros_like(kwargs["count_buf"])
    for live, sample in [(17, 1), (0, 0), (5, 2), (17, 3)]:
        kwargs["num_token_non_padded"].fill_(live)
        kwargs["samples"].fill_(sample)
        graph.replay()
        torch.npu.synchronize()
        reference = dict(kwargs, count_buf=expected_counts)
        expected = dynamic_eplb_map(*args, **reference, impl="torch_native")
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        torch.testing.assert_close(kwargs["count_buf"], expected_counts, rtol=0, atol=0)
