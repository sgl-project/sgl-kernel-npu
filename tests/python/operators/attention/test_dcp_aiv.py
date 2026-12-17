"""Collective checks: launch the same pytest command with torchrun on at least two NPUs.

Use fixed counts and report the slowest rank. The single-worker profiler
does not coordinate ranks. Graph replay checks also cover the persistent device
epochs, which a stateless single-call accuracy helper cannot exercise.
"""

import os
import statistics
import time

import pytest

from tests.python.utils.common import (
    get_skip_acc_check,
    make_executor,
    require_distinct_impls,
    require_test_impl,
)

torch = pytest.importorskip("torch")
dist = pytest.importorskip("torch.distributed")
torch_npu = pytest.importorskip("torch_npu")

pytestmark = pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) < 2,
    reason="Launch with torchrun and at least two local ranks",
)

# N=4/16 are captured GLM-5.2 Verify calls (one/four requests per DP).
# The context has capacity 32; N=33 checks scratch reuse across chunk boundaries.
_GRAPH_ROWS = [
    pytest.param(1, id="single-row", marks=pytest.mark.extra_checks),
    pytest.param(3, id="odd-rows", marks=pytest.mark.extra_checks),
    pytest.param(4, id="glm52-verify-bs1"),
    pytest.param(16, id="glm52-verify-bs4"),
    pytest.param(17, id="above-bs4", marks=pytest.mark.extra_checks),
    pytest.param(33, id="chunk-tail"),
    pytest.param(65, id="three-chunks", marks=pytest.mark.extra_checks),
    pytest.param(129, id="five-chunks", marks=pytest.mark.extra_checks),
]
_ROWS = [
    *_GRAPH_ROWS,
    pytest.param(0, id="empty"),
    pytest.param(32, id="full-chunk", marks=pytest.mark.extra_checks),
]


# GLM-5.2 Verify, TP8 within an attention DP group, 8 local heads.
perf_shape = [(4, 8), (8, 8)]


@pytest.fixture(scope="module")
def context():
    from sgl_kernel_npu.operators.attention import DcpAivContext

    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    if "_93" not in torch.npu.get_device_name():
        pytest.skip("Native DCP AIV currently requires Ascend910_93")
    dist.init_process_group("gloo")
    options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
    options.hccl_config = {"hccl_op_expansion_mode": 3, "hccl_buffer_size": 16}
    group = dist.new_group(backend="hccl", pg_options=options)
    native = DcpAivContext(group, capacity=32)
    try:
        yield native.initialize()
    finally:
        native.close()
        dist.destroy_process_group(group)
        dist.destroy_process_group()


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "capacity,heads",
    [
        pytest.param(4, 16, id="different-chunk-capacity"),
        pytest.param(8, 8, id="different-window-heads"),
    ],
)
def test_dcp_aiv_mismatched_layout(context, capacity, heads):
    from sgl_kernel_npu.operators.attention import DcpAivContext

    if context.rank:
        capacity, heads = 8, 16
    other = DcpAivContext(context.process_group, capacity, heads_per_rank=heads)
    with pytest.raises(RuntimeError, match="DCP ranks disagree"):
        other.initialize()


def generate_data(context, rows, layout="packed", seed=123, heads=16):
    generator = torch.Generator(device="cpu").manual_seed(seed + context.rank)
    packed = (
        torch.randn(rows, heads, 576, generator=generator, device="cpu")
        .bfloat16()
        .npu()
    )
    q, rope = packed[..., :512], packed[..., 512:]
    if layout == "contiguous":
        q, rope = q.contiguous(), rope.contiguous()
    elif layout == "head_major":
        q = q.transpose(0, 1).contiguous().transpose(0, 1)
        rope = rope.transpose(0, 1).contiguous().transpose(0, 1)
    shape = (rows, heads * context.world_size)
    output = (
        torch.randn(*shape, 512, generator=generator, device="cpu").bfloat16().npu()
    )
    maxima = (torch.randn(shape, generator=generator, device="cpu") * 4).npu()
    sums = (torch.rand(shape, generator=generator, device="cpu") + 0.1).npu()
    return q, rope, output, maxima, sums


def _benchmark(executor):
    # Amortize host launches over a fixed graph. All ranks run identical counts.
    for _ in range(3):
        executor()
    torch.npu.synchronize()
    dist.barrier()
    graph = torch.npu.NPUGraph()
    calls, replays = 16, 16
    with torch.npu.graph(graph):
        for _ in range(calls):
            executor()
    samples = []
    for _ in range(5):
        graph.replay()
        torch.npu.synchronize()
        dist.barrier()
        start = time.perf_counter()
        for _ in range(replays):
            graph.replay()
        torch.npu.synchronize()
        samples.append((time.perf_counter() - start) * 1e6 / (calls * replays))
    slowest = torch.tensor(samples, device="cpu", dtype=torch.float64)
    dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
    if dist.get_rank() == 0:
        duration = statistics.median(slowest.tolist())
        print(
            f"{executor.func.__name__} [{executor.impl}] input={tuple(executor.args[0].shape)} "
            f"median max-rank {duration:.3f} us/call"
        )


def _bind(op, args):
    run = make_executor(op, args=args)
    if get_skip_acc_check():
        require_test_impl(op, run.impl)
    else:
        require_distinct_impls(op, run.impl, run.impl_ref)
    return run


def _check_and_time(op, args, pytestconfig, *, enable_perf=False):
    run = _bind(op, args)
    if not get_skip_acc_check():
        actual = run()
        reference = op(*args, impl=run.impl_ref)
        if isinstance(reference, tuple):
            assert_q_equal(actual, reference)
        else:
            # Entirely empty softmax rows must have the same NaN mask.
            actual, reference = actual.cpu(), reference.cpu()
            assert torch.equal(torch.isnan(actual), torch.isnan(reference))
            torch.testing.assert_close(
                actual, reference, rtol=1e-2, atol=2e-3, equal_nan=True
            )
        run.accuracy_checked = True
    override = pytestconfig.getoption("enable_perf")
    if override is not None:
        enable_perf = override
    if enable_perf and args[0].shape[0]:
        _benchmark(run)


def assert_q_equal(actual, reference):
    for value, expected in zip(actual, reference):
        assert torch.equal(
            value.cpu().view(torch.int16), expected.cpu().view(torch.int16)
        )


@pytest.mark.parametrize("rows", _ROWS)
@pytest.mark.parametrize(
    "layout",
    [
        pytest.param("contiguous", id="contiguous"),
        pytest.param("packed", id="packed-slices"),
        pytest.param("head_major", id="head-major-view"),
    ],
)
def test_dcp_aiv_gather_q(context, rows, layout, pytestconfig):
    from sgl_kernel_npu.operators.attention import dcp_aiv_gather_q

    q, rope, *_ = generate_data(context, rows, layout)
    _check_and_time(dcp_aiv_gather_q, (q, rope, context), pytestconfig)


@pytest.mark.parametrize("rows", _ROWS)
@pytest.mark.parametrize(
    "empty",
    [
        pytest.param("none", id="nonempty"),
        pytest.param("rank0", id="empty-rank0"),
        pytest.param("all", id="all-empty"),
    ],
)
def test_dcp_aiv_output_reduce(context, rows, empty, pytestconfig):
    from sgl_kernel_npu.operators.attention import dcp_aiv_output_reduce

    _, _, output, maxima, sums = generate_data(context, rows)
    if empty == "all" or (empty == "rank0" and context.rank == 0):
        sums.zero_()
    _check_and_time(
        dcp_aiv_output_reduce, (output, maxima, sums, context), pytestconfig
    )


@pytest.mark.parametrize("rows", _GRAPH_ROWS)
def test_dcp_aiv_mixed_mutable_graph(context, rows):
    from sgl_kernel_npu.operators.attention import (
        dcp_aiv_gather_q,
        dcp_aiv_output_reduce,
    )

    if get_skip_acc_check():
        pytest.skip("Mutable replay checks only validate accuracy")
    inputs = generate_data(context, rows)
    q, rope, output, maxima, sums = inputs
    gather = _bind(dcp_aiv_gather_q, (q, rope, context))
    reduce = _bind(dcp_aiv_output_reduce, (output, maxima, sums, context))
    for _ in range(3):
        gather()
        reduce()
    torch.npu.synchronize()
    dist.barrier()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        first = gather()
        reduced = reduce()
        last = gather()
    for iteration in range(21):
        fresh = generate_data(context, rows, seed=1000 + iteration)
        for target, value in zip(inputs, fresh):
            target.copy_(value)
        torch.npu.synchronize()
        if context.rank == 0 and iteration % 7 == 0:
            time.sleep(0.001)
        graph.replay()
        torch.npu.synchronize()
        reference_q = dcp_aiv_gather_q(q, rope, context, impl=gather.impl_ref)
        reference_out = dcp_aiv_output_reduce(
            output, maxima, sums, context, impl=reduce.impl_ref
        )
        assert_q_equal(first, reference_q)
        assert_q_equal(last, reference_q)
        torch.testing.assert_close(
            reduced.cpu(), reference_out.cpu(), rtol=1e-2, atol=2e-3
        )


@pytest.mark.parametrize(
    ("rows", "heads"),
    [
        pytest.param(33, 3, id="chunk-tail-odd-heads"),
        pytest.param(33, 4, id="chunk-tail-four-heads", marks=pytest.mark.extra_checks),
        pytest.param(33, 8, id="chunk-tail-eight-heads"),
        pytest.param(33, 32, id="chunk-tail-wide-shard"),
        pytest.param(*perf_shape[0], id="glm52-verify-4-rows-8-heads"),
        pytest.param(*perf_shape[1], id="glm52-verify-8-rows-8-heads"),
        pytest.param(1, 5, id="single-row-odd-heads", marks=pytest.mark.extra_checks),
    ],
)
def test_dcp_aiv_variable_head_shards(context, rows, heads, pytestconfig):
    from sgl_kernel_npu.operators.attention import (
        dcp_aiv_gather_q,
        dcp_aiv_output_reduce,
    )

    # Vary the tile ownership across calls. The 4/8-row cases retain the
    # local output in UB, while the 33-row cases also exercise slot reuse.
    q, rope, out, maxima, sums = generate_data(context, rows, "head_major", heads=heads)
    monitor = (rows, heads) in perf_shape
    _check_and_time(
        dcp_aiv_gather_q, (q, rope, context), pytestconfig, enable_perf=monitor
    )
    _check_and_time(
        dcp_aiv_output_reduce,
        (out, maxima, sums, context),
        pytestconfig,
        enable_perf=monitor,
    )
