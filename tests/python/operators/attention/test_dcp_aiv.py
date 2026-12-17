"""Collective checks: launch the same pytest command with torchrun on at least two NPUs.

The shared adaptive performance loop is not used: all ranks must execute the
same collective count. Graph replay checks also cover the persistent device
epochs, which a stateless single-call accuracy helper cannot exercise.
"""

import os
import time

import pytest

torch = pytest.importorskip("torch")
dist = pytest.importorskip("torch.distributed")
torch_npu = pytest.importorskip("torch_npu")

pytestmark = pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) < 2,
    reason="Launch with torchrun and at least two local ranks",
)

# N=4/16 are captured GLM-5.2 Verify calls (one/four requests per DP).
# The context has capacity32; N=33 checks scratch reuse across chunk boundaries.
_ROWS = [
    pytest.param(0, id="empty"),
    pytest.param(1, id="single-row", marks=pytest.mark.extra_checks),
    pytest.param(3, id="odd-rows", marks=pytest.mark.extra_checks),
    pytest.param(4, id="glm52-verify-bs1"),
    pytest.param(16, id="glm52-verify-bs4"),
    pytest.param(17, id="above-bs4", marks=pytest.mark.extra_checks),
    pytest.param(32, id="full-chunk", marks=pytest.mark.extra_checks),
    pytest.param(33, id="chunk-tail"),
    pytest.param(65, id="three-chunks", marks=pytest.mark.extra_checks),
    pytest.param(129, id="five-chunks", marks=pytest.mark.extra_checks),
]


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
    native = DcpAivContext(group, capacity=32).initialize()
    try:
        yield native
    finally:
        native.close()
        dist.destroy_process_group(group)
        dist.destroy_process_group()


def generate_data(rows, rank, world_size, layout="packed", seed=123, heads=16):
    generator = torch.Generator(device="cpu").manual_seed(seed + rank)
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
    shape = (rows, heads * world_size)
    output = (
        torch.randn(*shape, 512, generator=generator, device="cpu").bfloat16().npu()
    )
    maxima = (torch.randn(shape, generator=generator, device="cpu") * 4).npu()
    sums = (torch.rand(shape, generator=generator, device="cpu") + 0.1).npu()
    return q, rope, output, maxima, sums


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
def test_dcp_aiv_gather_q(context, rows, layout):
    from sgl_kernel_npu.operators.attention import dcp_aiv_gather_q

    q, rope, *_ = generate_data(rows, context.rank, context.world_size, layout)
    actual = dcp_aiv_gather_q(q, rope, context)
    reference = dcp_aiv_gather_q(q, rope, context, impl="torch_native")
    assert_q_equal(actual, reference)


@pytest.mark.parametrize("rows", _ROWS)
@pytest.mark.parametrize(
    "empty",
    [
        pytest.param("none", id="nonempty"),
        pytest.param("rank0", id="empty-rank0"),
        pytest.param("all", id="all-empty"),
    ],
)
def test_dcp_aiv_output_reduce(context, rows, empty):
    from sgl_kernel_npu.operators.attention import dcp_aiv_output_reduce

    _, _, output, maxima, sums = generate_data(rows, context.rank, context.world_size)
    if empty == "all" or (empty == "rank0" and context.rank == 0):
        sums.zero_()
    actual = dcp_aiv_output_reduce(output, maxima, sums, context)
    reference = dcp_aiv_output_reduce(
        output, maxima, sums, context, impl="torch_native"
    )
    # An entirely empty softmax has NaN weights; verify its NaN mask explicitly.
    assert torch.equal(torch.isnan(actual.cpu()), torch.isnan(reference.cpu()))
    torch.testing.assert_close(
        actual.cpu(), reference.cpu(), rtol=1e-2, atol=2e-3, equal_nan=True
    )


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(1, id="single-row", marks=pytest.mark.extra_checks),
        pytest.param(3, id="odd-rows", marks=pytest.mark.extra_checks),
        pytest.param(4, id="glm52-verify-bs1"),
        pytest.param(16, id="glm52-verify-bs4"),
        pytest.param(17, id="above-bs4", marks=pytest.mark.extra_checks),
        pytest.param(33, id="chunk-tail"),
        pytest.param(65, id="three-chunks", marks=pytest.mark.extra_checks),
        pytest.param(129, id="five-chunks", marks=pytest.mark.extra_checks),
    ],
)
def test_dcp_aiv_mixed_mutable_graph(context, rows):
    from sgl_kernel_npu.operators.attention import (
        dcp_aiv_gather_q,
        dcp_aiv_output_reduce,
    )

    inputs = generate_data(rows, context.rank, context.world_size)
    q, rope, output, maxima, sums = inputs
    for _ in range(3):
        dcp_aiv_gather_q(q, rope, context)
        dcp_aiv_output_reduce(output, maxima, sums, context)
    torch.npu.synchronize()
    dist.barrier()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        first = dcp_aiv_gather_q(q, rope, context)
        reduced = dcp_aiv_output_reduce(output, maxima, sums, context)
        last = dcp_aiv_gather_q(q, rope, context)
    for iteration in range(21):
        fresh = generate_data(
            rows, context.rank, context.world_size, seed=1000 + iteration
        )
        for target, value in zip(inputs, fresh):
            target.copy_(value)
        torch.npu.synchronize()
        if context.rank == 0 and iteration % 7 == 0:
            time.sleep(0.001)
        graph.replay()
        torch.npu.synchronize()
        reference_q = dcp_aiv_gather_q(q, rope, context, impl="torch_native")
        reference_out = dcp_aiv_output_reduce(
            output, maxima, sums, context, impl="torch_native"
        )
        assert_q_equal(first, reference_q)
        assert_q_equal(last, reference_q)
        torch.testing.assert_close(
            reduced.cpu(), reference_out.cpu(), rtol=1e-2, atol=2e-3
        )


@pytest.mark.parametrize(
    ("rows", "heads"),
    [(33, 3), (33, 4), (33, 8), (33, 32), (4, 8), (8, 8), (1, 5)],
)
def test_dcp_aiv_variable_head_shards(context, rows, heads):
    from sgl_kernel_npu.operators.attention import (
        dcp_aiv_gather_q,
        dcp_aiv_output_reduce,
    )

    # Vary the tile ownership across calls. The 4/8-row cases retain the
    # local output in UB, while the 33-row cases also exercise slot reuse.
    q, rope, out, maxima, sums = generate_data(
        rows, context.rank, context.world_size, "head_major", heads=heads
    )
    assert_q_equal(
        dcp_aiv_gather_q(q, rope, context),
        dcp_aiv_gather_q(q, rope, context, impl="torch_native"),
    )
    actual = dcp_aiv_output_reduce(out, maxima, sums, context)
    expected = dcp_aiv_output_reduce(out, maxima, sums, context, impl="torch_native")
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=1e-2, atol=2e-3)
