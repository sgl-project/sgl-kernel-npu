"""Run with torchrun --nproc-per-node=2 or 4; one NPU per worker.

These stateful collectives require all peers, unlike single-device operator
tests. Missing native implementations fail after the launcher prerequisite.
"""

import os
import socket

import pytest
import torch.distributed as dist

from tests.python.utils.accuracy import assert_accuracy, check_accuracy
from tests.python.utils.common import require_test_impl
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

if "LOCAL_RANK" not in os.environ:
    pytest.skip("Launch with torchrun and 2 or 4 NPU workers", allow_module_level=True)

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")
torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
EXACT = {"torch.bfloat16": AccuracyStandard(atol=0, rtol=0)}
MERGE = {"torch.bfloat16": AccuracyStandard(atol=2e-3, rtol=1e-2)}


@pytest.fixture(scope="module")
def context():
    from sgl_kernel_npu.operators.attention import DcpShmemContext, dcp_shmem_gather_q

    require_test_impl(dcp_shmem_gather_q, "ascendc")
    dist.init_process_group("hccl")
    bootstrap = dist.new_group(backend="gloo")
    endpoint = [None]
    if dist.get_rank() == 0:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            endpoint[0] = f"tcp://127.0.0.1:{sock.getsockname()[1]}"
    dist.broadcast_object_list(endpoint, src=0, group=bootstrap)
    ctx = DcpShmemContext(
        dist.get_rank(), dist.get_world_size(), endpoint[0], capacity=32
    ).initialize()
    yield ctx
    dist.barrier(group=bootstrap)
    ctx.close()
    dist.destroy_process_group()


def q_inputs(rows, layout, rank):
    if layout == "packed":
        q = torch.randn(rows, 16, 576, dtype=torch.bfloat16, device="npu")
        return q[..., :512], q[..., 512:]
    q = torch.randn(rows, 16, 512, dtype=torch.bfloat16, device="npu") + rank
    rope = torch.randn(rows, 16, 64, dtype=torch.bfloat16, device="npu")
    if layout == "head_major":
        q = q.transpose(0, 1).contiguous().transpose(0, 1)
        rope = rope.transpose(0, 1).contiguous().transpose(0, 1)
    return q, rope


def output_inputs(rows, context, empty_peer=False):
    heads = context.world_size * 16
    output = torch.randn(rows, heads, 512, dtype=torch.bfloat16, device="npu")
    maxima = torch.randn(rows, heads, dtype=torch.float32, device="npu")
    sums = torch.rand(rows, heads, dtype=torch.float32, device="npu") + 0.1
    if empty_peer and context.rank == 0:
        sums.zero_()
    return output, maxima, sums


@pytest.mark.parametrize(
    "rows,layout",
    [
        (4, "contiguous"),
        (16, "packed"),
        (3, "head_major"),
        (129, "packed"),
        (0, "contiguous"),
    ],
)
def test_gather_q(context, rows, layout):
    from sgl_kernel_npu.operators.attention import dcp_shmem_gather_q

    args = (*q_inputs(rows, layout, context.rank), context)
    executor = check_accuracy(dcp_shmem_gather_q, args=args, standard=EXACT)
    check_performance(executor, enable_perf=rows == 16)


@pytest.mark.parametrize(
    "rows,empty_peer", [(4, False), (16, False), (3, True), (129, True), (0, False)]
)
def test_output_reduce(context, rows, empty_peer):
    from sgl_kernel_npu.operators.attention import dcp_shmem_output_reduce

    args = (*output_inputs(rows, context, empty_peer), context)
    executor = check_accuracy(dcp_shmem_output_reduce, args=args, standard=MERGE)
    check_performance(executor, enable_perf=rows == 16)


@pytest.mark.extra_checks
def test_odd_graph_replay(context):
    from sgl_kernel_npu.operators.attention import (
        dcp_shmem_gather_q,
        dcp_shmem_output_reduce,
    )

    require_test_impl(dcp_shmem_gather_q, "ascendc")
    require_test_impl(dcp_shmem_output_reduce, "ascendc")
    q, rope = q_inputs(3, "packed", context.rank)
    output, maxima, sums = output_inputs(3, context)
    # Three calls leave the device epoch odd at each graph boundary. Mutating
    # input values across replays catches reuse of an old symmetric slot.
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        dcp_shmem_gather_q(q, rope, context, impl="ascendc")
        dcp_shmem_output_reduce(output, maxima, sums, context, impl="ascendc")
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        for _ in range(3):
            gathered = dcp_shmem_gather_q(q, rope, context, impl="ascendc")
            reduced = dcp_shmem_output_reduce(
                output, maxima, sums, context, impl="ascendc"
            )
    torch.npu.synchronize()
    for _ in range(5):
        q.add_(0.25)
        output.mul_(0.9)
        torch.npu.synchronize()
        graph.replay()
        torch.npu.synchronize()
        expected_q = dcp_shmem_gather_q(q, rope, context, impl="torch_native")
        expected_o = dcp_shmem_output_reduce(
            output, maxima, sums, context, impl="torch_native"
        )
        assert_accuracy(gathered, expected_q, EXACT)
        assert_accuracy(reduced, expected_o, MERGE)
