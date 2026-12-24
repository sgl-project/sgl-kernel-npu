# SPDX-License-Identifier: Apache-2.0
r"""Exercise W8A8 o_proj and TP reduction on one A3 host.

Run with 2, 4, 8 or 16 ranks. Bound device-side peer waits with an external timeout.

    timeout --kill-after=30s 600s torchrun --standalone --nproc-per-node=8 \
        -m pytest --noconftest -qs -x \
        tests/python/sgl_kernel_npu/test_o_proj_allreduce.py
"""

import os
from datetime import timedelta

import pytest

WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "1"))
pytestmark = pytest.mark.skipif(
    WORLD_SIZE not in (2, 4, 8, 16)
    or int(os.environ.get("LOCAL_WORLD_SIZE", "0")) != WORLD_SIZE,
    reason="requires torchrun on one A3 host with TP 2, 4, 8 or 16",
)


@pytest.fixture(scope="module")
def runtime():
    import torch
    import torch.distributed as dist

    torch_npu = pytest.importorskip("torch_npu")
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    if torch_npu._C._npu_get_soc_version() // 10 != 25:
        pytest.skip("requires Ascend A3")

    from sgl_kernel_npu.operators.attention import OProjAllReduce

    timeout = timedelta(seconds=300)
    was_enabled = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") == b"enable"
    dist.init_process_group("gloo", timeout=timeout)
    try:
        torch.npu.config.allow_internal_format = True
        group = dist.new_group(backend="hccl", timeout=timeout)
        ctx = OProjAllReduce.create(dist.group.WORLD, group)
        assert ctx is not None, "Failed to initialize o_proj HCCL windows"
        try:
            yield ctx, group
        finally:
            ctx.close()
    finally:
        torch.npu.config.allow_internal_format = was_enabled
        dist.destroy_process_group()


def _activation(rank, step, m, k, dynamic, generator):
    import torch
    import torch_npu

    rows = torch.randint(-127, 128, (m, k), generator=generator).float()
    rows[:, 0] = 127
    if dynamic and k > 1024:
        # Put the only peak in the last panel. A scale computed from just the
        # first panel must fail even if both partial dot products are present.
        rows.clamp_(-63, 63)
        rows[:, -1] = -127
    if step == 0:
        rows[0].zero_()
    if dynamic:
        # Powers of two make quantization exact across ranks, rows and replays.
        factors = 2.0 ** (torch.arange(m) + rank % 3 + step - 10)
        x = (rows * factors[:, None]).to(device="npu", dtype=torch.bfloat16)
        q, scale = torch_npu.npu_dynamic_quant(x, dst_type=torch.int8)
        return x, q, scale.reshape(m)

    if step:
        # Saturation at both limits and round-to-nearest-even at halfway values.
        rows[0, :4] = torch.tensor([-160.0, 160.0, 0.5, 1.5])
    x = (rows / 8).to(device="npu", dtype=torch.bfloat16)
    scale = torch.tensor([8.0], device="npu")
    q = torch_npu.npu_quantize(
        x, scale.repeat(k).to(x.dtype), x.new_full((k,), -2), torch.qint8, -1, False
    )
    return x, q, scale


def _replay(inputs, launch):
    import torch

    buffers = tuple(t.clone() for t in inputs[0])
    stream = torch.npu.current_stream()
    launch(*buffers)
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    results = []
    try:
        with torch.npu.graph(graph, stream=stream):
            captured = launch(*buffers)
        for values in inputs:
            for dst, src in zip(buffers, values):
                dst.copy_(src)
            graph.replay()
            results.extend(t.clone() for t in captured)
    finally:
        stream.synchronize()
        graph.reset()
    return results


@pytest.mark.parametrize("replay", [False, True], ids=["eager", "graph"])
@pytest.mark.parametrize(
    "m,k,n",
    [
        pytest.param(1, 64, 256, id="minimum"),
        pytest.param(3, 320, 512, id="partial-k-tile"),
        pytest.param(8, 512, 6144, id="small-shard"),
        pytest.param(1, 1024, 6144, id="glm52-glm53-tp16-single-row"),
        pytest.param(8, 1024, 6144, id="glm52-glm53-tp16-shape"),
        pytest.param(8, 1088, 512, id="partial-second-panel-and-last-row"),
        pytest.param(1, 2048, 6144, id="glm52-glm53-tp8-single-row"),
        pytest.param(5, 2048, 6144, id="glm52-glm53-tp8-one-row-tail"),
        pytest.param(8, 2048, 6144, id="glm52-glm53-tp8-shape"),
    ],
)
@pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dynamic"])
def test_o_proj_allreduce(runtime, m, k, n, dynamic, replay):
    import torch
    import torch.distributed as dist
    import torch_npu
    from sgl_kernel_npu.operators.attention import o_proj_allreduce, pack_o_proj_weight

    ctx, group = runtime
    rank = dist.get_rank()
    generator = torch.Generator().manual_seed(20261215 + rank)
    weight = torch.randint(
        -128, 128, (k, n), dtype=torch.int8, generator=generator
    ).npu()
    if n == 6144:
        # SGLang prepares ModelSlim's transposed [K, N] weight in FRACTAL_NZ.
        weight = torch_npu.npu_format_cast(weight, 29)
    packed = pack_o_proj_weight(weight)
    deq = (torch.randint(1, 16, (n,), generator=generator).float() / 1024).npu()
    # Pass a correction on every rank. Static W8A8 must add it exactly once.
    bias = torch.full((n,), 1024, dtype=torch.int32, device="npu")
    offset = torch.tensor([0.0 if dynamic else -2.0], device="npu")
    unit = torch.ones_like(offset)
    inputs = [_activation(rank, step, m, k, dynamic, generator) for step in range(4)]
    local = [
        torch_npu.npu_quant_matmul(
            q,
            weight,
            deq.bfloat16() if dynamic else deq,
            pertoken_scale=scale if dynamic else None,
            bias=bias if not dynamic and rank == 0 else None,
            output_dtype=torch.bfloat16,
        )
        for _, q, scale in inputs
    ]

    def project_pair(x, q, scale, impl):
        # The BF16 dynamic variant must derive its own per-token scales.
        factor = unit if dynamic else scale
        return (
            o_proj_allreduce(
                x, packed, factor, offset, deq, bias, dynamic, ctx, impl=impl
            ),
            o_proj_allreduce(
                q, packed, scale, offset, deq, bias, dynamic, ctx, impl=impl
            ),
        )

    def launch(x, q, scale):
        if rank % 2 and k == 320:
            # Only odd ranks receive a strided, unaligned view. Normalizing it
            # must preserve the collective order selected by the other ranks.
            x = x.new_empty((m, k + 1))[:, 1:].copy_(x)
            q = q.new_empty((m, k + 1))[:, 1:].copy_(q)
        return project_pair(x, q, scale, impl="auto") + project_pair(
            x, q, scale, impl="ascendc"
        )

    results = []
    if replay:
        # Warmup and both captures share one persistent window across streams.
        address = ctx.workspace.data_ptr()
        launch(*inputs[0])
        try:
            for batch in (inputs[:2], inputs[2:]):
                ctx.reset_stream()
                assert ctx.workspace.data_ptr() == address
                with torch.npu.stream(torch.npu.Stream()):
                    results.extend(_replay(batch, launch))
        finally:
            ctx.reset_stream()
    else:
        for values in inputs:
            results.extend(launch(*values))

    # Check the public reference independently against the original (unpacked)
    # weights, with HCCL reducing the same [M, N] shape in both paths.
    reference = torch.stack(
        [out for values in inputs for out in project_pair(*values, impl="torch_native")]
    )
    outputs = torch.stack(local + results)
    ranks = [torch.empty_like(outputs) for _ in range(WORLD_SIZE)]
    dist.all_gather(ranks, outputs, group=group)
    for partial in local:
        dist.all_reduce(partial, group=group)
    native = torch.stack(local).cpu()
    torch.testing.assert_close(
        reference.cpu(), native.repeat_interleave(2, dim=0), rtol=0, atol=0
    )
    partials, fused = torch.stack(ranks).cpu().split([len(local), len(results)], dim=1)

    # The device rounds both operands to BF16 after each XOR exchange.
    expected = partials
    while expected.size(0) > 1:
        expected = (expected[::2].float() + expected[1::2].float()).bfloat16()
    # Each step returned BF16 and prepared INT8 for both auto and ascendc.
    torch.testing.assert_close(
        fused, expected.repeat_interleave(4, dim=1).expand_as(fused), rtol=0, atol=0
    )
    # HCCL may use a different reduction tree.
    rounding = torch.finfo(torch.bfloat16).eps * (WORLD_SIZE - 1)
    tolerance = rounding * partials.float().abs().sum(dim=0)
    assert ((fused[0, ::4].float() - native.float()).abs() <= tolerance).all()


@pytest.mark.parametrize(
    "k", [512, 1024, 2048], ids=["small-shard", "tp16-shape", "tp8-shape"]
)
@pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dynamic"])
def test_padded_decode_graph_replay(runtime, dynamic, k):
    """Alternating SGLang decode buckets must preserve every unpadded TP sum."""
    import torch
    from sgl_kernel_npu.operators.attention import o_proj_allreduce, pack_o_proj_weight

    ctx, _ = runtime
    n = 6144
    generator = torch.Generator().manual_seed(20261224 + ctx.rank)
    weight = torch.randint(-128, 128, (k, n), dtype=torch.int8, generator=generator)
    packed = pack_o_proj_weight(weight.npu())
    scale = torch.tensor([1.0 if dynamic else 8.0], device="npu")
    offset = torch.tensor([0.0 if dynamic else -2.0], device="npu")
    deq = torch.full((n,), 1 / 1024, device="npu")
    bias = torch.full((n,), 1024, dtype=torch.int32, device="npu")

    def project(x):
        return o_proj_allreduce(
            x, packed, scale, offset, deq, bias, dynamic, ctx, impl="ascendc"
        )

    # Same-bucket replays, exact requests, then smaller requests with stale
    # or deliberately nonzero rows. Use fresh inputs on each replay.
    sizes = (3, 3, 5, 4, 8, 5, 3, 5)
    inputs = [
        _activation(ctx.rank, step, m, k, dynamic, generator)[0]
        for step, m in enumerate(sizes)
    ]
    expected = [project(x) for x in inputs]
    ctx.reset_stream()
    graphs = {}
    results = []
    try:
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            for bucket in (8, 4):
                buf = inputs[0].new_zeros((bucket, k))
                project(buf)
                stream.synchronize()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=stream):
                    out = project(buf)
                graphs[bucket] = (graph, buf, out)
        stream.synchronize()

        # Like the runner, update the input buffers and replay from the
        # serving stream without rebinding the context between graph sizes.
        for step, x in enumerate(inputs):
            m = x.size(0)
            graph, buf, out = graphs[4 if m <= 4 else 8]
            buf[:m].copy_(x)
            if step % 2 == 0 and m < buf.size(0):
                buf[m:].fill_(64 + ctx.rank)
            graph.replay()
            results.append(out[:m].clone())
    finally:
        torch.npu.synchronize()
        for graph, _, _ in graphs.values():
            graph.reset()
        ctx.reset_stream()

    # Compare after all collectives so one failed assertion cannot strand a peer.
    for actual, ref in zip(results, expected):
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)
