# SPDX-License-Identifier: Apache-2.0
"""CPU checks for W8A8 packing and collective HCCL window setup."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, call, patch, sentinel

import pytest
import torch

WRAPPER_PATH = (
    Path(__file__).resolve().parents[3]
    / "python/sgl_kernel_npu/sgl_kernel_npu/attention/o_proj_allreduce.py"
)


@pytest.fixture
def wrapper(monkeypatch):
    # Import just the wrapper, bypassing the package's NPU initialization.
    spec = importlib.util.spec_from_file_location("o_proj_allreduce_cpu", WRAPPER_PATH)
    module = importlib.util.module_from_spec(spec)
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "torch_npu", Mock())
        spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "k,n", [(64, 256), (320, 512), (1024, 6144), (1088, 512), (2048, 6144)]
)
def test_pack_weight_round_trip(wrapper, k, n):
    generator = torch.Generator().manual_seed(7)
    weight = torch.randint(-128, 128, (n, k), dtype=torch.int8, generator=generator).t()
    assert wrapper.OProjAllReduce.max_batch_size(weight, 8) == 8
    packed = wrapper.pack_weight(weight)
    assert packed.shape == (k * n,)
    assert packed.dtype == torch.int8 and packed.is_contiguous()
    # Each Cube block reads a full 256-column tile in 32-byte K fragments.
    tiles = packed.view(n // 256, k // 32, 256, 32)
    unpacked = tiles.permute(1, 3, 0, 2).reshape(k, n)
    assert torch.equal(unpacked, weight)


def test_registered_dispatch_does_not_load_library_on_import():
    # Exercise the source registry without initializing the installed NPU package.
    root = WRAPPER_PATH.parents[1]
    modules = {"torch_npu": Mock(), "acl": None}
    modules["torch_npu"]._C._npu_get_soc_version.return_value = 250
    for name, path in [
        ("test_kernel", root),
        ("test_kernel.operators.attention", root / "operators/attention"),
    ]:
        modules[name] = ModuleType(name)
        modules[name].__path__ = [str(path)]
    with (
        patch.dict(sys.modules, modules),
        patch.object(torch.ops, "load_library") as load,
    ):
        op = importlib.import_module("test_kernel.operators.attention.o_proj_allreduce")
        registry = importlib.import_module("test_kernel.operators.utils.registry")
        assert registry.list_impls(op.o_proj_allreduce) == [
            "ascendc",
            "auto",
            "torch_native",
        ]
        ctx = Mock()
        ctx.rank = 0
        x = torch.ones(1, 64, dtype=torch.int8)
        weight = torch.arange(64 * 256, dtype=torch.int8).reshape(64, 256)
        packed = op.pack_o_proj_weight(weight)
        bias = torch.zeros(256, dtype=torch.int32)
        args = (x, packed, torch.ones(1), torch.zeros(1), torch.ones(256), bias, False)
        for impl in ("auto", "ascendc"):
            assert op.o_proj_allreduce(*args, ctx, impl=impl) is ctx.return_value
        assert ctx.call_count == 2
        with patch.object(torch.distributed, "all_reduce") as reduce:
            out = op.o_proj_allreduce(*args, ctx, impl="torch_native")
            matmul = modules["torch_npu"].npu_quant_matmul
            assert torch.equal(matmul.call_args.args[1], weight)
            assert matmul.call_args.kwargs["bias"] is bias
            reduce.assert_called_once_with(out, group=ctx.device_group)
        load.assert_not_called()


@pytest.mark.parametrize(
    "k,n,dtype",
    [
        (0, 256, torch.int8),
        (32, 256, torch.int8),
        (2016, 256, torch.int8),
        (2112, 256, torch.int8),
        (64, 0, torch.int8),
        (64, 128, torch.int8),
        (64, 6400, torch.int8),
        (64, 256, torch.bfloat16),
    ],
)
def test_invalid_weight(wrapper, k, n, dtype):
    weight = torch.empty(k, n, dtype=dtype)
    assert wrapper.OProjAllReduce.max_batch_size(weight, 8) == 0
    with pytest.raises(ValueError, match="Unsupported o_proj weight"):
        wrapper.pack_weight(weight)


def test_batch_limit_uses_local_shard_and_tp_size(wrapper):
    limit = wrapper.OProjAllReduce.max_batch_size
    with patch.object(torch.ops, "load_library") as load:
        small = torch.empty(512, 4096, dtype=torch.int8, device="meta")
        for world in (2, 4, 8, 16):
            assert limit(small, world) == 8
            # GLM-5.2 and GLM-5.3 DSA: 64 attention heads, each with 256 V channels.
            glm = torch.empty(
                (64 // world) * 256, 6144, dtype=torch.int8, device="meta"
            )
            assert limit(glm, world) == (8 if world in (8, 16) else 0)
        assert limit(torch.empty(64, dtype=torch.int8), 8) == 0
        load.assert_not_called()


@pytest.fixture
def runtime(wrapper):
    # Replace module-local references only. Other tests keep real torch and dist.
    runtime = Mock()
    wrapper.torch = runtime.torch
    wrapper.torch.bfloat16 = torch.bfloat16
    wrapper.dist = runtime.dist
    wrapper.torch_npu._C._npu_get_soc_version.return_value = 250
    runtime.dist.get_world_size.return_value = 2
    runtime.torch.classes.npu.OProjHcclContext.return_value = runtime.native
    runtime.native.available.return_value = True
    runtime.native.root_info.return_value = sentinel.root
    runtime.native.connect.return_value = sentinel.window
    return runtime


def _peer_votes(runtime, rank, votes):
    runtime.dist.get_rank.return_value = rank
    replies = iter(votes)

    def gather(peers, value, group):
        assert group is sentinel.cpu_group
        peers[rank] = value
        peers[1 - rank] = next(replies)

    runtime.dist.all_gather_object.side_effect = gather


@pytest.mark.parametrize("world", [1, 3, 32])
def test_unsupported_world_skips_setup(wrapper, runtime, world):
    runtime.dist.get_world_size.return_value = world
    weight = torch.empty(64, 256, dtype=torch.int8)
    assert wrapper.OProjAllReduce.max_batch_size(weight, world) == 0
    assert (
        wrapper.OProjAllReduce.create(sentinel.cpu_group, sentinel.device_group) is None
    )
    runtime.torch.classes.npu.OProjHcclContext.assert_not_called()
    runtime.dist.all_gather_object.assert_not_called()


def test_other_soc_votes_unavailable(wrapper, runtime):
    wrapper.torch_npu._C._npu_get_soc_version.return_value = 220
    _peer_votes(runtime, 1, [(True, sentinel.root)])
    assert (
        wrapper.OProjAllReduce.create(sentinel.cpu_group, sentinel.device_group) is None
    )
    runtime.torch.classes.npu.OProjHcclContext.assert_not_called()
    assert runtime.dist.all_gather_object.call_args.args[1] == (False, None)


@pytest.mark.parametrize("missing", ["operator", "context"])
def test_missing_main_library_binding_votes_unavailable(wrapper, runtime, missing):
    if missing == "operator":
        del runtime.torch.ops.npu.o_proj_allreduce
    else:
        runtime.torch.classes.npu.OProjHcclContext.side_effect = RuntimeError(
            "Class is not registered"
        )
    _peer_votes(runtime, 1, [(True, sentinel.root)])
    assert (
        wrapper.OProjAllReduce.create(sentinel.cpu_group, sentinel.device_group) is None
    )
    assert runtime.dist.all_gather_object.call_args.args[1] == (False, None)
    runtime.native.init_comm.assert_not_called()
    runtime.torch.ops.load_library.assert_not_called()


@pytest.mark.parametrize("local_failure", [True, False], ids=["local", "peer"])
@pytest.mark.parametrize("stage", [0, 1, 2], ids=["availability", "init", "connect"])
def test_setup_failure_is_collective(wrapper, runtime, stage, local_failure):
    votes = [(True, None), True, True]
    if local_failure:
        if stage == 0:
            runtime.native.available.return_value = False
        elif stage == 1:
            runtime.native.init_comm.side_effect = RuntimeError("init failed")
        else:
            runtime.native.connect.side_effect = RuntimeError("connect failed")
    else:
        votes[stage] = (False, None) if stage == 0 else False
    _peer_votes(runtime, 0, votes)
    assert (
        wrapper.OProjAllReduce.create(sentinel.cpu_group, sentinel.device_group) is None
    )
    assert runtime.dist.all_gather_object.call_count == stage + 1
    vote = runtime.dist.all_gather_object.call_args.args[1]
    local_ready = vote[0] if stage == 0 else vote
    assert local_ready == (not local_failure)
    if stage == 0:
        runtime.native.init_comm.assert_not_called()
        runtime.native.close.assert_not_called()
        if local_failure:
            runtime.native.root_info.assert_not_called()
    else:
        runtime.native.close.assert_called_once_with()
    if stage < 2:
        runtime.native.connect.assert_not_called()


def test_nonroot_reuses_window_and_closes_once(wrapper, runtime):
    _peer_votes(runtime, 1, [(True, sentinel.root), True, True])
    ctx = wrapper.OProjAllReduce.create(sentinel.cpu_group, sentinel.device_group)
    runtime.torch.ops.load_library.assert_not_called()
    runtime.native.root_info.assert_not_called()
    runtime.native.init_comm.assert_called_once_with(1, 2, sentinel.root)
    runtime.reset_mock()
    ctx.reset_stream()
    assert ctx.workspace is sentinel.window
    ctx.close()
    ctx.close()
    assert ctx.workspace is None
    assert runtime.mock_calls == [
        call.torch.npu.synchronize(),
        call.native.reset_stream(),
        call.torch.npu.synchronize(),
        call.dist.barrier(group=sentinel.cpu_group),
        call.native.close(),
    ]
    with pytest.raises(RuntimeError, match="closed"):
        ctx(None, None, None, None, None, None, False)


def test_failed_barrier_keeps_peer_window_alive(wrapper, runtime):
    _peer_votes(runtime, 0, [(True, None), True, True])
    ctx = wrapper.OProjAllReduce.create(sentinel.cpu_group, sentinel.device_group)
    runtime.dist.barrier.side_effect = RuntimeError("peer still busy")
    with pytest.raises(RuntimeError, match="peer still busy"):
        ctx.close()
    runtime.native.close.assert_not_called()
    assert ctx.workspace is sentinel.window


def test_prepared_input_alignment_and_launch_errors(wrapper, runtime):
    _peer_votes(runtime, 0, [(True, None), True, True])
    ctx = wrapper.OProjAllReduce.create(sentinel.cpu_group, sentinel.device_group)
    x = torch.arange(193, dtype=torch.int8)[1:].view(3, 64)
    scale = torch.arange(6, dtype=torch.float32)[::2]
    args = (x, sentinel.packed, scale, sentinel.offset, torch.ones(256), sentinel.bias)
    out = ctx(*args, True)
    launch = runtime.torch.ops.npu.o_proj_allreduce
    actual = launch.call_args.args
    assert actual[0].data_ptr() % 32 == 0 and torch.equal(actual[0], x)
    assert actual[2].is_contiguous() and torch.equal(actual[2], scale)
    assert actual[6] is out and out.dtype == torch.bfloat16 and out.shape == (3, 256)
    assert actual[7:] == (sentinel.window, 0, 2, True)
    # Once a collective starts a rank must never retry using another collective.
    launch.side_effect = RuntimeError("launch failed")
    with pytest.raises(RuntimeError, match="launch failed"):
        ctx(*args, True)
    ctx.close()
