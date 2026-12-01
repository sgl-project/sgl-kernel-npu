import argparse
import ctypes
import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401 - register the NPU backend before device selection

parser = argparse.ArgumentParser(
    description="Four-peer DCP output-path controlled ablation"
)
parser.add_argument("--library", type=Path, required=True)
parser.add_argument("--output-dir", type=Path, required=True)
parser.add_argument("--bootstrap-address", default="tcp://127.0.0.1:32091")
parser.add_argument("--profile", action="store_true")
args = parser.parse_args()
root = args.output_dir.resolve()
root.mkdir(parents=True, exist_ok=True)
rank = int(os.environ["RANK"])
torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
if int(os.environ["WORLD_SIZE"]) != 4:
    raise ValueError("This benchmark requires exactly four peers")
dist.init_process_group("gloo")
hccl = dist.new_group(backend="hccl")
from sglang.srt.layers.dcp.comm import dcp_a2a_lse_reduce


class Group:
    world_size = 4

    def all_to_all_single(self, out, src):
        dist.all_to_all_single(out, src, group=hccl)


group = Group()
op = ctypes.CDLL(str(args.library.resolve()))
op.dcp_dynamic_init.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int)
op.dcp_dynamic_merge_run.argtypes = (ctypes.c_void_p,) * 5 + (ctypes.c_int,)
op.dcp_dynamic_merge_run.restype = None
op.dcp_ab_init.argtypes = (ctypes.c_int,)
op.dcp_ab_recv.argtypes = (ctypes.c_int,)
op.dcp_ab_recv.restype = ctypes.c_void_p
op.dcp_ab_pack.argtypes = (ctypes.c_void_p,) * 5 + (ctypes.c_int,)
op.dcp_ab_pack.restype = None
op.dcp_ab_exchange.argtypes = (
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_int,
)
op.dcp_ab_exchange.restype = None
op.dcp_ab_merge.argtypes = (ctypes.c_void_p,) * 3 + (ctypes.c_int,)
op.dcp_ab_merge.restype = None
op.dcp_ab_merge_hccl_common.argtypes = (ctypes.c_void_p,) * 3 + (ctypes.c_int,)
op.dcp_ab_merge_hccl_common.restype = None
op.dcp_split_merge_run.argtypes = (ctypes.c_void_p,) * 5 + (ctypes.c_int,) * 2
op.dcp_split_merge_run.restype = None
op.dcp_ab_exchange_auto.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int)
op.dcp_ab_exchange_auto.restype = None
op.dcp_ab_merge_auto.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int)
op.dcp_ab_merge_auto.restype = None
assert op.dcp_dynamic_init(rank, args.bootstrap_address.encode(), 32) == 0
assert op.dcp_ab_init(256) == 0
stream = lambda: torch.npu.current_stream().npu_stream
precision = []
records = []


def make(n, seed, empty=0):
    gen = torch.Generator().manual_seed(seed)
    vv = torch.randn((4, n, 64, 512), generator=gen).bfloat16()
    mm = torch.randn((4, n, 64), generator=gen) * 12
    ss = torch.rand((4, n, 64), generator=gen) * 10 + 0.01
    if empty == 1:
        ss[0] = 0
    if empty == 2:
        ss.zero_()
    weight = torch.softmax(mm + ss.log(), dim=0)
    expect = (
        (vv.float() * weight[..., None])
        .sum(0)
        .bfloat16()[:, rank * 16 : (rank + 1) * 16]
        .contiguous()
    )
    v = vv[rank].npu()
    m = mm[rank].npu()
    s = ss[rank].npu()
    out = torch.empty((n, 16, 512), dtype=torch.bfloat16, device="npu")
    heads = 1
    while heads * 2 <= 8 and heads * 2 <= n:
        heads *= 2
    peer_bytes = n * 16 * 512 * 2 + (n * 16 // heads) * 64
    send = torch.empty((4, peer_bytes), dtype=torch.uint8, device="npu")
    recv = torch.empty_like(send)

    def pack():
        op.dcp_ab_pack(
            stream(), v.data_ptr(), m.data_ptr(), s.data_ptr(), send.data_ptr(), n
        )

    def merge(ptr):
        op.dcp_ab_merge_hccl_common(stream(), ptr, out.data_ptr(), n)

    def original():
        return dcp_a2a_lse_reduce(v, m, group, softmax_sum=s)

    def ascend_hccl():
        pack()
        dist.all_to_all_single(recv, send, group=hccl)
        merge(recv.data_ptr())
        return out

    def ascend_shmem():
        pack()
        op.dcp_ab_exchange_auto(stream(), send.data_ptr(), n)
        op.dcp_ab_merge_auto(stream(), out.data_ptr(), n)
        return out

    def fused():
        op.dcp_dynamic_merge_run(
            stream(), v.data_ptr(), m.data_ptr(), s.data_ptr(), out.data_ptr(), n
        )
        return out

    def split():
        for base in range(0, n, 32):
            count = min(32, n - base)
            for stage in [0, 1]:
                op.dcp_split_merge_run(
                    stream(),
                    v.data_ptr() + base * 64 * 512 * 2,
                    m.data_ptr() + base * 64 * 4,
                    s.data_ptr() + base * 64 * 4,
                    out.data_ptr() + base * 16 * 512 * 2,
                    count,
                    stage,
                )
        return out

    funcs = {
        "A_original": original,
        "B_ascend_hccl": ascend_hccl,
        "C_ascend_shmem": ascend_shmem,
        "D_fused": fused,
        "E_split_boundary": split,
    }
    return funcs, expect, (v, m, s, out, send, recv), peer_bytes


def validate(n, seed, empty=0, graph_test=False):
    funcs, expect, keep, pbytes = make(n, seed, empty)
    bresult = None
    dresult = None
    errs = {}
    for name, fn in funcs.items():
        dist.barrier()
        actual = fn()
        torch.npu.synchronize()
        actual = actual.cpu()
        torch.testing.assert_close(actual, expect, rtol=1e-2, atol=2e-3, equal_nan=True)
        if torch.isfinite(expect).all():
            assert torch.isfinite(actual).all()
        if name == "B_ascend_hccl":
            bresult = actual
        if name == "C_ascend_shmem":
            torch.testing.assert_close(actual, bresult, rtol=0, atol=0, equal_nan=True)
        if name == "D_fused":
            dresult = actual
        if name == "E_split_boundary":
            torch.testing.assert_close(actual, dresult, rtol=0, atol=0, equal_nan=True)
        errs[name] = (
            float(torch.nan_to_num(actual.float() - expect.float()).abs().max())
            if n
            else 0
        )
    if graph_test:
        for name, fn in funcs.items():
            for _ in range(3):
                fn()
            torch.npu.synchronize()
            dist.barrier()
            g = torch.npu.NPUGraph()
            with torch.npu.graph(g):
                result = fn()
            torch.npu.synchronize()
            for epoch in range(3):
                keep[0].add_(0.125)
                dist.barrier()
                g.replay()
                torch.npu.synchronize()
                # All peers mutate v equally, so normalized weighted sum increases equally.
                tensors = [torch.empty_like(keep[0]) for _ in range(4)]
                dist.all_gather(tensors, keep[0], group=hccl)
                ls = [torch.empty_like(keep[1]) for _ in range(4)]
                sums = [torch.empty_like(keep[2]) for _ in range(4)]
                dist.all_gather(ls, keep[1], group=hccl)
                dist.all_gather(sums, keep[2], group=hccl)
                ww = torch.softmax(torch.stack(ls) + torch.stack(sums).log(), dim=0)
                exact = (
                    (torch.stack(tensors).float() * ww[..., None])
                    .sum(0)
                    .bfloat16()[:, rank * 16 : (rank + 1) * 16]
                    .contiguous()
                )
                torch.testing.assert_close(
                    result, exact, rtol=1e-2, atol=2e-3, equal_nan=True
                )
    precision.append(
        {
            "queries": n,
            "empty": empty,
            "graph": graph_test,
            "max_abs": errs,
            "all_pass": True,
        }
    )
    (root / f"precision-rank{rank}.json").write_text(json.dumps(precision, indent=2))
    if rank == 0:
        print("PRECISION_PASS", n, empty, graph_test, flush=True)


for n in [1, 2, 3, 4, 5, 7, 8, 12, 16, 17, 20, 28, 31, 32, 33, 63, 64, 65, 128, 129]:
    validate(n, 9000 + n, graph_test=n in [1, 4, 16, 33, 65, 129])
for empty in [1, 2]:
    validate(17, 9550 + empty, empty)

for n in [1, 3, 4, 16, 17, 33, 65, 129]:
    funcs, expect, keep, pbytes = make(n, 16500 + n)
    fn = funcs["C_ascend_shmem"]
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    dist.barrier()
    odd = torch.npu.NPUGraph()
    with torch.npu.graph(odd):
        for _ in range(3):
            last = fn()
    torch.npu.synchronize()
    dist.barrier()
    keep[1].zero_()
    keep[2].fill_(1)
    for iteration in range(41):
        keep[0].fill_(rank + iteration * 0.25)
        if rank == 0 and iteration % 7 == 0:
            time.sleep(0.001)
        odd.replay()
        # Each PE checks locally without a cross-rank host barrier. Data changes
        # between odd-call replays, so stale/overwritten receive slots are observable.
        torch.npu.synchronize()
        want = torch.full_like(last.cpu(), 1.5 + iteration * 0.25)
        torch.testing.assert_close(last.cpu(), want, rtol=0, atol=0)
    dist.barrier()
    if rank == 0:
        print("ODD_AUTO_PHASE_PASS", n, flush=True)
(root / f"odd-phase-rank{rank}.json").write_text(
    json.dumps(
        {
            "shapes": [1, 3, 4, 16, 17, 33, 65, 129],
            "calls_per_graph": 3,
            "replays_without_barrier": 41,
            "rank0_jitter_ms": 1,
            "pass": True,
        },
        indent=2,
    )
)


dist.barrier()
if rank == 0:
    print("PRECISION_ALL_PASS", flush=True)
for n in [4, 16, 32, 64]:
    funcs, expect, keep, pbytes = make(n, 10000 + n)
    graphs = {}
    for name, fn in funcs.items():
        for _ in range(5):
            fn()
        torch.npu.synchronize()
        dist.barrier()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            for _ in range(24):
                fn()
        torch.npu.synchronize()
        graphs[name] = graph
    timings = {k: [] for k in graphs}
    for trial in range(21):
        order = list(graphs)
        # Rotate and reverse to avoid correlating variant with elapsed time.
        order = order[trial % len(order) :] + order[: trial % len(order)]
        if trial % 2:
            order.reverse()
        for name in order:
            graph = graphs[name]
            for _ in range(3):
                graph.replay()
            torch.npu.synchronize()
            dist.barrier()
            a = torch.npu.Event(enable_timing=True)
            b = torch.npu.Event(enable_timing=True)
            a.record()
            for _ in range(8):
                graph.replay()
            b.record()
            b.synchronize()
            timings[name].append(a.elapsed_time(b) / 192)
    local = {"rank": rank, "queries": n, "ms_per_layer": timings}
    allrows = [None] * 4
    dist.all_gather_object(allrows, local)
    if rank == 0:
        result = {
            "queries": n,
            "bytes_per_peer": pbytes,
            "remote_bytes_per_rank": pbytes * 3,
            "ranks": allrows,
            "median_rankmax_ms": {
                k: statistics.median(
                    max(row["ms_per_layer"][k][t] for row in allrows) for t in range(21)
                )
                for k in graphs
            },
            "median_rankmean_ms": {
                k: statistics.median(
                    statistics.mean(row["ms_per_layer"][k][t] for row in allrows)
                    for t in range(21)
                )
                for k in graphs
            },
        }
        records.append(result)
        (root / "operator-ablation.json").write_text(json.dumps(records, indent=2))
        print("PERF", n, json.dumps(result["median_rankmax_ms"]), flush=True)
    if n == 16 and args.profile:
        # Profiler is outside event measurements; preserve the same graph implementations.
        from torch_npu.profiler import (
            ProfilerActivity,
            ProfilerLevel,
            _ExperimentalConfig,
            profile,
            tensorboard_trace_handler,
        )

        profdir = root / "profiles" / f"rank{rank}"
        profdir.mkdir(parents=True, exist_ok=True)
        dist.barrier()
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.NPU],
            on_trace_ready=tensorboard_trace_handler(str(profdir)),
            record_shapes=True,
            with_stack=False,
            experimental_config=_ExperimentalConfig(
                profiler_level=ProfilerLevel.Level1
            ),
        ) as prof:
            for name in graphs:
                with torch.autograd.profiler.record_function(name):
                    graphs[name].replay()
                torch.npu.synchronize()
                dist.barrier()
            prof.step()
        print("PROFILE_DONE", rank, flush=True)
dist.barrier()
op.dcp_dynamic_finalize()
dist.destroy_process_group()
print("COMPLETE", rank, flush=True)
