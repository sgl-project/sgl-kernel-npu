"""Compare EP8 shared-expert output against a closed-form CPU reference."""

import argparse
import inspect
import os
from functools import partial

import deep_gemm
import torch
import torch.distributed as dist

FP8_ONE = 0x38  # E4M3
FP4_ONE = 0x02  # E2M1
UNIT_EXPONENT = 127  # E8M0


def make_weights(buffer, rank):
    """Single-column projections give each expert rank a distinct contribution."""
    local_experts = buffer.num_experts // buffer.group.size()
    hidden, mid = buffer.hidden, buffer.intermediate_hidden

    def projection(rows, cols, *, shared, exponent=0):
        # The first column is 2**exponent, all other entries are zero.
        # E2M1 packs two FP4 values per byte. E8M0 has exponent bias 127.
        batch = () if shared else (local_experts,)
        shape = (*batch, rows, cols if shared else cols // 2)
        data = torch.zeros(shape, dtype=torch.int8, device="npu")
        data[..., 0] = FP8_ONE if shared else FP4_ONE
        if shared:
            data = data.view(torch.float8_e4m3fn)
        scales = torch.full(
            (*batch, rows, cols // 32),
            UNIT_EXPONENT + exponent,
            dtype=torch.uint8,
            device="npu",
        )
        return data, scales.view(torch.int16)

    def weights(shared):
        return deep_gemm.transform_weights_for_mega_moe(
            projection(2 * mid, hidden, shared=shared),
            projection(hidden, mid, shared=shared, exponent=0 if shared else -rank),
        )

    return weights(False), weights(True)


def fill_inputs(buffer, rows):
    # Repeat all 64 masks, including the empty mask. Ignored slots keep nonzero weights.
    slots = torch.arange(buffer.num_topk)
    masks = torch.arange(rows)[:, None]
    active = (masks & (1 << slots)) != 0
    ranks = buffer.group.size()
    owners = (masks + slots) % ranks
    ids = (owners * (buffer.num_experts // ranks)).masked_fill(~active, -1)
    route_weights = (1 + slots.float()) / 17
    buffer.x[:rows].view(torch.uint8).fill_(FP8_ONE)
    buffer.x_sf[:rows].view(torch.uint8).fill_(UNIT_EXPONENT)
    buffer.topk_idx[:rows].copy_(ids)
    buffer.topk_weights[:rows].copy_(route_weights.expand_as(ids).contiguous())

    return active, owners, route_weights


def reference(active, owners, route_weights, scale):
    # Both first projections produce 1. Each expert down projection scales by 2**(-rank).
    gate = torch.nn.functional.silu(torch.tensor(1.0))
    down = torch.exp2(-owners.float()).masked_fill(~active, 0)
    shared = gate.to(torch.float8_e4m3fn).float()
    if scale is None:
        weighted = (gate * route_weights).to(torch.float8_e4m3fn).float()
        routed = (down * weighted).sum(dim=1)
    else:
        # Round the routed sum once before scaling, even for scale=1.
        routed = (down * shared * route_weights).sum(dim=1).bfloat16().float() * scale
    return (shared + routed).bfloat16()


def main():
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    from sgl_kernel_npu.operators.moe import fp8_fp4_mega_moe

    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 257, 288])
    parser.add_argument("--perf", action="store_true")
    args = parser.parse_args()
    dist.init_process_group("hccl")
    group = dist.group.WORLD
    rank = group.rank()
    assert group.size() == 8
    group._get_backend(torch.device("npu", rank)).get_hccl_comm_name(
        rank, init_comm=True
    )
    buffer = deep_gemm.SymmBuffer(
        group,
        hidden=5120,
        intermediate_hidden=2304,
        num_experts=384,
        num_topk=6,
        num_max_tokens_per_rank=2048,
        num_shared_experts=1,
    )
    try:
        if rank == 0:
            print(f"EP8 active_cores={deep_gemm.get_num_sms()}", flush=True)
        routed, shared = make_weights(buffer, rank)
        params = inspect.signature(deep_gemm.fp8_fp4_mega_moe).parameters
        scales = (None, 1.0, 1.5) if "shared_routed_post_scale" in params else (None,)
        for rows in args.rows:
            inputs = fill_inputs(buffer, rows)
            y = torch.empty((rows, buffer.hidden), dtype=torch.bfloat16, device="npu")
            run = partial(
                fp8_fp4_mega_moe,
                y,
                *routed,
                buffer,
                shared_l1_weights=shared[0],
                shared_l2_weights=shared[1],
                activation_clamp=10.0,
            )
            for scale in scales:
                run(shared_routed_post_scale=scale)
                expected = reference(*inputs, scale)
                torch.testing.assert_close(
                    y.cpu(),
                    expected[:, None].expand(rows, buffer.hidden),
                    rtol=0,
                    atol=0,
                )
            dist.barrier()
            if rank == 0:
                print(
                    f"EP8 rows={rows} scales={scales} matched BF16 CPU reference",
                    flush=True,
                )
            if args.perf:
                run = partial(run, shared_routed_post_scale=scales[-1])
                for _ in range(5):
                    run()
                start = torch.npu.Event(enable_timing=True)
                end = torch.npu.Event(enable_timing=True)
                dist.barrier()
                start.record()
                repeats = 60
                for _ in range(repeats):
                    run()
                end.record()
                torch.npu.synchronize()
                if rank == 0:
                    print(
                        f"rows={rows} scale={scales[-1]} rank=0 mean_us={start.elapsed_time(end) * 1000 / repeats:.2f}"
                    )
    finally:
        buffer.destroy()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
