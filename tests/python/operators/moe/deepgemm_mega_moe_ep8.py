"""Run with torchrun --standalone --nproc-per-node=8 on one Ascend 950 host."""

import argparse
import os

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401


def projection(shape, shared):
    # Both projections select the first coordinate. Pack E2M1 pairs low nibble first.
    rows, cols = shape[-2:]
    batch = shape[:-2]
    if shared:
        data = torch.zeros(shape, dtype=torch.uint8, device="npu")
        data[:, 0] = 0x38  # E4M3 1.0
        data = data.view(torch.float8_e4m3fn)
    else:
        data = torch.zeros((*batch, rows, cols // 2), dtype=torch.int8, device="npu")
        data[..., 0] = 0x02  # E2M1 (1, 0)
    # Each int16 contains two E8M0 unit scales, one per 32 values.
    scales = torch.full(
        (*batch, rows, cols // 64), 0x7F7F, dtype=torch.int16, device="npu"
    )
    return data, scales


def check(buf, impl):
    from sgl_kernel_npu.operators.moe import deepgemm_mega_moe

    h, mid = buf.hidden, buf.intermediate_hidden
    local = buf.num_experts // buf.group.size()
    routed = buf.transform_weights(
        projection((local, 2 * mid, h), False), projection((local, h, mid), False)
    )
    shared = buf.transform_weights(
        projection((2 * mid, h), True), projection((h, mid), True)
    )
    # Vary the number of active routes from one to six. Each route visits
    # a different rank, and ignored slots retain a nonzero routing weight.
    rows = 288
    slots = torch.arange(buf.num_topk)
    active = 1 + torch.arange(rows) % buf.num_topk
    owners = (torch.arange(rows)[:, None] + slots) % buf.group.size()
    ids = (owners * local).masked_fill(slots >= active[:, None], -1)
    buf.x[:rows].view(torch.uint8).fill_(0x38)  # E4M3 1.0
    buf.x_sf[:rows].fill_(0x7F7F)
    buf.topk_idx[:rows].copy_(ids)
    # Distinct binary fractions expose route/weight mismatches without rounding noise.
    weights = (slots + 1) / 32
    buf.topk_weights[:rows].copy_(weights.repeat(rows, 1))
    y = torch.empty((rows, h), dtype=torch.bfloat16, device="npu")

    # Each expert emits SiLU(1) * 1 rounded to E4M3, exactly 0.75.
    # The shared expert contributes once, independent of the routed scale.
    # Only the leading active slots contribute, even when the others have weights.
    routed_weight = weights.cumsum(0)[active - 1]
    for scale in (0.0, 1.0, 1.5):
        deepgemm_mega_moe(
            y,
            *routed,
            buf,
            impl=impl,
            low_latency=True,
            shared_l1_weights=shared[0],
            shared_l2_weights=shared[1],
            shared_routed_post_scale=scale,
        )
        expected = (0.75 + 0.75 * routed_weight * scale).bfloat16()
        torch.testing.assert_close(
            y.cpu(), expected[:, None].expand_as(y), rtol=0, atol=0
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--impl", choices=["deep_gemm", "deep_gemm_pod"], default="deep_gemm"
    )
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    from sgl_kernel_npu.operators.moe import get_deepgemm_mega_moe_buffer

    dist.init_process_group("hccl")
    try:
        group = dist.group.WORLD
        assert group.size() == 8
        group._get_backend(torch.device("npu", rank)).get_hccl_comm_name(
            rank, init_comm=True
        )
        buf = get_deepgemm_mega_moe_buffer(
            group,
            num_experts=384,
            num_max_tokens_per_rank=2048,
            num_topk=6,
            hidden=5120,
            intermediate_hidden=2304,
            num_shared_experts=1,
            impl=args.impl,
        )
        try:
            check(buf, args.impl)
            dist.barrier()
            if rank == 0:
                print(f"{args.impl} EP8 shared MegaMoE matched the BF16 reference")
        finally:
            torch.npu.synchronize()
            buf.destroy()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
