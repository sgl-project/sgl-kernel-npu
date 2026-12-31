# SPDX-License-Identifier: Apache-2.0
"""Run with torchrun on one or eight NPUs. All ranks use the same launch mode."""

import os
import statistics
import time

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
from sgl_kernel_npu.operators import moe

perf_shape = [1, 288]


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


def generate_data(buf, rows):
    slots = torch.arange(buf.num_topk)
    active = 1 + torch.arange(rows) % buf.num_topk
    # Rotate across ranks and keep a nonzero weight in each inactive slot.
    local = buf.num_experts // buf.group.size()
    owners = (torch.arange(rows)[:, None] + slots) % buf.group.size()
    ids = (owners * local + slots).masked_fill(slots >= active[:, None], -1)
    buf.x[:rows].view(torch.uint8).fill_(0x38)
    buf.x_sf[:rows].fill_(0x7F7F)
    buf.topk_idx[:rows].copy_(ids)
    weights = (slots + 1) / 32
    buf.topk_weights[:rows].copy_(weights.repeat(rows, 1))
    return weights.cumsum(0)[active - 1]


def check(buf, routed, shared, rows):
    routed_weight = generate_data(buf, rows)
    y = torch.empty((rows, buf.hidden), dtype=torch.bfloat16, device="npu")

    def run(scale):
        moe.deepgemm_mega_moe(
            y,
            *routed,
            buf,
            shared_l1_weights=shared[0],
            shared_l2_weights=shared[1],
            shared_routed_post_scale=scale,
            low_latency=False,
        )

    # Each projection selects coordinate zero. SiLU(1) rounds to FP8 0.75.
    # Scale the routed sum only. The shared contribution is always 0.75.
    for scale in (0.0, 1.5):
        run(scale)
        expected = (0.75 + 0.75 * routed_weight * scale).bfloat16()
        torch.testing.assert_close(
            y.cpu(), expected[:, None].expand_as(y), rtol=0, atol=0
        )

    if rows in perf_shape:
        for _ in range(5):
            run(1.5)
        torch.npu.synchronize()
        samples = []
        for _ in range(21):
            start = time.perf_counter()
            run(1.5)
            torch.npu.synchronize()
            samples.append((time.perf_counter() - start) * 1e6)
        if dist.get_rank() == 0:
            print(
                f"EP{dist.get_world_size()} rows={rows} rank 0 median {statistics.median(samples):.2f} us"
            )


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    try:
        group = dist.group.WORLD
        assert group.size() in (1, 8)
        h, mid, local = 5120, 2304, 48
        # Pack before the first collective workspace allocation.
        routed = moe.transform_weights_for_mega_moe(
            projection((local, 2 * mid, h), False), projection((local, h, mid), False)
        )
        shared = moe.transform_weights_for_mega_moe(
            projection((2 * mid, h), True), projection((h, mid), True)
        )
        group._get_backend(torch.device("npu", rank)).get_hccl_comm_name(
            rank, init_comm=True
        )
        buf = moe.get_deepgemm_mega_moe_buffer(
            group, local * group.size(), 512, 6, h, mid, num_shared_experts=1
        )
        try:
            for rows in perf_shape:
                check(buf, routed, shared, rows)
            dist.barrier()
            if rank == 0:
                print("DeepGEMM MegaMoE matched the BF16 reference exactly")
        finally:
            torch.npu.synchronize()
            buf.destroy()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
