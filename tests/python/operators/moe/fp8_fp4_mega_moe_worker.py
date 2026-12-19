"""Check shared-expert Combine and time low-latency MegaMoE on one EP8 node."""

import argparse
import os
from functools import partial
from statistics import median
from unittest import TestCase

import deep_gemm
import torch
import torch.distributed as dist


def random_pair(shape, seed):
    """Routed weights have an expert dimension and pack two E2M1 values per byte."""
    torch.npu.manual_seed(seed)
    if len(shape) == 3:
        data = torch.randint(
            -128, 128, (*shape[:-1], shape[-1] // 2), dtype=torch.int8, device="npu"
        )
    else:
        data = (torch.randn(shape, dtype=torch.bfloat16, device="npu") * 32).to(
            torch.float8_e4m3fn
        )
    scales = torch.randint(
        123, 131, (*shape[:-1], shape[-1] // 32), dtype=torch.uint8, device="npu"
    )
    return data, scales.view(torch.int16)


class DecodeCase:
    """Generate deterministic routed and shared weights for EP8 decode."""

    def __init__(self, buffer, op):
        self.op = op
        self.buffer = buffer
        self.rank = buffer.group.rank()
        experts = buffer.num_experts // buffer.group.size()
        hidden, mid = buffer.hidden, buffer.intermediate_hidden
        self.routed = deep_gemm.transform_weights_for_mega_moe(
            random_pair((experts, 2 * mid, hidden), 20000 + self.rank),
            random_pair((experts, hidden, mid), 21000 + self.rank),
        )
        self.shared = deep_gemm.transform_weights_for_mega_moe(
            random_pair((2 * mid, hidden), 24000),
            random_pair((hidden, mid), 25000),
        )

    def generate_data(self, rows):
        buf = self.buffer
        x, sf = random_pair((rows, buf.hidden), 22000 + self.rank)
        generator = torch.Generator(device="npu").manual_seed(23000 + self.rank)
        scores = torch.randn((rows, buf.num_experts), generator=generator, device="npu")
        values, ids = scores.topk(buf.num_topk, sorted=False)
        buf.x[:rows].copy_(x)
        buf.x_sf[:rows].copy_(sf)
        buf.topk_idx[:rows].copy_(ids)
        buf.topk_weights[:rows].copy_(values.softmax(dim=-1))
        self.y = torch.empty((rows, buf.hidden), dtype=torch.bfloat16, device="npu")

    def run(self, cores=None, scale=1.5):
        self.op(
            self.y,
            *self.routed,
            self.buffer,
            shared_l1_weights=self.shared[0],
            shared_l2_weights=self.shared[1],
            activation_clamp=10.0,
            shared_routed_post_scale=scale,
            num_ai_cores=cores,
        )
        return self.y


def check_reference(buffer, op, *, scales=(1.0, 1.5), rank_shift=0):
    """Use single-column projections so the full MoE has a closed-form CPU reference."""
    rank = buffer.group.rank()
    ranks = buffer.group.size()
    local_experts = buffer.num_experts // ranks
    hidden, mid = buffer.hidden, buffer.intermediate_hidden

    fp8_one, fp4_one = 0x38, 0x02
    unit_exponent = 127

    def projection(rows, cols, *, shared, exponent=0):
        # The first column is 2**exponent, all other entries are zero.
        # E2M1 packs two FP4 values per byte. E8M0 has exponent bias 127.
        batch = () if shared else (local_experts,)
        shape = (*batch, rows, cols if shared else cols // 2)
        data = torch.zeros(shape, dtype=torch.int8, device="npu")
        data[..., 0] = fp8_one if shared else fp4_one
        if shared:
            data = data.view(torch.float8_e4m3fn)
        scales = torch.full(
            (*batch, rows, cols // 32),
            unit_exponent + exponent,
            dtype=torch.uint8,
            device="npu",
        )
        return data, scales.view(torch.int16)

    def weights(shared):
        return deep_gemm.transform_weights_for_mega_moe(
            projection(2 * mid, hidden, shared=shared),
            projection(hidden, mid, shared=shared, exponent=0 if shared else -rank),
        )

    # Cover every mask, including no routed rows, with nonzero weights in ignored slots.
    slots = torch.arange(buffer.num_topk)
    rows = 1 << buffer.num_topk
    masks = torch.arange(rows)[:, None]
    active = (masks & (1 << slots)) != 0
    owners = (masks + slots + rank_shift) % ranks
    ids = (owners * local_experts).masked_fill(~active, -1)
    # Use non-dyadic weights so rounding the routed sum before scaling matters.
    route_weights = (1 + slots.float()) / 17
    buffer.x[:rows].view(torch.uint8).fill_(fp8_one)
    buffer.x_sf[:rows].view(torch.uint8).fill_(unit_exponent)
    buffer.topk_idx[:rows].copy_(ids)
    buffer.topk_weights[:rows].copy_(route_weights.expand_as(ids).contiguous())

    # The gate and up projections both produce 1. Quantized SiLU(1) * 1 is exactly 0.75.
    # Experts on rank r contribute 0.75 * 2**(-r). The shared expert always adds 0.75.
    contributions = 0.75 * torch.exp2(-owners.float()) * route_weights
    routed = contributions.masked_fill(~active, 0).sum(dim=1).bfloat16()
    shared_up, shared_down = weights(shared=True)
    routed_up, routed_down = weights(shared=False)
    y = torch.empty((rows, hidden), device="npu", dtype=torch.bfloat16)
    for scale in scales:
        op(
            y,
            routed_up,
            routed_down,
            buffer,
            shared_l1_weights=shared_up,
            shared_l2_weights=shared_down,
            activation_clamp=10.0,
            shared_routed_post_scale=scale,
        )
        expected = (0.75 + scale * routed.float()).bfloat16()
        torch.testing.assert_close(
            y.cpu(), expected[:, None].expand_as(y), rtol=0, atol=0
        )


def check_shared_views(target, op):
    """Change the expert owners on reuse so stale target rows have the wrong value."""
    draft = deep_gemm.SymmBuffer(
        target.group,
        num_experts=128,
        num_max_tokens_per_rank=target.num_max_tokens_per_rank,
        num_topk=3,
        hidden=target.hidden,
        intermediate_hidden=target.intermediate_hidden,
        num_shared_experts=1,
        base=target,
    )
    try:
        check_reference(target, op, scales=(1.5,))
        check_reference(draft, op, scales=(1.5,))
        check_reference(target, op, scales=(1.5,), rank_shift=1)
    finally:
        draft.destroy()


def check_arguments(case, active):
    check = TestCase()
    for cores in (0, 1, active + 2):
        with check.assertRaisesRegex(RuntimeError, "num_ai_cores"):
            case.run(cores)
    with check.assertRaisesRegex(RuntimeError, "finite scale"):
        case.run(scale=float("nan"))

    # Reject misplaced scales before launch without accessing another rank's NPU.
    weight, scales = case.shared[0]
    with check.assertRaisesRegex(RuntimeError, "weights and scales must be on"):
        case.op(
            case.y,
            *case.routed,
            case.buffer,
            shared_l1_weights=(weight, torch.empty_like(scales, device="meta")),
            shared_l2_weights=case.shared[1],
        )


def measure(case, cores):
    # Warm up both launch geometries before alternating the order of the pairs.
    for count in cores:
        for _ in range(5):
            case.run(count)
    samples = {count: [] for count in cores}
    repeats = 60
    for i in range(8):
        for count in cores if i % 2 == 0 else reversed(cores):
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            dist.barrier()
            torch.npu.synchronize()
            start.record()
            for _ in range(repeats):
                case.run(count)
            end.record()
            torch.npu.synchronize()
            samples[count].append(start.elapsed_time(end) * 1000 / repeats)
    return {count: round(median(times), 2) for count, times in samples.items()}


def main():
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider-only", action="store_true")
    parser.add_argument("--accuracy-only", action="store_true")
    parser.add_argument(
        "--rows", type=int, nargs="+", default=[288], help="Local token counts per rank"
    )
    args = parser.parse_args()
    capacity = 2048
    if not all(0 < rows <= capacity for rows in args.rows):
        parser.error(f"--rows must be between 1 and {capacity}")
    if args.provider_only:
        op = partial(deep_gemm.fp8_fp4_mega_moe, low_latency=True)
    else:
        from sgl_kernel_npu.operators.moe import fp8_fp4_mega_moe

        op = fp8_fp4_mega_moe
    dist.init_process_group("hccl")
    group = dist.group.WORLD
    assert group.size() == 8
    rank = group.rank()
    group._get_backend(torch.device("npu", rank)).get_hccl_comm_name(
        rank, init_comm=True
    )
    buffer = deep_gemm.SymmBuffer(
        group,
        hidden=5120,
        intermediate_hidden=2304,
        num_experts=384,
        num_topk=6,
        num_max_tokens_per_rank=capacity,
        num_shared_experts=1,
    )
    try:
        active = deep_gemm.get_num_sms()
        assert active in (28, 32), f"Expected 28 or 32 AI cores, got {active}"
        if rank == 0:
            print(
                f"deep_gemm={deep_gemm.__file__} active_cores={active} op={op}",
                flush=True,
            )
        check_reference(
            buffer, op if args.provider_only else partial(op, impl="deep_gemm")
        )
        dist.barrier()
        if rank == 0:
            print("CPU reference passed for all 64 routing masks", flush=True)
        if 288 in args.rows:
            check_shared_views(buffer, op)
            dist.barrier()
            if rank == 0:
                print("EP8 target/draft/target CPU reference passed", flush=True)
        case = DecodeCase(buffer, op)
        cores = (20, active)
        for rows in args.rows:
            case.generate_data(rows)
            reference = case.run(active).cpu()
            assert torch.isfinite(reference).all() and reference.abs().max() > 0
            for count in (20, None, active):
                torch.testing.assert_close(
                    case.run(count).cpu(), reference, rtol=0, atol=0
                )
            if rows == 288:
                check_arguments(case, active)
                # The original API must stay usable when post-scaling is disabled.
                original = case.run(scale=None).cpu()
                torch.testing.assert_close(
                    case.run(active, scale=None).cpu(), original, rtol=0, atol=0
                )
            if args.accuracy_only:
                continue
            timings = measure(case, cores)
            if rank == 0:
                print(f"rows={rows} rank=0 median_us={timings}", flush=True)
        dist.barrier()
    finally:
        buffer.destroy()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
