"""Merge expert outputs in one streaming pass."""

import torch
import triton
import triton.language as tl

from ..utils.triton_utils import get_device_properties


@triton.jit(do_not_specialize=["count", "scale"])
def _merge_routed_experts_kernel(shared, routed, scale, count, BLOCK: tl.constexpr):
    for tile in range(tl.program_id(0), (count - 1) // BLOCK + 1, tl.num_programs(0)):
        offsets = tile * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < count
        original = tl.load(shared + offsets, mask, other=0.0).to(tl.float32)
        values = tl.load(routed + offsets, mask, other=0.0).to(tl.float32)
        product = (values * scale).to(tl.bfloat16).to(tl.float32)
        tl.store(shared + offsets, (original + product).to(tl.bfloat16), mask)


def merge_routed_experts_(shared, routed, scale):
    if shared.device.type != "npu":
        raise ValueError("Triton expert merge requires an NPU")
    count = shared.numel()
    if not count:
        return
    block = 4096
    with torch.npu.device(shared.device):
        _, cores = get_device_properties()
        programs = min(cores, triton.cdiv(count, block))
        _merge_routed_experts_kernel[(programs,)](
            shared, routed, scale, count, BLOCK=block
        )
