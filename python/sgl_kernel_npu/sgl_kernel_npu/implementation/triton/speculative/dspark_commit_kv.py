"""DSpark draft-ring commit for Ascend 950.

Based on the V4 FP8 layout and three-stage algorithm in randgun/sglang#140
(commits 285b648344 and 1a88e840eb). Use a single stacked projection and
one Triton program per stage and row tile, with a shared slot vector.
"""

import torch
import torch_npu
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["rows"])
def _commit_kv_quant_kernel(
    Kv,
    Rstd,
    Gamma,
    Cos,
    Sin,
    Slots,
    Ring0,
    Ring1,
    Ring2,
    Effective,
    rows,
    capacity,
    rope_stage_stride,
    BLOCK: tl.constexpr,
):
    # Each tile covers BLOCK rows of one stage. The V4 row contains 448
    # NoPE channels in seven groups of 64 and 64 rotary channels.
    stage = tl.program_id(0) % 3
    row = tl.program_id(0) // 3 * BLOCK + tl.arange(0, BLOCK)
    active = row < rows
    if stage == 0:
        ring = Ring0
    elif stage == 1:
        ring = Ring1
    else:
        ring = Ring2
    slot = tl.load(Slots + row, active, -1).to(tl.int64)
    dead = (slot < 0) | (slot >= capacity)
    slot = tl.where(dead, capacity, slot)
    if stage == 0:
        tl.store(Effective + row, slot.to(tl.int32), active)

    # Invalid rows share one sink. Only the first program of each stage
    # writes it, even if invalid slots occur in several different tiles.
    if tl.program_id(0) < 3:
        has_dead = 0
        for start in range(0, rows, 128):
            scan = start + tl.arange(0, 128)
            ids = tl.load(Slots + scan, scan < rows, 0)
            has_dead = has_dead | tl.max(
                ((ids < 0) | (ids >= capacity)).to(tl.int32), axis=0
            )
        sink_offset = capacity.to(tl.int64) * 608
        byte = tl.arange(0, 1024)
        # BF16 2**-22 has little-endian bytes 0x80, 0x34.
        scale_byte = tl.where(byte % 2 == 0, 128, 52)
        sink_value = tl.where(byte < 576, 0, scale_byte)
        tl.store(
            ring + sink_offset + byte,
            sink_value.to(tl.uint8),
            (byte < 590) & (has_dead != 0),
        )
    active = active & ~dead

    inv = tl.load(Rstd + row * 3 + stage, active, 0.0)
    base = (row * 3 + stage) * 512
    group = tl.arange(0, 8)
    channel = tl.arange(0, 64)
    # Keep slot-dependent NoPE memory masks two-dimensional on Ascend 950.
    # Reshape only the normalized values for the per-group reduction.
    dim = tl.arange(0, 512)
    valid = active[:, None] & (dim[None, :] < 448)
    x = tl.load(Kv + base[:, None] + dim[None, :], valid, 0.0).to(tl.float32)
    g = tl.load(Gamma + stage * 512 + dim, dim < 448, 0.0).to(tl.float32)
    norm = (x * inv[:, None] * g[None, :]).to(tl.bfloat16).to(tl.float32)
    norm = tl.reshape(norm, (BLOCK, 8, 64))
    amax = tl.max(tl.abs(norm), axis=2)
    scale = tl.exp2(tl.ceil(tl.log2(tl.maximum(amax / 448.0, 2.0**-22))))
    # Round the divisor to the stored scale before resolving E4M3 ties.
    scale = scale.to(tl.bfloat16).to(tl.float32)
    fp8 = tl.clamp(norm / scale[:, :, None], -448.0, 448.0).to(tl.float8e4nv)
    # Byte offsets 0, 128 and 576 correspond to RoPE, E4M3 and BF16 scales.
    # Preserve the trailing 18 padding bytes and all unrelated ring rows.
    dst = slot * 608
    tl.store(
        ring + dst[:, None] + 128 + dim[None, :],
        tl.reshape(fp8, (BLOCK, 512)).to(tl.uint8, bitcast=True),
        valid,
    )
    bf = ring.to(tl.pointer_type(tl.bfloat16))
    tl.store(
        bf + slot[:, None] * 304 + 288 + group[None, :],
        scale.to(tl.bfloat16),
        active[:, None] & (group[None, :] < 7),
    )

    idx = 448 + channel
    other = 448 + (channel ^ 1)
    a = tl.load(Kv + base[:, None] + idx[None, :], active[:, None], 0.0).to(tl.float32)
    b = tl.load(Kv + base[:, None] + other[None, :], active[:, None], 0.0).to(
        tl.float32
    )
    ga = tl.load(Gamma + stage * 512 + idx).to(tl.float32)
    gb = tl.load(Gamma + stage * 512 + other).to(tl.float32)
    a = (a * inv[:, None] * ga[None, :]).to(tl.bfloat16).to(tl.float32)
    b = (b * inv[:, None] * gb[None, :]).to(tl.bfloat16).to(tl.float32)
    pos = stage * rope_stage_stride + row[:, None] * 64 + channel[None, :]
    c = tl.load(Cos + pos, active[:, None], 0.0).to(tl.float32)
    s = tl.load(Sin + pos, active[:, None], 0.0).to(tl.float32)
    rotated = a * c + tl.where(channel[None, :] % 2 == 0, -b, b) * s
    tl.store(
        bf + slot[:, None] * 304 + channel[None, :],
        rotated.to(tl.bfloat16),
        active[:, None],
    )


def dspark_commit_kv(x, weight, weight_scale, gamma, cos, sin, slots, caches, eps):
    if x.device.type != "npu":
        raise ValueError("Triton DSpark commit requires NPU tensors")
    rows = x.size(0)
    effective = torch.empty_like(slots, dtype=torch.int32)
    if not rows:
        return effective
    with torch.npu.device(x.device):
        # K-major views match the dense MXFP8 matmul ABI. Quantize x only once.
        values, scales = torch.ops.npu.npu_dynamic_mx_quant(
            x, dst_type=torch.float8_e4m3fn
        )
        kv = torch.ops.npu.npu_quant_matmul(
            values,
            weight.t(),
            scale=weight_scale.transpose(0, 1),
            pertoken_scale=scales,
            scale_dtype=torch.float8_e8m0fnu,
            pertoken_scale_dtype=torch.float8_e8m0fnu,
            output_dtype=torch.bfloat16,
            group_sizes=(1, 1, 32),
        ).view(rows, 3, 512)
        # RSTD is independent of gamma. Each stage applies its own gamma below.
        _, rstd = torch_npu.npu_rms_norm(kv, gamma[0], eps)
        # Keep the live quantization tile bounded at 4 x 8 x 64 values.
        block = 4
        _commit_kv_quant_kernel[(3 * triton.cdiv(rows, block),)](
            kv,
            rstd,
            gamma,
            cos,
            sin,
            slots,
            *caches,
            effective,
            rows,
            caches[0].size(0) - 1,
            0 if cos.ndim == 2 else cos.stride(0),
            block,
            num_warps=4,
        )
    return effective
