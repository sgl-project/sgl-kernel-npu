"""PyTorch reference implementation for moe_w8a8_active_grouped_matmul."""

import torch

_SUPPORTED_K2_DIMS = frozenset({128, 160, 256, 320, 512, 640, 768, 1024})
_MAX_ACTIVE_TILES = 2048
# 512 * 128 * 128 = 2^23 < 2^24, so float32 matmul over K-chunks of <= 512
# represents every int8 x int8 partial sum without IEEE-754 mantissa rounding.
_EXACT_INT32_K_CHUNK = 512


def _unpack_weight_to_ekn(
    weight: torch.Tensor, num_experts: int, k_dim: int, n_dim: int, name: str
) -> torch.Tensor:
    if weight.dtype != torch.int8:
        raise RuntimeError(f"{name} must have dtype int8, got {weight.dtype}")
    if not weight.is_contiguous():
        raise RuntimeError(f"{name} must be contiguous in logical or packed zN layout")
    expected_numel = num_experts * k_dim * n_dim
    if weight.numel() != expected_numel:
        raise RuntimeError(
            f"{name} element count mismatch: expected {expected_numel} for "
            f"[{num_experts}, {k_dim}, {n_dim}], got {weight.numel()}"
        )
    if weight.dim() == 5:
        if tuple(weight.shape) != (num_experts, n_dim // 32, k_dim // 16, 16, 32):
            raise RuntimeError(
                f"{name} 5-D packed zN shape must be "
                f"[{num_experts}, {n_dim // 32}, {k_dim // 16}, 16, 32], "
                f"got {list(weight.shape)}"
            )
        return weight.permute(0, 2, 3, 1, 4).reshape(num_experts, k_dim, n_dim)
    if weight.dim() == 3:
        if tuple(weight.shape) != (num_experts, k_dim, n_dim):
            raise RuntimeError(
                f"{name} 3-D shape must be [{num_experts}, {k_dim}, {n_dim}], "
                f"got {list(weight.shape)}"
            )
        if weight.device.type == "npu":
            import torch_npu

            # ACL_FORMAT_FRACTAL_NZ = 29, ACL_FORMAT_ND = 2
            if torch_npu.get_npu_format(weight) == 29:
                return torch_npu.npu_format_cast(weight, 2)
        return weight
    raise RuntimeError(
        f"{name} must be 3-D FRACTAL_NZ [E, K, N] or 5-D packed zN "
        f"[E, N/32, K/16, 16, 32], got {weight.dim()}-D"
    )


def _exact_int8_matmul_i32(a_i8: torch.Tensor, b_i8: torch.Tensor) -> torch.Tensor:
    m_dim, k_dim = a_i8.shape
    n_dim = b_i8.shape[1]
    acc = torch.zeros((m_dim, n_dim), dtype=torch.int32, device=a_i8.device)
    for k0 in range(0, k_dim, _EXACT_INT32_K_CHUNK):
        k1 = min(k0 + _EXACT_INT32_K_CHUNK, k_dim)
        part = torch.matmul(
            a_i8[:, k0:k1].to(torch.float32), b_i8[k0:k1, :].to(torch.float32)
        )
        acc.add_(part.to(torch.int32))
    return acc


def moe_w8a8_active_grouped_matmul(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    w13_weight: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_scale: torch.Tensor,
    group_list: torch.Tensor,
    group_list_type: int = 1,
    full_row_min_tiles: int = 0,
    block_dim: int = 0,
) -> torch.Tensor:
    """Active-expert W8A8 MoE grouped matmul + SwiGLU + dynamic INT8 quant + W2 down projection."""
    for tensor, name in (
        (x_scale, "x_scale"),
        (w13_weight, "w13_weight"),
        (w13_scale, "w13_scale"),
        (w2_weight, "w2_weight"),
        (w2_scale, "w2_scale"),
        (group_list, "group_list"),
    ):
        if tensor.device != x.device:
            raise RuntimeError(f"{name} must be on the same NPU device as x")

    if x.dtype != torch.int8:
        raise RuntimeError(f"x must be int8, got {x.dtype}")
    if x.dim() != 2 or not x.is_contiguous():
        raise RuntimeError("x must be a contiguous 2-D tensor")
    if x_scale.dtype != torch.float32 or not x_scale.is_contiguous():
        raise RuntimeError("x_scale must be a contiguous float32 tensor")
    if not (x_scale.dim() == 1 or (x_scale.dim() == 2 and x_scale.shape[1] == 1)):
        raise RuntimeError(
            f"x_scale must have shape [M] or [M, 1], got {list(x_scale.shape)}"
        )
    if (
        w13_scale.dtype != torch.float32
        or w13_scale.dim() != 2
        or not w13_scale.is_contiguous()
    ):
        raise RuntimeError("w13_scale must be a contiguous 2-D float32 tensor")
    if (
        w2_scale.dtype != torch.float32
        or w2_scale.dim() != 2
        or not w2_scale.is_contiguous()
    ):
        raise RuntimeError("w2_scale must be a contiguous 2-D float32 tensor")
    if (
        group_list.dtype not in (torch.int32, torch.int64)
        or group_list.dim() != 1
        or not group_list.is_contiguous()
    ):
        raise RuntimeError("group_list must be a contiguous 1-D int32 or int64 tensor")
    if group_list_type not in (0, 1):
        raise RuntimeError(
            f"group_list_type must be 0 (cumsum) or 1 (count), got {group_list_type}"
        )
    if full_row_min_tiles < 0:
        raise RuntimeError(
            f"full_row_min_tiles must be non-negative, got {full_row_min_tiles}"
        )
    if block_dim < 0:
        raise RuntimeError(f"block_dim must be non-negative, got {block_dim}")

    total_m, k13 = x.shape
    num_experts = group_list.shape[0]
    n13 = w13_scale.shape[1]
    k2 = n13 // 2
    n2 = w2_scale.shape[1]

    if x_scale.numel() != total_m:
        raise RuntimeError(
            f"x_scale numel ({x_scale.numel()}) must match x.size(0) ({total_m})"
        )
    if num_experts < 1 or num_experts > 1024:
        raise RuntimeError(f"num_experts must be in [1, 1024], got {num_experts}")
    if w13_scale.shape[0] != num_experts or w2_scale.shape[0] != num_experts:
        raise RuntimeError(
            f"w13_scale and w2_scale dim0 must match group_list length ({num_experts})"
        )
    if (n13 % 2) != 0 or k2 not in _SUPPORTED_K2_DIMS:
        raise RuntimeError(
            "moe_intermediate_size (w13_scale.size(1) / 2) must be one of "
            f"{{128, 160, 256, 320, 512, 640, 768, 1024}}, got {k2}"
        )
    if k13 < 64 or k13 > 7168 or (k13 % 64) != 0:
        raise RuntimeError(
            f"input hidden dimension K must be a multiple of 64 in [64, 7168], got {k13}"
        )
    if n2 < 512 or n2 > 7168 or (n2 % 512) != 0:
        raise RuntimeError(
            f"output hidden dimension N2 must be a multiple of 512 in [512, 7168], got {n2}"
        )
    if total_m > 65535:
        raise RuntimeError(f"total_m must be in [0, 65535], got {total_m}")

    w13_nd = _unpack_weight_to_ekn(w13_weight, num_experts, k13, n13, "w13_weight")
    w2_nd = _unpack_weight_to_ekn(w2_weight, num_experts, k2, n2, "w2_weight")

    if total_m == 0:
        return torch.empty((0, n2), dtype=torch.bfloat16, device=x.device)

    if (num_experts + (total_m + 15) // 16) > _MAX_ACTIVE_TILES:
        raise RuntimeError(
            f"num_experts + ceil(total_m / 16) exceeds active tile table capacity ({_MAX_ACTIVE_TILES})"
        )

    if x.device.type == "npu" and block_dim > 0:
        props = torch.npu.get_device_properties(x.device.index)
        max_aic = getattr(props, "cube_core_num", 0) or getattr(
            props, "multi_processor_count", 0
        )
        if max_aic > 0 and block_dim > max_aic:
            raise RuntimeError(
                f"block_dim must not exceed the available AIC core count {max_aic}, got {block_dim}"
            )

    xs_1d = x_scale.reshape(total_m)
    gl_cpu = group_list.to(torch.int64).cpu().tolist()
    out = torch.zeros((total_m, n2), dtype=torch.bfloat16, device=x.device)

    running_row = 0
    prev_cs = 0
    for exp_id, raw in enumerate(gl_cpu):
        if group_list_type == 0:
            raw_cnt = raw - prev_cs
            prev_cs = raw
        else:
            raw_cnt = raw
        cnt = min(max(int(raw_cnt), 0), total_m - running_row)
        if cnt <= 0:
            continue

        row_end = running_row + cnt
        x_e = x[running_row:row_end]
        xs_e = xs_1d[running_row:row_end].unsqueeze(1)

        mm1_i32 = _exact_int8_matmul_i32(x_e, w13_nd[exp_id])
        deq13 = mm1_i32.to(torch.float32) * w13_scale[exp_id].unsqueeze(0) * xs_e
        gate = deq13[:, :k2]
        up = deq13[:, k2:]
        act = (gate * torch.sigmoid(gate)) * up

        max_abs = act.abs().amax(dim=-1, keepdim=True)
        q_scale = max_abs / 127.0
        inv_scale = torch.where(q_scale > 0.0, 1.0 / q_scale, torch.zeros_like(q_scale))
        inter_i8 = (
            torch.round(act * inv_scale)
            .to(torch.float16)
            .round()
            .clamp(-128, 127)
            .to(torch.int8)
        )

        mm2_i32 = _exact_int8_matmul_i32(inter_i8, w2_nd[exp_id])
        deq2 = mm2_i32.to(torch.float32) * w2_scale[exp_id].unsqueeze(0) * q_scale
        out[running_row:row_end] = deq2.to(torch.bfloat16)
        running_row = row_end

    return out
