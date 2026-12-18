import torch
import triton
import triton.language as tl

from ..utils.triton_utils import get_device_properties
from .norm_utils import validate_split_qk_norm


@triton.jit(do_not_specialize=["B"])
def fused_split_qk_norm_kernel(
    fused_ptr,  # [B, total_hidden]
    q_lora_ptr,  # [B, q_lora]
    k_nope_ptr,  # [B, kv_lora]
    k_pe_ptr,  # [B, qk_rope]
    q_rms_w_ptr,
    q_rms_b_ptr,
    k_rms_w_ptr,
    k_rms_b_ptr,
    B,
    total_hidden: tl.constexpr,
    q_lora_rank: tl.constexpr,
    kv_lora_rank: tl.constexpr,
    qk_rope_dim: tl.constexpr,
    eps: tl.constexpr,
    Q_HAS_BIAS: tl.constexpr,
    K_HAS_BIAS: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)

    q_offs = tl.arange(0, q_lora_rank)
    q_mask = q_offs < q_lora_rank
    qw = tl.load(q_rms_w_ptr + q_offs, mask=q_mask)
    if Q_HAS_BIAS:
        qb = tl.load(q_rms_b_ptr + q_offs, mask=q_mask)

    k_offs = tl.arange(0, kv_lora_rank)
    k_mask = k_offs < kv_lora_rank
    kw = tl.load(k_rms_w_ptr + k_offs, mask=k_mask)
    if K_HAS_BIAS:
        kb = tl.load(k_rms_b_ptr + k_offs, mask=k_mask)

    pe_offs = tl.arange(0, qk_rope_dim)
    pe_mask = pe_offs < qk_rope_dim

    for row in tl.range(pid, B, num_programs):
        row64 = row.to(tl.int64)
        base = row64 * total_hidden

        # =====================================================
        # Q LORA  (RMSNorm)
        # =====================================================
        q = tl.load(
            fused_ptr + base + q_offs,
            mask=q_mask,
            other=0.0,
        ).to(tl.float32)

        q_var = tl.sum(q * q, axis=0) / q_lora_rank
        q_rstd = tl.rsqrt(q_var + eps)
        q = q * q_rstd * qw

        if Q_HAS_BIAS:
            q += qb

        tl.store(q_lora_ptr + row64 * q_lora_rank + q_offs, q, mask=q_mask)

        # =====================================================
        # K NOPE  (RMSNorm)
        # =====================================================
        k_base = base + q_lora_rank
        k = tl.load(
            fused_ptr + k_base + k_offs,
            mask=k_mask,
            other=0.0,
        ).to(tl.float32)

        k_var = tl.sum(k * k, axis=0) / kv_lora_rank
        k_rstd = tl.rsqrt(k_var + eps)
        k = k * k_rstd * kw

        if K_HAS_BIAS:
            k += kb

        tl.store(k_nope_ptr + row64 * kv_lora_rank + k_offs, k, mask=k_mask)

        # =====================================================
        # K PE  (no norm, direct copy)
        # =====================================================
        pe_base = k_base + kv_lora_rank
        k_pe = tl.load(
            fused_ptr + pe_base + pe_offs,
            mask=pe_mask,
        )

        tl.store(
            k_pe_ptr + row64 * qk_rope_dim + pe_offs,
            k_pe,
            mask=pe_mask,
        )


def fused_split_qk_norm(
    fused_qkv_a_proj_out,
    q_a_layernorm,
    kv_a_layernorm,
    q_lora_rank,
    kv_lora_rank,
    qk_rope_dim,
    eps=1e-6,
):
    validate_split_qk_norm(
        fused_qkv_a_proj_out,
        q_a_layernorm,
        kv_a_layernorm,
        q_lora_rank,
        kv_lora_rank,
        qk_rope_dim,
        eps,
    )
    assert fused_qkv_a_proj_out.device.type == "npu", "Triton requires NPU input"
    assert q_lora_rank > 0, f"q_lora_rank should be positive, got {q_lora_rank}"
    assert kv_lora_rank > 0, f"kv_lora_rank should be positive, got {kv_lora_rank}"
    assert qk_rope_dim > 0, f"qk_rope_dim should be positive, got {qk_rope_dim}"
    B, total_hidden = fused_qkv_a_proj_out.shape
    device = fused_qkv_a_proj_out.device
    dtype = fused_qkv_a_proj_out.dtype

    q_lora = torch.empty((B, q_lora_rank), device=device, dtype=dtype)
    k_nope = torch.empty((B, kv_lora_rank), device=device, dtype=dtype)
    k_pe = torch.empty((B, qk_rope_dim), device=device, dtype=dtype)

    if B == 0:
        return q_lora, k_nope.unsqueeze(1), k_pe.unsqueeze(1)

    _, num_vectorcore = get_device_properties()
    grid = (min(B, num_vectorcore),)

    fused_split_qk_norm_kernel[grid](
        fused_qkv_a_proj_out,
        q_lora,
        k_nope,
        k_pe,
        q_a_layernorm.weight,
        q_a_layernorm.bias if hasattr(q_a_layernorm, "bias") else None,
        kv_a_layernorm.weight,
        kv_a_layernorm.bias if hasattr(kv_a_layernorm, "bias") else None,
        B,
        total_hidden,
        q_lora_rank,
        kv_lora_rank,
        qk_rope_dim,
        eps,
        hasattr(q_a_layernorm, "bias") and q_a_layernorm.bias is not None,
        hasattr(kv_a_layernorm, "bias") and kv_a_layernorm.bias is not None,
    )

    # Restore original shape by adding a sequence dimension
    k_nope = k_nope.unsqueeze(1)
    k_pe = k_pe.unsqueeze(1)

    return q_lora, k_nope, k_pe
