"""TileLang-Ascend fused Engram gate forward with RMSNorm and signed-sqrt sigmoid."""

from functools import lru_cache

import tilelang
import torch
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S

from ...utils.device_utils import device_index_of, get_npu_core_counts

_VEC_SIZE = 64
_NUM_ACCS = 2
_UB_BYTES = 248 * 1024


@T.macro
def load_f32(src: T.Ref, mask):
    """Load 64 contiguous elements as FP32."""
    if src.dtype == T.bfloat16:
        return S.vcvt(S.vld(src, dist="UNPK_B16"), T.float32, mask, part=0)
    return S.vld(src)


def _select_heads_and_stages(
    hidden_size: int,
    x_elem_bytes: int,
    wv_elem_bytes: int,
    save_for_backward: bool,
    has_value_norm: bool,
) -> tuple[int, int] | None:
    stats_bytes = 32 * (4 + has_value_norm) if save_for_backward else 32
    wv_bytes = hidden_size * wv_elem_bytes if has_value_norm else 0
    v_bytes = hidden_size * 2
    for heads_per_task in (2, 1):
        weight_bytes = heads_per_task * hidden_size * 4 + wv_bytes
        x_bytes = heads_per_task * hidden_size * x_elem_bytes
        k_bytes = heads_per_task * hidden_size * 2
        stage_bytes = x_bytes + k_bytes + v_bytes + stats_bytes
        num_stages = min(3, (_UB_BYTES - weight_bytes) // stage_bytes)
        if num_stages >= 2:
            return heads_per_task, num_stages
    return None


def _choose_heads_per_task(
    hidden_size: int,
    x_dtype: T.dtype,
    wv_dtype: T.dtype,
    save_for_backward: bool,
    has_value_norm: bool,
) -> tuple[int, int]:
    selected = _select_heads_and_stages(
        hidden_size,
        x_dtype.bytes,
        wv_dtype.bytes,
        save_for_backward,
        has_value_norm,
    )
    if selected is None:
        raise ValueError(
            "engram_gate_fwd TileLang kernel cannot fit in UB for the requested shape"
        )
    return selected


def can_run_engram_gate_fwd(
    hidden_states: torch.Tensor,
    kv: torch.Tensor,
    weight_xk_fused: torch.Tensor,
    weight_value: torch.Tensor | None,
    image_token_mask: torch.Tensor | None,
    save_for_backward: bool,
    inplace: bool,
) -> bool:
    """Metadata-only check for the TileLang inference/training kernel."""
    if not all(
        isinstance(t, torch.Tensor) for t in (hidden_states, kv, weight_xk_fused)
    ):
        return False
    if weight_value is not None and not isinstance(weight_value, torch.Tensor):
        return False
    if image_token_mask is not None and not isinstance(image_token_mask, torch.Tensor):
        return False
    if hidden_states.device.type != "npu":
        return False
    if (
        kv.device != hidden_states.device
        or weight_xk_fused.device != hidden_states.device
    ):
        return False
    if weight_value is not None and weight_value.device != hidden_states.device:
        return False
    if image_token_mask is not None and image_token_mask.device != hidden_states.device:
        return False
    if hidden_states.dtype not in (torch.bfloat16, torch.float32):
        return False
    if kv.dtype != torch.bfloat16:
        return False
    if weight_xk_fused.dtype != torch.float32:
        return False
    if weight_value is not None and weight_value.dtype not in (
        torch.bfloat16,
        torch.float32,
    ):
        return False
    if not (
        hidden_states.is_contiguous()
        and kv.is_contiguous()
        and weight_xk_fused.is_contiguous()
    ):
        return False
    if weight_value is not None and not weight_value.is_contiguous():
        return False
    if image_token_mask is not None and (
        image_token_mask.dtype != torch.bool or not image_token_mask.is_contiguous()
    ):
        return False
    if hidden_states.ndim != 3 or kv.ndim != 3:
        return False
    tokens, hc_mult, hidden_size = hidden_states.shape
    if hc_mult != 4 or hidden_size <= 0 or hidden_size % 128 != 0:
        return False
    if kv.shape != (tokens, hc_mult + 1, hidden_size):
        return False
    if weight_xk_fused.shape != (hc_mult, hidden_size):
        return False
    if weight_value is not None and weight_value.shape != (hidden_size,):
        return False
    if image_token_mask is not None and image_token_mask.shape != (tokens,):
        return False
    if save_for_backward and inplace:
        return False
    x_elem_bytes = 4 if hidden_states.dtype == torch.float32 else 2
    wv_elem_bytes = (
        4 if weight_value is not None and weight_value.dtype == torch.float32 else 2
    )
    selected = _select_heads_and_stages(
        hidden_size,
        x_elem_bytes,
        wv_elem_bytes,
        save_for_backward,
        weight_value is not None,
    )
    if selected is None:
        return False
    heads_per_task, _ = selected
    num_head_groups = hc_mult // heads_per_task
    try:
        _, num_vec_cores = get_npu_core_counts(device_index_of(hidden_states))
    except Exception:
        return False
    if num_vec_cores <= 0 or num_vec_cores % num_head_groups != 0:
        return False
    return True


@lru_cache(maxsize=None)
def _compile_engram_gate_fwd(
    hidden_size: int,
    eps: float,
    scalar: float,
    clamp_value: float,
    hc_mult: int,
    save_for_backward: bool,
    has_image_token_mask: bool,
    has_value_norm: bool,
    x_dtype: T.dtype,
    wv_dtype: T.dtype,
    inplace: bool,
    num_vec_cores: int,
):
    heads_per_task, num_stages = _choose_heads_per_task(
        hidden_size,
        x_dtype,
        wv_dtype,
        save_for_backward,
        has_value_norm,
    )
    num_head_groups = hc_mult // heads_per_task
    if num_vec_cores <= 0 or num_vec_cores % num_head_groups != 0:
        raise ValueError(
            "engram_gate_fwd TileLang requires positive num_vec_cores divisible by "
            f"{num_head_groups}, got {num_vec_cores}"
        )
    num_tokens = T.dynamic("num_tokens")
    num_chunks = hidden_size // _VEC_SIZE

    @T.prim_func
    def engram_gate_fwd_kernel_asc(
        hidden_states: T.Tensor((num_tokens, hc_mult, hidden_size), x_dtype),
        kv: T.Tensor((num_tokens, hc_mult + 1, hidden_size), T.bfloat16),
        weight_xk_fused: T.Tensor((hc_mult, hidden_size), T.float32),
        weight_value: T.Tensor((hidden_size,), wv_dtype),
        image_token_mask: T.Tensor((num_tokens,), T.bool),
        output: T.Tensor((num_tokens, hc_mult, hidden_size), x_dtype),
        dot_out: T.Tensor((num_tokens, hc_mult), T.float32),
        gate_score: T.Tensor((num_tokens, hc_mult), T.float32),
        rstd_x: T.Tensor((num_tokens, hc_mult), T.float32),
        rstd_kv: T.Tensor((num_tokens, hc_mult + has_value_norm), T.float32),
    ):
        output_target = hidden_states if inplace else output
        with T.Kernel(num_vec_cores) as core_id:
            head_group = core_id % num_head_groups
            head_base = head_group * heads_per_task
            weight_ub = T.alloc_shared((heads_per_task, hidden_size), T.float32)
            if has_value_norm:
                wv_ub = T.alloc_shared((hidden_size,), wv_dtype)
            x_ub = T.alloc_shared((heads_per_task, hidden_size), x_dtype)
            k_ub = T.alloc_shared((heads_per_task, hidden_size), T.bfloat16)
            v_ub = T.alloc_shared((hidden_size,), T.bfloat16)
            gate_ub = T.alloc_shared((8,), T.float32)
            buffer_versions = {
                x_ub: num_stages,
                k_ub: num_stages,
                v_ub: num_stages,
                gate_ub: num_stages,
            }
            if save_for_backward:
                dot_ub = T.alloc_shared((8,), T.float32)
                rstd_x_ub = T.alloc_shared((8,), T.float32)
                rstd_k_ub = T.alloc_shared((8,), T.float32)
                buffer_versions.update(
                    {
                        dot_ub: num_stages,
                        rstd_x_ub: num_stages,
                        rstd_k_ub: num_stages,
                    }
                )
                if has_value_norm:
                    rstd_v_ub = T.alloc_shared((8,), T.float32)
                    buffer_versions.update({rstd_v_ub: num_stages})
            T.annotate_buffer_versions(buffer_versions)
            T.copy(
                weight_xk_fused[head_base : head_base + heads_per_task, :],
                weight_ub,
            )
            if has_value_norm:
                T.copy(weight_value, wv_ub)
            for token_id, task_head_group in T.Persistent(
                [num_tokens, num_head_groups],
                num_vec_cores,
                core_id,
                group_size=num_head_groups,
                num_stages=num_stages,
            ):
                task_head_base = task_head_group * heads_per_task
                T.copy(
                    hidden_states[
                        token_id,
                        task_head_base : task_head_base + heads_per_task,
                        :,
                    ],
                    x_ub,
                    l2_cache_ctrl="NOTALLOC_KEEP",
                )
                T.copy(
                    kv[
                        token_id,
                        task_head_base : task_head_base + heads_per_task,
                        :,
                    ],
                    k_ub,
                    l2_cache_ctrl="NOTALLOC_KEEP",
                )
                with T.SimdVF():
                    m32 = S.pset(32, "PAT_ALL")
                    one = S.vdup(1.0, T.float32, m32)
                    zero = S.vdup(0.0, T.float32, m32)
                    sqrsum_x_acc = S.alloc_local((_NUM_ACCS,), T.float32)
                    sqrsum_k_acc = S.alloc_local((_NUM_ACCS,), T.float32)
                    dot_acc = S.alloc_local((_NUM_ACCS,), T.float32)
                    eps_vec = S.vdup(eps, T.float32, m32)
                    inv_hidden_vec = S.vdup(1.0 / hidden_size, T.float32, m32)
                    for head_id in T.unroll(heads_per_task, explicit=True):
                        for acc_id in T.unroll(_NUM_ACCS, explicit=True):
                            sqrsum_x_acc[acc_id] = zero
                            sqrsum_k_acc[acc_id] = zero
                            dot_acc[acc_id] = zero
                        for chunk_group in T.serial(num_chunks // _NUM_ACCS):
                            for acc_id in T.unroll(_NUM_ACCS, explicit=True):
                                offset = (chunk_group * _NUM_ACCS + acc_id) * _VEC_SIZE
                                x_f32 = load_f32(x_ub[head_id, offset], m32)
                                k_f32 = load_f32(k_ub[head_id, offset], m32)
                                weight_f32 = S.vld(weight_ub[head_id, offset])
                                S.vmula(sqrsum_x_acc[acc_id], x_f32, x_f32, m32)
                                S.vmula(sqrsum_k_acc[acc_id], k_f32, k_f32, m32)
                                weighted_x = S.vmul(x_f32, weight_f32, m32)
                                S.vmula(dot_acc[acc_id], weighted_x, k_f32, m32)
                        sqrsum_x = S.vcadd(
                            S.vadd(sqrsum_x_acc[0], sqrsum_x_acc[1], m32), m32
                        )
                        sqrsum_k = S.vcadd(
                            S.vadd(sqrsum_k_acc[0], sqrsum_k_acc[1], m32), m32
                        )
                        raw_dot = S.vcadd(S.vadd(dot_acc[0], dot_acc[1], m32), m32)
                        mean_x = S.vadd(
                            S.vmul(sqrsum_x, inv_hidden_vec, m32), eps_vec, m32
                        )
                        mean_k = S.vadd(
                            S.vmul(sqrsum_k, inv_hidden_vec, m32), eps_vec, m32
                        )
                        rms_x = S.vsqrt(mean_x, m32)
                        rms_k = S.vsqrt(mean_k, m32)
                        rstd_x_f32 = S.vdiv(one, rms_x, m32)
                        rstd_k_f32 = S.vdiv(one, rms_k, m32)
                        normalized_dot = S.vmuls(
                            S.vmul(
                                S.vmul(raw_dot, rstd_x_f32, m32),
                                rstd_k_f32,
                                m32,
                            ),
                            scalar,
                            m32,
                        )
                        signed_root_abs = S.vsqrt(
                            S.vmaxs(S.vabs(normalized_dot, m32), clamp_value, m32),
                            m32,
                        )
                        signed_root = S.vsel(
                            signed_root_abs,
                            S.vneg(signed_root_abs, m32),
                            S.vcmps(normalized_dot, 0.0, m32, op="ge"),
                        )
                        gate = S.vdiv(
                            one,
                            S.vadd(S.vexpdif(zero, signed_root, m32), one, m32),
                            m32,
                        )
                        S.vsts(gate_ub[head_id], gate, m32, "ONEPT_B32")
                        if save_for_backward:
                            S.vsts(dot_ub[head_id], raw_dot, m32, "ONEPT_B32")
                            S.vsts(
                                rstd_x_ub[head_id],
                                rstd_x_f32,
                                m32,
                                "ONEPT_B32",
                            )
                            S.vsts(
                                rstd_k_ub[head_id],
                                rstd_k_f32,
                                m32,
                                "ONEPT_B32",
                            )
                T.copy(kv[token_id, hc_mult, :], v_ub)
                with T.SimdVF():
                    m32 = S.pset(32, "PAT_ALL")
                    if has_value_norm:
                        one = S.vdup(1.0, T.float32, m32)
                        zero = S.vdup(0.0, T.float32, m32)
                        sqrsum_v_acc = S.alloc_local((_NUM_ACCS,), T.float32)
                        for acc_id in T.unroll(_NUM_ACCS, explicit=True):
                            sqrsum_v_acc[acc_id] = zero
                        for chunk_group in T.serial(num_chunks // _NUM_ACCS):
                            for acc_id in T.unroll(_NUM_ACCS, explicit=True):
                                offset = (chunk_group * _NUM_ACCS + acc_id) * _VEC_SIZE
                                v_f32 = load_f32(v_ub[offset], m32)
                                S.vmula(sqrsum_v_acc[acc_id], v_f32, v_f32, m32)
                        sqrsum_v = S.vdupv(
                            S.vcadd(
                                S.vadd(sqrsum_v_acc[0], sqrsum_v_acc[1], m32),
                                m32,
                            ),
                            m32,
                        )
                        rms_v = S.vsqrt(
                            S.vadds(
                                S.vmuls(sqrsum_v, 1.0 / hidden_size, m32),
                                eps,
                                m32,
                            ),
                            m32,
                        )
                        rstd_v_f32 = S.vdiv(one, rms_v, m32)
                        if save_for_backward:
                            S.vsts(
                                rstd_v_ub[0],
                                rstd_v_f32,
                                m32,
                                "ONEPT_B32",
                            )
                    gates_f32 = S.alloc_local((heads_per_task,), T.float32)
                    for head_id in T.unroll(heads_per_task, explicit=True):
                        gates_f32[head_id] = S.vld(gate_ub[head_id], dist="BRC_B32")
                        if has_value_norm:
                            gates_f32[head_id] = S.vmul(
                                gates_f32[head_id], rstd_v_f32, m32
                            )
                    out_f32 = S.alloc_local((heads_per_task,), T.float32)
                    for chunk_id in T.serial(num_chunks):
                        offset = chunk_id * _VEC_SIZE
                        v_f32 = load_f32(v_ub[offset], m32)
                        if has_value_norm:
                            wv_f32 = load_f32(wv_ub[offset], m32)
                        for head_id in T.unroll(heads_per_task, explicit=True):
                            out_f32[head_id] = load_f32(x_ub[head_id, offset], m32)
                        for head_id in T.unroll(heads_per_task, explicit=True):
                            if has_value_norm:
                                S.vmula(
                                    out_f32[head_id],
                                    S.vmul(gates_f32[head_id], wv_f32, m32),
                                    v_f32,
                                    m32,
                                )
                            else:
                                S.vmula(
                                    out_f32[head_id],
                                    v_f32,
                                    gates_f32[head_id],
                                    m32,
                                )
                        for head_id in T.unroll(heads_per_task, explicit=True):
                            if x_dtype == T.bfloat16:
                                S.vsts(
                                    x_ub[head_id, offset],
                                    S.vcvt(out_f32[head_id], T.bfloat16, m32),
                                    m32,
                                    "PK_B32",
                                )
                            else:
                                S.vsts(
                                    x_ub[head_id, offset],
                                    out_f32[head_id],
                                    m32,
                                    "NORM_B32",
                                )
                if has_image_token_mask:
                    if image_token_mask[token_id]:
                        if not inplace:
                            T.copy(
                                hidden_states[
                                    token_id,
                                    task_head_base : task_head_base + heads_per_task,
                                    :,
                                ],
                                x_ub,
                                l2_cache_ctrl="NOTALLOC_KEEP",
                            )
                            T.copy(
                                x_ub,
                                output_target[
                                    token_id,
                                    task_head_base : task_head_base + heads_per_task,
                                    :,
                                ],
                            )
                    else:
                        T.copy(
                            x_ub,
                            output_target[
                                token_id,
                                task_head_base : task_head_base + heads_per_task,
                                :,
                            ],
                        )
                else:
                    T.copy(
                        x_ub,
                        output_target[
                            token_id,
                            task_head_base : task_head_base + heads_per_task,
                            :,
                        ],
                    )
                if save_for_backward:
                    T.copy(
                        dot_ub[:heads_per_task],
                        dot_out[
                            token_id,
                            task_head_base : task_head_base + heads_per_task,
                        ],
                    )
                    T.copy(
                        gate_ub[:heads_per_task],
                        gate_score[
                            token_id,
                            task_head_base : task_head_base + heads_per_task,
                        ],
                    )
                    T.copy(
                        rstd_x_ub[:heads_per_task],
                        rstd_x[
                            token_id,
                            task_head_base : task_head_base + heads_per_task,
                        ],
                    )
                    T.copy(
                        rstd_k_ub[:heads_per_task],
                        rstd_kv[
                            token_id,
                            task_head_base : task_head_base + heads_per_task,
                        ],
                    )
                    if has_value_norm and task_head_group == 0:
                        T.copy(
                            rstd_v_ub[:1],
                            rstd_kv[token_id, hc_mult : hc_mult + 1],
                        )

    return tilelang.compile(engram_gate_fwd_kernel_asc, target="ascend")


def engram_gate_fwd(
    hidden_states: torch.Tensor,
    kv: torch.Tensor,
    weight_xk_fused: torch.Tensor,
    weight_value: torch.Tensor | None,
    eps: float,
    clamp_value: float,
    save_for_backward: bool = True,
    image_token_mask: torch.Tensor | None = None,
    inplace: bool = False,
):
    """Run the Ascend 950 TileLang Engram gate forward."""
    if not can_run_engram_gate_fwd(
        hidden_states,
        kv,
        weight_xk_fused,
        weight_value,
        image_token_mask,
        save_for_backward,
        inplace,
    ):
        raise ValueError(
            "engram_gate_fwd TileLang requires NPU tensors with contiguous "
            "BF16/FP32 hidden_states [T, 4, D], BF16 kv [T, 5, D], FP32 "
            "weight_xk_fused [4, D], D divisible by 128, and not both "
            "save_for_backward and inplace"
        )
    num_tokens, hc_mult, hidden_size = hidden_states.shape
    output = hidden_states if inplace else torch.empty_like(hidden_states)
    if save_for_backward:
        dot = torch.empty(
            (num_tokens, hc_mult), dtype=torch.float32, device=hidden_states.device
        )
        gate_score = torch.empty_like(dot)
        rstd_x = torch.empty_like(dot)
        rstd_kv = torch.empty(
            (num_tokens, hc_mult + (weight_value is not None)),
            dtype=torch.float32,
            device=hidden_states.device,
        )
    else:
        dot = gate_score = rstd_x = rstd_kv = None
    if num_tokens == 0:
        return output, dot, gate_score, rstd_x, rstd_kv
    _, num_vec_cores = get_npu_core_counts(device_index_of(hidden_states))
    kernel = _compile_engram_gate_fwd(
        hidden_size,
        float(eps),
        hidden_size**-0.5,
        float(clamp_value),
        hc_mult,
        save_for_backward,
        image_token_mask is not None,
        weight_value is not None,
        T.dtype(hidden_states.dtype),
        T.dtype(weight_value.dtype) if weight_value is not None else T.bfloat16,
        inplace,
        num_vec_cores,
    )
    kernel(
        hidden_states,
        kv,
        weight_xk_fused,
        weight_value,
        image_token_mask,
        output,
        dot,
        gate_score,
        rstd_x,
        rstd_kv,
    )
    return output, dot, gate_score, rstd_x, rstd_kv
