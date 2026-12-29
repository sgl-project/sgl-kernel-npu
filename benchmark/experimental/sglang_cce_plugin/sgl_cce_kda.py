"""SGLang 1.0.1 general plugin. Only dense KDA decode is intercepted."""

import os
from contextvars import ContextVar

_active = ContextVar("sglang_cce_kda", default=None)


def _model(original, model, *args, **kwargs):
    # Kimi uses keyword-only forward_pre_o_proj. GLM passes forward_batch
    # positionally or by keyword. Preserve the model's normal fallback.
    batch = kwargs.get("forward_batch")
    if batch is None and len(args) > 1:
        batch = args[1]
    norm = model.o_norm
    if (batch is None or not batch.forward_mode.is_decode()
            or norm.activation != "sigmoid" or norm.weight is None
            or norm.weight.device.type != "npu" or norm.weight.numel() != 128):
        return original(model, *args, **kwargs)
    kimi = hasattr(model, "_kda_fused_decode_ready")
    flag = "_kda_fused_decode_ready" if kimi else "_kda_fused_decode_max_tokens"
    if not hasattr(model, flag):
        return original(model, *args, **kwargs)
    previous = getattr(model, flag)
    token = _active.set((model.attn, norm))
    try:
        # Offer the gate to the backend. Both model classes retain their own
        # norm when the backend declines the handoff.
        setattr(model, flag, True if kimi else float("inf"))
        return original(model, *args, **kwargs)
    finally:
        setattr(model, flag, previous)
        _active.reset(token)


def _decode(original, backend, layer, forward_batch, mixed_qkv, a, b, **kwargs):
    active = _active.get()
    if active is not None and active[0] is layer:
        import torch
        from sgl_kernel_npu.operators.attention.kda.sglang_kda import try_sglang_kda

        norm = active[1]
        if (hasattr(torch.ops.cce, "fused_kda") and layer.activation == "silu"
                and layer.A_log is not None and layer.dt_bias is not None
                and layer.conv_weights is not None and isinstance(layer.conv_weights, torch.Tensor)):
            out = try_sglang_kda(
                backend, layer, forward_batch, mixed_qkv, a, b,
                norm_weight=norm.weight, rms_eps=norm.eps, l2_eps=1e-6,
            )
            if out is not None:
                return out
    return original(backend, layer, forward_batch, mixed_qkv, a, b, **kwargs)


def register():
    if os.environ.get("SGL_CCE_KDA_DECODE") != "1":
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    for target in (
        "sglang.srt.models.kimi_k3.KimiK3DeltaAttention.forward_pre_o_proj",
        "sglang.srt.models.glm5_next.Glm5NextLinearAttention.forward",
    ):
        HookRegistry.register(target, _model, HookType.AROUND)
    HookRegistry.register(
        "sglang.srt.hardware_backend.npu.attention.ascend_kda_backend.AscendKDAAttnBackend.forward_decode",
        _decode, HookType.AROUND,
    )
