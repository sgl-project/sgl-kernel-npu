"""Opt-in dense KDA handoff for SGLang's AscendKDAAttnBackend.

Call before the backend runs causal_conv1d. None means use the original
backend. No hooks are installed. A KV scratch pool also requires commit_kda
instead of the original VK-only mover, for every layer sharing that pool.
"""

import torch

from .fused_kda import fused_kda


def try_sglang_kda(backend, layer, forward_batch, mixed_qkv, a, b, *,
                   norm_weight, rms_eps, l2_eps, accepted=None):
    """Consume an offered sigmoid RMSNorm gate, returning [1,T,H,128].

    accepted is an int32 [B] buffer of history offsets plus one. For the
    SGLang rollback convention prefill it with the draft width. Prepare
    weights and metadata outside graph capture. Use only for dense batches,
    no ReplaySSM, no deferred projections, and no tracking during verify.
    """
    mode = forward_batch.forward_mode
    verify = mode.is_target_verify()
    z = getattr(layer, "_k3_onorm_gate", None)
    if (z is None or getattr(layer, "_k3_onorm_consumed", False)
            or getattr(layer, "_k3_deferred_f_b", False)
            or layer.bias is not None or layer.head_k_dim != 128 or layer.head_v_dim != 128
            or mixed_qkv.ndim != 2 or mixed_qkv.dtype != torch.bfloat16
            or (not verify and not mode.is_decode())):
        return None
    cache = backend.state_layer_cache(layer.layer_id)
    if any(getattr(cache, "replayssm_" + suffix, None) is not None for suffix in ("d", "k", "g")):
        return None
    tokens, channels = mixed_qkv.shape
    width = channels // 3
    if (width % 128 or not width or channels != 3 * width
            or any(x.dtype != torch.bfloat16 for x in (a, b, z, norm_weight))
            or layer.A_log.dtype != torch.float32 or layer.dt_bias.dtype != torch.float32
            or layer.conv_weights.shape != (channels, 4)
            or norm_weight.numel() != 128 or z.shape != (tokens, width)
            or b.shape != (1, tokens, width // 128)):
        return None
    md = backend.forward_metadata
    steps = forward_batch.spec_info.draft_token_num if verify else 1
    batch = md.query_start_loc.shape[0] - 1
    hist = cache.conv[0]
    if (not 1 <= steps <= 8 or tokens != batch * steps or hist.shape[1] != steps + 2
            or md.mamba_cache_indices.numel() < batch or cache.temporal.shape[1:] !=
            (width // 128, 128, 128)):
        return None
    args = {}
    if verify:
        if (forward_batch.ragged_verify_layout is not None or accepted is None
                or cache.intermediate_ssm is None or a.shape not in
                ((1, tokens, width), (1, tokens, width // 128, 128))):
            return None
        a = a.squeeze(0).flatten(1)
        args.update(accepted=accepted, snapshots=cache.intermediate_ssm,
                    dest=backend.verify_intermediate_state_indices[:batch])
    elif a.shape != (tokens, width) or accepted is not None:
        return None
    indices = md.mamba_cache_indices[:batch]
    residual = getattr(cache, "kda_decode_residual", None)
    if getattr(cache, "kda_dither", False):
        args["dither"] = True
    if residual is not None:
        if verify or getattr(forward_batch, "mamba_track_indices", None) is not None:
            raise ValueError("residual cache only supports untracked decode")
        args["residual"] = residual
        if getattr(cache, "kda_narrow", None) is not None:
            args["narrow"] = cache.kda_narrow
    result = fused_kda(
        mixed_qkv, a, b.squeeze(0), z, backend._get_conv_weights_t(layer, mixed_qkv.dtype),
        layer.A_log, layer.dt_bias, norm_weight, hist, cache.temporal, indices,
        steps=steps, lower_bound=layer.lower_bound, l2_eps=l2_eps, rms_eps=rms_eps,
        impl="cce", **args,
    )
    if not verify:
        backend._track_mamba_state_decode(forward_batch, hist, cache.temporal, indices, layer.layer_id)
    layer._k3_onorm_consumed = True
    return result.unsqueeze(0)
