"""SGLang 1.0.1 Ascend KDA call contract with synthetic layer/cache objects."""

from types import SimpleNamespace as NS

import pytest
import torch

from sgl_kernel_npu.operators.attention.kda.sglang_kda import try_sglang_kda
from test_fused_kda import case, check

pytestmark = pytest.mark.skipif(
    not hasattr(torch.ops.cce, "fused_kda"), reason="requires arch35 cce_fused_kda"
)


@pytest.mark.parametrize("steps,kimi", [(1, True), (1, False), (4, True), (4, False)])
def test_handoff(steps, kimi):
    batch, heads = 4, 16 if kimi else 12
    kw, d = case(batch, heads, steps, True, True, -5.)
    verify = steps > 1
    if verify:
        kw["accepted"].fill_(steps)
        d["accepted"].fill_(steps)
        d["snapshots"] = d["snapshots"].transpose(-1, -2)
    cache = NS(conv=[d["conv_state"]], temporal=d["state"], intermediate_ssm=d.get("snapshots"))
    layer = NS(layer_id=1, head_k_dim=128, head_v_dim=128, bias=None, lower_bound=-5.,
               conv_weights=d["conv_weight"].T.float(), A_log=d["A_log"].view(1, 1, heads, 1),
               dt_bias=d["dt_bias"], _k3_onorm_gate=d["z"], _k3_onorm_consumed=False)
    mode = NS(is_decode=lambda: not verify, is_target_verify=lambda: verify)
    fb = NS(forward_mode=mode, spec_info=NS(draft_token_num=steps), ragged_verify_layout=None)
    md = NS(query_start_loc=torch.arange(batch + 1) * steps, mamba_cache_indices=d["indices"])
    tracks = []
    backend = NS(forward_metadata=md, state_layer_cache=lambda _: cache,
                 _get_conv_weights_t=lambda l, dt: l.conv_weights.T.contiguous().to(dt),
                 verify_intermediate_state_indices=d.get("dest"),
                 _track_mamba_state_decode=lambda *args: tracks.append(args))
    a = d["a"]
    if verify:
        a = a.unsqueeze(0)
        if kimi:
            a = a.unflatten(-1, (heads, 128))

    def run():
        return try_sglang_kda(backend, layer, fb, d["qkv"], a, d["beta"].unsqueeze(0),
                              norm_weight=d["norm_weight"], l2_eps=d["l2_eps"],
                              rms_eps=1e-5, accepted=d.get("accepted"))

    cache.replayssm_g = d["a"]
    assert run() is None and not layer._k3_onorm_consumed
    cache.replayssm_g = None
    if verify:
        fb.ragged_verify_layout = object()
        assert run() is None and not layer._k3_onorm_consumed
        fb.ragged_verify_layout = None
    out = run()
    assert out.shape == (1, batch * steps, heads, 128)
    assert layer._k3_onorm_consumed and run() is None
    assert len(tracks) == int(not verify)
    check(kw, d, out[0])
