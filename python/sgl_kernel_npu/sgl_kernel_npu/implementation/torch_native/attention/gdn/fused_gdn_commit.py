"""Independent FP32 PyTorch reference for all-layer in-place GDN SSM state commit."""

from typing import Optional

import torch


def fused_gdn_commit(
    ssm_states_all: torch.Tensor,
    rec_k_all: torch.Tensor,
    rec_v_all: torch.Tensor,
    rec_g_all: torch.Tensor,
    dst_slots: torch.Tensor,
    last_steps: torch.Tensor,
    track_slots: Optional[torch.Tensor] = None,
    track_steps: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Independent FP32 PyTorch reference for all-layer in-place SSM commit."""
    num_layers, num_slots, nv, _, _ = ssm_states_all.shape
    nk = rec_k_all.shape[3]
    k_ver = rec_k_all.shape[2]
    gqa = nv // nk
    bs = dst_slots.shape[0]
    if bs == 0:
        return ssm_states_all

    has_track = track_slots is not None and track_steps is not None
    dst_list = dst_slots.to(torch.int64).tolist()
    last_list = last_steps.to(torch.int64).tolist()
    trk_slot_list = track_slots.to(torch.int64).tolist() if has_track else None
    trk_step_list = track_steps.to(torch.int64).tolist() if has_track else None

    def _compute_committed(h0_f, k_f, v_f, g_f, step_idx):
        g_end = g_f[step_idx]
        steps = torch.arange(step_idx + 1, device=h0_f.device)
        dec = torch.exp(g_end.unsqueeze(0) - g_f[steps])
        v_dec = v_f[steps] * dec.unsqueeze(-1)
        k_sub = k_f[steps]
        upd = torch.einsum("thv,thk->hvk", v_dec, k_sub)
        return h0_f * torch.exp(g_end)[:, None, None] + upd

    for i_l in range(num_layers):
        for i_b in range(bs):
            dst = dst_list[i_b]
            last = last_list[i_b]
            if dst < 0 or dst >= num_slots or last < 0 or last >= k_ver:
                continue
            h0_f = ssm_states_all[i_l, dst].float().clone()
            k_f = rec_k_all[i_l, i_b].float().repeat_interleave(gqa, dim=1)
            v_f = rec_v_all[i_l, i_b].float()
            g_f = rec_g_all[i_l, i_b].float()

            if has_track:
                tslot = trk_slot_list[i_b]
                tstep = trk_step_list[i_b]
                if 0 <= tslot < num_slots and 0 <= tstep < k_ver:
                    h_trk = _compute_committed(h0_f, k_f, v_f, g_f, tstep)
                    ssm_states_all[i_l, tslot].copy_(h_trk.to(ssm_states_all.dtype))

            h_new = _compute_committed(h0_f, k_f, v_f, g_f, last)
            ssm_states_all[i_l, dst].copy_(h_new.to(ssm_states_all.dtype))

    return ssm_states_all
