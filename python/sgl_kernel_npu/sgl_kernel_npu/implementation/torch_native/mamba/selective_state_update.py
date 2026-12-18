"""Torch-native selective state update (FP32 oracle).

The recurrent update runs in FP32. Slot indices must be valid except for the
padding slot, which does not write to the persistent or intermediate pool.

All tensors are 4-D normalized by the public operator before reaching this
implementation.
"""

import torch


def _softplus(dt):
    return torch.nn.functional.softplus(dt)


def selective_state_update(
    state,
    x,
    dt,
    A,
    B,
    C,
    D=None,
    z=None,
    dt_bias=None,
    dt_softplus=False,
    state_batch_indices=None,
    pad_slot_id=-1,
    out=None,
    disable_state_update=False,
    intermediate_states_buffer=None,
    cache_steps=None,
    retrieve_parent_token=None,
    intermediate_state_indices=None,
):
    _, nheads, dim, dstate = state.shape
    batch, T, _, _ = x.shape
    ngroups = B.shape[2]
    device = state.device

    has_slots = state_batch_indices is not None
    if has_slots:
        slots = state_batch_indices.to(device=device, dtype=torch.long)
    else:
        slots = torch.arange(batch, device=device)
    valid_state_slot = (
        slots != pad_slot_id if has_slots else torch.ones_like(slots, dtype=torch.bool)
    )

    # The explicit intermediate slot map takes precedence over the state map.
    if intermediate_states_buffer is not None:
        if intermediate_state_indices is not None:
            cache_rows = intermediate_state_indices.to(device=device, dtype=torch.long)
        else:
            cache_rows = slots
        valid_cache_row = valid_state_slot

    # Gather the working state; pad rows start from zeros like the kernel's
    # masked load with other=0.0.
    has_active_rows = not has_slots or bool(valid_state_slot.any())
    if not has_slots:
        working = state[:batch].to(torch.float32).clone()
    elif not has_active_rows:
        working = state.new_zeros((batch, nheads, dim, dstate), dtype=torch.float32)
    else:
        gather_rows = torch.where(valid_state_slot, slots, 0)
        working = state[gather_rows].to(torch.float32)
        working = torch.where(valid_state_slot[:, None, None, None], working, 0.0)

    A_f = A.to(torch.float32)
    D_f = D.to(torch.float32) if D is not None else None
    dt_bias_f = dt_bias.to(torch.float32) if dt_bias is not None else None

    x_f = x.to(torch.float32)
    dt_f = dt.to(torch.float32)
    z_f = z.to(torch.float32) if z is not None else None

    ratio = nheads // ngroups
    for step in range(T):
        x_t = x_f[:, step]
        dt_t = dt_f[:, step]
        if dt_bias_f is not None:
            dt_t = dt_t + dt_bias_f
        if dt_softplus:
            dt_t = _softplus(dt_t)

        B_t = B[:, step].to(torch.float32)
        C_t = C[:, step].to(torch.float32)
        # Broadcast B/C from ngroups to nheads like the kernel's
        # pid_h // nheads_ngroups_ratio grouping.
        B_h = B_t.repeat_interleave(ratio, dim=1)
        C_h = C_t.repeat_interleave(ratio, dim=1)

        dt_expanded = dt_t.unsqueeze(-1)
        dA = torch.exp(A_f * dt_expanded)
        dB = B_h.unsqueeze(-2) * dt_expanded
        working = working * dA + dB * x_t.unsqueeze(-1)

        if (
            intermediate_states_buffer is not None
            and has_slots
            and has_active_rows
        ):
            snapshot = working[valid_cache_row].to(intermediate_states_buffer.dtype)
            intermediate_states_buffer[cache_rows[valid_cache_row], step] = snapshot

        out_t = (working * C_h[:, :, None, :]).sum(dim=-1)
        if D_f is not None:
            out_t = out_t + x_t * D_f
        if z_f is not None:
            z_t = z_f[:, step]
            out_t = out_t * (z_t * torch.sigmoid(z_t))
        out[:, step] = out_t.to(out.dtype)

    if not disable_state_update and has_active_rows:
        final = working.to(state.dtype)
        if has_slots:
            state[slots[valid_state_slot]] = final[valid_state_slot]
        else:
            state[:batch].copy_(final)
