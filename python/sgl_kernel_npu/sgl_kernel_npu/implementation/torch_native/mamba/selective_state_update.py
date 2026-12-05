"""Torch-native selective state update (FP32 oracle).

Matches the deterministic FP32 update order of the SGLang Triton kernel
(SGLang d52beb86d73a). The public slot-pool contract also
bounds-checks persistent and intermediate slot indices.

* ``state`` is a persistent pool indexed by ``state_batch_indices``; rows with
  a padding or out-of-range slot read a zero state, still produce an output row,
  and never write the persistent state or the intermediate pool.
* The recurrent update runs in FP32 regardless of the input/state dtypes;
  outputs and state snapshots are cast back to the destination dtypes.
* With ``intermediate_states_buffer`` the post-step state of every non-pad row
  is written to ``[cache_idx, step]`` of a pool laid out as
  ``[slots, cache_steps, nheads, dim, dstate]``. ``cache_idx`` comes from
  ``intermediate_state_indices`` when provided, else from the slot map, else
  from the batch row; the pool is only written when the persistent state
  itself is slot-indexed, matching the baseline kernel.
* ``retrieve_parent_token`` reloads the parent-step snapshot before each
  non-root step of an EAGLE tree draft; linear drafts leave it ``None``.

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
    state_slots, nheads, dim, dstate = state.shape
    batch, T, _, _ = x.shape
    ngroups = B.shape[2]
    device = state.device

    has_slots = state_batch_indices is not None
    if has_slots:
        slots = state_batch_indices.to(device=device, dtype=torch.long)
    else:
        slots = torch.arange(batch, device=device)
    valid_state_slot = (slots >= 0) & (slots < state_slots)
    if has_slots:
        valid_state_slot &= slots != pad_slot_id

    # The explicit intermediate slot map takes precedence over the state map.
    if intermediate_states_buffer is not None:
        if intermediate_state_indices is not None:
            cache_rows = intermediate_state_indices.to(device=device, dtype=torch.long)
        else:
            cache_rows = slots
        valid_cache_row = (
            valid_state_slot
            & (cache_rows >= 0)
            & (cache_rows < intermediate_states_buffer.shape[0])
        )

    # Gather the working state; pad rows start from zeros like the kernel's
    # masked load with other=0.0.
    if not has_slots:
        working = state[:batch].to(torch.float32).clone()
    elif state_slots == 0:
        working = torch.zeros(
            (batch, nheads, dim, dstate), device=device, dtype=torch.float32
        )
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

    if retrieve_parent_token is not None:
        parent = retrieve_parent_token.to(device=device, dtype=torch.long)
        steps = torch.arange(T, device=device)[1:]
        if (valid_cache_row[:, None] & (parent[:, 1:] >= steps)).any().item():
            raise ValueError("retrieve_parent_token must reference an earlier step")

    ratio = nheads // ngroups
    for step in range(T):
        if retrieve_parent_token is not None and step > 0:
            # A negative parent keeps the working state.
            parent_step = parent[:, step]
            reload = valid_cache_row & (parent_step >= 0)
            if reload.any():
                safe_rows = torch.where(
                    reload, cache_rows, torch.zeros_like(cache_rows)
                )
                safe_steps = torch.where(
                    reload, parent_step, torch.zeros_like(parent_step)
                )
                parent_state = intermediate_states_buffer[safe_rows, safe_steps].to(
                    torch.float32
                )
                working = torch.where(
                    reload[:, None, None, None], parent_state, working
                )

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
            and valid_cache_row.any()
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

    if not disable_state_update:
        final = working.to(state.dtype)
        if has_slots:
            state[slots[valid_state_slot]] = final[valid_state_slot]
        else:
            state[:batch].copy_(final)
