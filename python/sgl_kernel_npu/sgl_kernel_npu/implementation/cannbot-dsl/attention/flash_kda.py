"""Inference host adapter for the pinned Arch35 FlashKDA kernel ABI."""

import torch

from ...._third_party.sgl_ops_transformer import ops
from ...._third_party.sgl_ops_transformer.ops.attention.flash_kda.op_dsl.arch35 import (
    flash_kda as dsl,
)

# Registry callers can omit defaults supplied by the public API.
_LAUNCH_OPTIONS = frozenset(
    {
        "cu_seqlens",
        "seqused",
        "output_final_state",
        "return_intermediate_states",
        "lower_bound",
        "scale",
        "use_qk_l2norm_in_kernel",
        "use_beta_sigmoid_in_kernel",
        "allow_neg_eigval",
    }
)


def _reuse_forward_schedule(metadata, spec, cu_seqlens, seqused, device, core_num):
    # Inference tensors cannot report in-place updates. Do not trust their cache.
    for tensor in (metadata, cu_seqlens, seqused):
        if tensor is not None and tensor.is_inference():
            return None
    try:
        return dsl._capture_schedule(
            metadata, spec, cu_seqlens, seqused, device, core_num
        )
    except ValueError:
        # Independently supplied or modified schedules require eager validation.
        return None


def flash_kda_inference(
    q,
    k,
    v,
    g,
    beta,
    metadata,
    initial_state=None,
    A_log=None,
    dt_bias=None,
    *extra,
    **options,
):
    """Reuse an immutable TND schedule for eager inference only."""
    inputs = (q, k, v, g, beta, metadata, initial_state, A_log, dt_bias)
    # Direct registry callers can also supply positional lengths or omit
    # defaults. Let the upstream schema bind those calls.
    if (
        extra
        or options.get("layout") != "TND"
        or not _LAUNCH_OPTIONS.issubset(options)
        or not options.get("use_gate_in_kernel")
        or q.is_meta
        or torch.npu.is_current_stream_capturing()
        or not hasattr(metadata, "_flash_kda_schedule")
    ):
        return ops.flash_kda(*inputs, *extra, **options)

    spec = dsl.validate_inputs(
        q,
        k,
        v,
        g,
        beta,
        initial_state,
        A_log,
        dt_bias,
        metadata=metadata,
        real_execution=True,
        **options,
    )
    core_num = dsl._device_block_num(q)
    schedule = _reuse_forward_schedule(
        metadata, spec, options["cu_seqlens"], options["seqused"], q.device, core_num
    )
    if schedule is None:
        return ops.flash_kda(*inputs, **options)

    _, template = schedule
    if template not in (dsl.TEMPLATE_STAGED, dsl.TEMPLATE_PERSISTENT):
        return ops.flash_kda(*inputs, **options)
    return _launch(inputs, spec, template, core_num, options)


def _launch(inputs, spec, template, core_num, options):
    q, k, v, g, beta, metadata, initial, a_log, bias = inputs
    batch, heads, tokens = spec.batch, spec.n_v, spec.length
    dim = dsl.SUPPORTED_HEAD_DIM
    staged = dsl.staged
    persistent = template == dsl.TEMPLATE_PERSISTENT
    want_final = options["output_final_state"]
    want_chunks = options["return_intermediate_states"]
    bound = options["lower_bound"]
    scale = options["scale"]
    for tensor in inputs:
        if tensor is not None and tensor.device != q.device:
            raise ValueError("FlashKDA inputs must be on the same NPU")

    def logical(tensor):
        return tensor.unsqueeze(0).transpose(1, 2)

    q_view, k_view, v_view, g_view = map(logical, (q, k, v, g))
    beta_view = logical(beta.unsqueeze(-1))
    output, output_view = dsl._allocate_output(spec, q.device)
    has_initial = initial is not None
    if not has_initial:
        initial = q.new_empty((batch, heads, dim, dim), dtype=torch.float32)
    final = torch.empty_like(initial) if want_final else initial

    # The fixed ABI requires typed placeholders even for disabled outputs.
    flat = initial.view(-1)
    if bias is None:
        gate_mode = staged.GATE_MODE_FUSED_WITHOUT_DT_BIAS
        bias = flat[: heads * dim]
    else:
        gate_mode = staged.GATE_MODE_FUSED_WITH_DT_BIAS
    inv_norm = initial.new_empty((*q_view.shape[:-1], 1))
    beta_cache = (
        beta_view
        if beta.dtype == torch.float32
        else initial.new_empty(v_view.shape[:-1]).unsqueeze(-1)
    )
    matrix = q.new_empty(
        (1, 1, 1, dsl.CHUNK_SIZE) if persistent else (1, heads, tokens, dsl.CHUNK_SIZE)
    )
    capacity = staged._tnd_state_chunk_capacity(tokens, batch)
    shape = (capacity, heads, dim, dim)
    # Persistent keeps recurrent state on chip. Staged needs independent scratch
    # for each intermediate and FP32 state storage in physical chunk order.
    if persistent:
        kg = u = w = v_new = v_view
        state = initial[:1].unsqueeze(2)
    else:
        kg, u, w, v_new = (v.new_empty(v_view.shape) for _ in range(4))
        state = initial.new_empty(shape).transpose(0, 1).unsqueeze(0)
    chunks = v.new_empty(shape) if want_chunks else None
    public_state = (
        chunks.transpose(0, 1).unsqueeze(0)
        if want_chunks
        else v.new_empty((1, heads, 1, dim, dim))
    )
    workspace = staged.allocate_stage1_workspace(1, 1, dsl.WORKSPACE_SLOTS, dim, ref=q)
    exchange = staged.allocate_qk_exchange_workspace(active_block_num=core_num, ref=q)
    kernel = dsl._get_compiled_kernel(
        template,
        gate_fp32=g.dtype == torch.float32,
        beta_fp32=beta.dtype == torch.float32,
    )
    kernel(
        k_view,
        v_view,
        q_view,
        beta_view,
        g_view,
        exchange,
        a_log,
        bias.view(heads, dim),
        kg,
        workspace.gamma_C,
        workspace.Q_decayed,
        u,
        w,
        v_view,  # qg cache disabled
        flat[:dim].view(1, 1, 1, dim),  # g_cumsum cache disabled
        v_new,
        state,
        public_state,
        output_view,
        initial,
        final,
        workspace.identity16,
        q_view,
        k_view,
        inv_norm,
        inv_norm,
        beta_cache,
        matrix,
        matrix,
        metadata,
        dim**-0.5 if scale is None else float(scale),
        0.0 if bound is None else float(bound),
        int(options["use_qk_l2norm_in_kernel"]),
        gate_mode,
        int(options["use_beta_sigmoid_in_kernel"]),
        int(options["allow_neg_eigval"]),
        int(bound is not None),
        1,  # compact TND states
        0,  # save_qg
        0,  # save_g_cumsum
        int(want_chunks),
        0,  # save_matrices
        int(has_initial),
        int(want_final),
        core_num,
    )
    return output, final if want_final else None, chunks
