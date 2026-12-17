"""Fused DCP Q/layout and output reduction on HCCL MC2 AIV windows."""

import torch
import torch.distributed as dist

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_ARCH22 = {Generation.ARCH22}
_gather_q_reference = None
_output_reduce_reference = None


class DcpAivContext:
    """Own one same-host DCP HCCL domain and persistent device epochs.

    ``capacity`` is a scratch chunk size, not a limit on runtime query count.
    ``heads_per_rank`` sizes the scratch window. Each call uses its actual head
    count and may split large rows into smaller chunks of queries.
    Initialize collectively before graph capture. All peers execute the same
    operations with matching capacity, heads_per_rank and tensor shapes.
    The caller establishes dependencies across streams.
    Close on all peers after the last operation/graph has finished.
    """

    def __init__(self, process_group=None, capacity=32, *, heads_per_rank=16):
        if capacity <= 0 or heads_per_rank <= 0:
            raise ValueError("DCP AIV capacity and heads_per_rank must be positive")
        self.process_group = process_group
        self.rank = dist.get_rank(process_group)
        self.world_size = dist.get_world_size(process_group)
        if self.world_size < 2:
            raise ValueError("DCP AIV requires at least two same-host peers")
        self.capacity = capacity
        self.heads_per_rank = heads_per_rank
        self.device = None
        self.windows = None
        self.state = None
        self._group = None

    def _check_layout(self, *values):
        # Use the parent group. An ordinary collective on the private group
        # would overwrite the epochs at the start of its HCCL window.
        device = (
            "cpu" if dist.get_backend(self.process_group) == "gloo" else self.device
        )
        local = torch.tensor(values, dtype=torch.int64, device=device)
        peers = [torch.empty_like(local) for _ in range(self.world_size)]
        dist.all_gather(peers, local, group=self.process_group)
        layouts = torch.stack(peers).cpu()
        if not torch.equal(layouts, layouts[:1].expand_as(layouts)):
            raise RuntimeError(
                "DCP ranks disagree on capacity, heads_per_rank or window layout"
            )

    def initialize(self):
        """Create an AIV domain and stable HCCL windows before capture."""
        if self.windows is not None:
            return self
        import torch_npu

        get_impl_by_name("attention.dcp_aiv_gather_q", "ascendc")
        self.device = torch.device("npu", torch.npu.current_device())
        if "_93" not in torch.npu.get_device_name(self.device):
            raise RuntimeError("DCP MC2 AIV currently supports Ascend910_93 only")
        # Different chunk counts can leave a peer waiting for an extra epoch.
        self._check_layout(self.capacity, self.heads_per_rank)
        # Keep custom flags separate from ordinary HCCL collectives. Allocate
        # only the two scratch slots plus flags, rounded to two-MiB units.
        # Each of the 16 blocks publishes one epoch per peer.
        flag_bytes = 16 * self.world_size * 32
        row_bytes = self.world_size * (512 + 64) * 2
        scratch = flag_bytes + 2 * self.capacity * self.heads_per_rank * row_bytes
        mib = 1024 * 1024
        buffer_mb = max(8, ((scratch + 2 * mib - 1) // (2 * mib)) * 2)
        options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
        options.hccl_config = {
            "hccl_op_expansion_mode": 3,
            "hccl_buffer_size": buffer_mb,
        }
        ranks = dist.get_process_group_ranks(self.process_group or dist.group.WORLD)
        self._group = dist.new_group(
            ranks,
            backend="hccl",
            pg_options=options,
            use_local_synchronization=True,
        )
        try:
            self._initialize_windows(flag_bytes, row_bytes)
        except Exception:
            self.close()
            raise
        return self

    def _initialize_windows(self, flag_bytes, row_bytes):
        group_name = self._group._get_backend(self.device).get_hccl_comm_name(self.rank)
        self.state = torch.zeros(16 * 8, dtype=torch.int32, device=self.device)
        windows = torch.ops.npu.sgl_dcp_aiv_context(
            self.state, group_name, self.rank, self.world_size, self.capacity
        )
        torch.npu.synchronize(self.device)
        self.window_bytes, capacity, rank, peers, *pointers = windows.cpu().tolist()
        slot_bytes = (self.window_bytes - flag_bytes) // 2 // 32 * 32
        self._max_heads = slot_bytes // row_bytes
        valid = (
            (rank, peers, capacity) == (self.rank, self.world_size, self.capacity)
            and self._max_heads >= 1
            and all(addr not in (0, -1) for addr in pointers[:peers])
        )
        # This collective also waits for every peer to finish clearing its flags.
        self._check_layout(self.window_bytes, int(valid))
        if not valid:
            raise RuntimeError("Invalid HCCL AIV window metadata")
        self.windows = windows

    def close(self):
        """Finish local NPU work and release the private HCCL communication group."""
        if self._group is not None:
            torch.npu.synchronize(self.device)
            dist.destroy_process_group(self._group)
            self._group = None
            self.windows = self.state = None

    def _check_device(self, heads, *tensors):
        if self.windows is None:
            raise RuntimeError("Initialize DcpAivContext before native execution")
        if not 0 < heads <= self._max_heads:
            raise ValueError("One row of DCP heads must fit in a communication slot")
        if any(t.device != self.device for t in tensors):
            raise ValueError("Inputs must be on the context's NPU")


@register_impl("attention.dcp_aiv_gather_q", "auto", supported_generations=_ARCH22)
@register_impl("attention.dcp_aiv_gather_q", "ascendc", supported_generations=_ARCH22)
def _gather_ascendc(q_nope, q_rope, context):
    if not (
        q_nope.ndim == 3
        and q_nope.shape[2] == 512
        and q_rope.shape == (*q_nope.shape[:2], 64)
        and q_nope.dtype == q_rope.dtype == torch.bfloat16
    ):
        raise ValueError("Expected BF16 Q [N,H,512] and RoPE [N,H,64]")
    context._check_device(q_nope.shape[1], q_nope, q_rope)
    for q in (q_nope, q_rope):
        if q.stride(2) != 1 or any(s % 16 for s in q.stride()[:2]) or q.data_ptr() % 32:
            raise ValueError("Q requires unit inner stride and 32-byte aligned rows")
    return torch.ops.npu.sgl_dcp_aiv_gather_q(
        q_nope, q_rope, context.windows, context.state, context.world_size
    )


@register_impl("attention.dcp_aiv_output_reduce", "auto", supported_generations=_ARCH22)
@register_impl(
    "attention.dcp_aiv_output_reduce", "ascendc", supported_generations=_ARCH22
)
def _reduce_ascendc(output, maxima, sums, context):
    if not (
        output.ndim == 3
        and output.shape[1] % context.world_size == 0
        and output.shape[2] == 512
        and output.dtype == torch.bfloat16
        and maxima.shape == sums.shape == output.shape[:2]
        and maxima.dtype == sums.dtype == torch.float32
        and all(t.is_contiguous() for t in (output, maxima, sums))
    ):
        raise ValueError(
            "Expected contiguous BF16 O [N,H*peers,512] and FP32 max/sum [N,H*peers]"
        )
    context._check_device(output.shape[1] // context.world_size, output, maxima, sums)
    return torch.ops.npu.sgl_dcp_aiv_output_reduce(
        output, maxima, sums, context.windows, context.state, context.world_size
    )


@register_impl("attention.dcp_aiv_gather_q", "torch_native")
def _gather_reference(q_nope, q_rope, context):
    global _gather_q_reference
    if _gather_q_reference is None:
        from ...implementation.torch_native.attention.dcp_aiv import gather_q

        _gather_q_reference = gather_q
    return _gather_q_reference(q_nope, q_rope, context)


@register_impl("attention.dcp_aiv_output_reduce", "torch_native")
def _reduce_reference(output, maxima, sums, context):
    global _output_reduce_reference
    if _output_reduce_reference is None:
        from ...implementation.torch_native.attention.dcp_aiv import output_reduce

        _output_reduce_reference = output_reduce
    return _output_reduce_reference(output, maxima, sums, context)


@register_operator("attention.dcp_aiv_gather_q")
def dcp_aiv_gather_q(q_nope, q_rope, context, *, impl="auto"):
    """Gather BF16 Q directly into the peer SFA head layout.

    Args:
        q_nope: BF16 tensor [N,H,512], with aligned token/head strides.
        q_rope: BF16 tensor [N,H,64], on the same device and similarly aligned.
        context: Same-host DcpAivContext. Initialize it for the native backend.
        impl: Backend name (str). ``auto`` selects ``ascendc`` on Ascend910_93.

    Returns:
        Contiguous BF16 tensors [N,H*peers,512] and [N,H*peers,64].
    """
    return get_impl_by_name("attention.dcp_aiv_gather_q", impl)(q_nope, q_rope, context)


@register_operator("attention.dcp_aiv_output_reduce")
def dcp_aiv_output_reduce(output, maxima, sums, context, *, impl="auto"):
    """Fuse peer sends, synchronization and the existing FP32 weighted merge.

    Args:
        output: Contiguous BF16 partial outputs [N,H*peers,512].
        maxima: Contiguous FP32 partial softmax maxima [N,H*peers].
        sums: Contiguous FP32 partial softmax sums [N,H*peers].
        context: Same-host DcpAivContext. Initialize it for the native backend.
        impl: Backend name (str). ``auto`` selects ``ascendc`` on Ascend910_93.

    Returns:
        Contiguous BF16 merged output [N,H,512] for this rank's heads.
    """
    return get_impl_by_name("attention.dcp_aiv_output_reduce", impl)(
        output, maxima, sums, context
    )
