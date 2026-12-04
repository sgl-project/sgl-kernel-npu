"""Fused DCP Q/layout and output reduction on HCCL MC2 AIV windows."""

import torch
import torch.distributed as dist

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_ARCH22 = {Generation.ARCH22}
_gather_q_reference = None
_output_reduce_reference = None


class DcpAivContext:
    """Own one same-host DCP2/4 HCCL domain and persistent device epochs.

    ``capacity`` is a scratch chunk size, not a limit on runtime query count.
    Initialize collectively before graph capture. All peers execute the same
    operations and query counts; streams require caller-provided dependencies.
    Close on all peers after the last operation/graph has finished.
    """

    def __init__(self, process_group=None, capacity=32):
        if capacity <= 0:
            raise ValueError("DCP AIV capacity must be positive")
        self.process_group = process_group
        self.rank = dist.get_rank(process_group)
        self.world_size = dist.get_world_size(process_group)
        if self.world_size not in (2, 4):
            raise ValueError("DCP AIV requires two or four same-host peers")
        self.capacity = capacity
        self.device = None
        self.windows = None
        self.state = None
        self._group = None

    def initialize(self):
        """Create an AIV domain and stable HCCL windows before capture."""
        if self.windows is not None:
            return self
        import torch_npu

        get_impl_by_name("attention.dcp_aiv_gather_q", "ascendc")
        self.device = torch.device("npu", torch.npu.current_device())
        if "_93" not in torch.npu.get_device_name(self.device):
            raise RuntimeError("DCP MC2 AIV currently supports Ascend910_93 only")
        # Keep custom flags separate from ordinary HCCL collectives. Allocate
        # only the two scratch slots plus flags, rounded to two-MiB units.
        scratch = 2048 + 2 * self.capacity * self.world_size * 16 * (512 + 64) * 2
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
        group_name = self._group._get_backend(self.device).get_hccl_comm_name(self.rank)
        self.state = torch.zeros(16 * 8, dtype=torch.int32, device=self.device)
        self.windows = torch.ops.npu.sgl_dcp_aiv_context(
            self.state, group_name, self.rank, self.world_size, self.capacity
        )
        # Initialization and peer validation happen once, outside graph capture.
        torch.npu.synchronize(self.device)
        pointers = self.windows.cpu().tolist()
        if (
            pointers[6:] != [self.rank, self.world_size]
            or pointers[5] <= 0
            or not all(pointers[: self.world_size])
        ):
            raise RuntimeError(f"Invalid HCCL AIV windows: {pointers}")
        self.capacity = pointers[5]
        self.window_bytes = pointers[4]
        # Do not use the private domain for ordinary collectives: they can
        # reuse its window prefix, which is reserved for the custom epochs.
        dist.barrier(group=self.process_group)
        return self

    def close(self):
        """Finish local NPU work and release the private HCCL communication group."""
        if self._group is not None:
            torch.npu.synchronize(self.device)
            dist.destroy_process_group(self._group)
            self._group = None
            self.windows = self.state = None

    def _check_device(self, *tensors):
        if self.windows is None:
            raise RuntimeError("Initialize DcpAivContext before native execution")
        if any(t.device != self.device for t in tensors):
            raise ValueError("Inputs must be on the context's NPU")


@register_impl("attention.dcp_aiv_gather_q", "auto", supported_generations=_ARCH22)
@register_impl("attention.dcp_aiv_gather_q", "ascendc", supported_generations=_ARCH22)
def _gather_ascendc(q_nope, q_rope, context):
    context._check_device(q_nope, q_rope)
    if (
        q_nope.ndim != 3
        or q_nope.shape[1:] != (16, 512)
        or q_rope.shape != (q_nope.shape[0], 16, 64)
        or q_nope.dtype != q_rope.dtype
        or q_nope.dtype != torch.bfloat16
    ):
        raise ValueError("Expected BF16 Q [N,16,512] and RoPE [N,16,64]")
    if (
        q_nope.stride(2) != 1
        or q_rope.stride(2) != 1
        or any(s % 16 for s in (*q_nope.stride()[:2], *q_rope.stride()[:2]))
        or q_nope.data_ptr() % 32
        or q_rope.data_ptr() % 32
    ):
        raise ValueError("Q requires unit inner stride and 32-byte aligned rows")
    return torch.ops.npu.sgl_dcp_aiv_gather_q(
        q_nope, q_rope, context.windows, context.state, context.world_size
    )


@register_impl("attention.dcp_aiv_output_reduce", "auto", supported_generations=_ARCH22)
@register_impl(
    "attention.dcp_aiv_output_reduce", "ascendc", supported_generations=_ARCH22
)
def _reduce_ascendc(output, maxima, sums, context):
    context._check_device(output, maxima, sums)
    if (
        output.ndim != 3
        or output.shape[1:] != (16 * context.world_size, 512)
        or output.dtype != torch.bfloat16
        or not output.is_contiguous()
        or maxima.shape != output.shape[:2]
        or sums.shape != output.shape[:2]
        or maxima.dtype != torch.float32
        or sums.dtype != torch.float32
        or not maxima.is_contiguous()
        or not sums.is_contiguous()
    ):
        raise ValueError(
            "Expected contiguous BF16 O [N,16*peers,512] and FP32 max/sum [N,16*peers]"
        )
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
        q_nope: BF16 tensor [N,16,512], with aligned token/head strides.
        q_rope: BF16 tensor [N,16,64], on the same device and similarly aligned.
        context: DcpAivContext for two or four peers; initialize for native use.
        impl: Backend name; ``auto`` selects ``ascendc`` on arch22.

    Returns:
        Contiguous BF16 tensors [N,16*peers,512] and [N,16*peers,64].
    """
    return get_impl_by_name("attention.dcp_aiv_gather_q", impl)(q_nope, q_rope, context)


@register_operator("attention.dcp_aiv_output_reduce")
def dcp_aiv_output_reduce(output, maxima, sums, context, *, impl="auto"):
    """Fuse peer sends, synchronization and the existing FP32 weighted merge.

    Args:
        output: Contiguous BF16 partial outputs [N,16*peers,512].
        maxima: Contiguous FP32 partial softmax maxima [N,16*peers].
        sums: Contiguous FP32 partial softmax sums [N,16*peers].
        context: DcpAivContext for two or four peers; initialize for native use.
        impl: Backend name; ``auto`` selects ``ascendc`` on arch22.

    Returns:
        Contiguous BF16 merged output [N,16,512] for this rank's heads.
    """
    return get_impl_by_name("attention.dcp_aiv_output_reduce", impl)(
        output, maxima, sums, context
    )
