"""Same-node DCP Q gathering and weighted output reduction with Ascend SHMEM."""

import ctypes
from pathlib import Path

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_ARCH22 = {Generation.ARCH22}
_active_context = None
_torch_gather = None
_torch_reduce = None


class DcpShmemContext:
    """Own one worker's symmetric DCP buffers; initialize collectively before capture.

    Args:
        rank: Rank within this DCP group.
        world_size: Two or four ranks on one host.
        address: Shared SHMEM bootstrap endpoint, e.g. ``tcp://127.0.0.1:32780``.
        capacity: Positive scratch chunk size in query rows, not a batch-size limit.
        process_group: Torch process group used only by the independent reference.

    All ranks must call initialize, operations and close in the same order. Calls
    on different streams require explicit dependencies. One native context is
    supported per process; no destructor performs a collective at process exit.
    """

    def __init__(self, rank, world_size, address, capacity, process_group=None):
        if world_size not in (2, 4) or not 0 <= rank < world_size or capacity <= 0:
            raise ValueError(
                "DCP SHMEM requires 2/4 peers, a valid rank and positive capacity"
            )
        self.rank = rank
        self.world_size = world_size
        self.address = address
        self.capacity = capacity
        self.process_group = process_group
        self.device = None
        self._lib = None

    def initialize(self):
        """Collectively allocate stable buffers on the current NPU before graph capture."""
        global _active_context
        if self._lib is not None:
            return self
        if _active_context is not None:
            raise RuntimeError(
                "Only one native DCP SHMEM context is supported per process"
            )
        get_impl_by_name("attention.dcp_shmem_gather_q", "ascendc")
        path = Path(__file__).resolve().parents[2] / "lib/libsgl_dcp_shmem.so"
        if not path.is_file():
            raise RuntimeError(
                "Rebuild sgl-kernel-npu with --dcp-shmem-root pointing to installed SHMEM"
            )
        lib = ctypes.CDLL(str(path))
        lib.sgl_dcp_shmem_init.argtypes = (
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
        )
        lib.sgl_dcp_shmem_init.restype = ctypes.c_int
        lib.sgl_dcp_shmem_gather_q.argtypes = (ctypes.c_void_p,) * 5 + (
            ctypes.c_int,
        ) * 5
        lib.sgl_dcp_shmem_gather_q.restype = None
        lib.sgl_dcp_shmem_output_reduce.argtypes = (ctypes.c_void_p,) * 5 + (
            ctypes.c_int,
        )
        lib.sgl_dcp_shmem_output_reduce.restype = None
        lib.sgl_dcp_shmem_finalize.argtypes = ()
        lib.sgl_dcp_shmem_finalize.restype = ctypes.c_int
        rc = lib.sgl_dcp_shmem_init(
            self.rank, self.world_size, self.address.encode(), self.capacity
        )
        if rc:
            raise RuntimeError(f"DCP SHMEM initialization failed: {rc}")
        self.device = torch.device("npu", torch.npu.current_device())
        self._lib = lib
        _active_context = self
        return self

    def close(self):
        """Synchronize this NPU and collectively release the context on all peers."""
        global _active_context
        if self._lib is not None:
            torch.npu.synchronize(self.device)
            rc = self._lib.sgl_dcp_shmem_finalize()
            self._lib = None
            _active_context = None
            if rc:
                raise RuntimeError(f"DCP SHMEM finalization failed: {rc}")

    def _check_device(self, *tensors):
        if self._lib is None:
            raise RuntimeError(
                "Call DcpShmemContext.initialize() before native execution"
            )
        if any(t.device != self.device for t in tensors):
            raise ValueError("All inputs must be on the context's NPU")


@register_impl("attention.dcp_shmem_gather_q", "auto", supported_generations=_ARCH22)
@register_impl("attention.dcp_shmem_gather_q", "ascendc", supported_generations=_ARCH22)
def _gather_ascendc(q_nope, q_rope, context):
    context._check_device(q_nope, q_rope)
    if (
        q_nope.ndim != 3
        or q_nope.shape[1:] != (16, 512)
        or q_rope.shape != (q_nope.shape[0], 16, 64)
        or q_nope.dtype != torch.bfloat16
        or q_rope.dtype != torch.bfloat16
    ):
        raise ValueError("Q inputs must be BF16 [N,16,512] and [N,16,64]")
    if (
        q_nope.stride(2) != 1
        or q_rope.stride(2) != 1
        or any(s % 16 for s in (*q_nope.stride()[:2], *q_rope.stride()[:2]))
        or q_nope.data_ptr() % 32
        or q_rope.data_ptr() % 32
    ):
        raise ValueError(
            "Q requires unit inner stride and 32-byte aligned rows/addresses"
        )
    n = q_nope.shape[0]
    nope = q_nope.new_empty((n, 16 * context.world_size, 512))
    rope = q_rope.new_empty((n, 16 * context.world_size, 64))
    if n:
        context._lib.sgl_dcp_shmem_gather_q(
            torch.npu.current_stream(q_nope.device).npu_stream,
            q_nope.data_ptr(),
            q_rope.data_ptr(),
            nope.data_ptr(),
            rope.data_ptr(),
            n,
            *q_nope.stride()[:2],
            *q_rope.stride()[:2],
        )
    return nope, rope


@register_impl(
    "attention.dcp_shmem_output_reduce", "auto", supported_generations=_ARCH22
)
@register_impl(
    "attention.dcp_shmem_output_reduce", "ascendc", supported_generations=_ARCH22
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
    n = output.shape[0]
    result = output.new_empty((n, 16, 512))
    if n:
        context._lib.sgl_dcp_shmem_output_reduce(
            torch.npu.current_stream(output.device).npu_stream,
            output.data_ptr(),
            maxima.data_ptr(),
            sums.data_ptr(),
            result.data_ptr(),
            n,
        )
    return result


@register_impl("attention.dcp_shmem_gather_q", "torch_native")
def _gather_reference(*args):
    global _torch_gather
    if _torch_gather is None:
        from ...implementation.torch_native.attention.dcp_shmem import gather_q

        _torch_gather = gather_q
    return _torch_gather(*args)


@register_impl("attention.dcp_shmem_output_reduce", "torch_native")
def _reduce_reference(*args):
    global _torch_reduce
    if _torch_reduce is None:
        from ...implementation.torch_native.attention.dcp_shmem import output_reduce

        _torch_reduce = output_reduce
    return _torch_reduce(*args)


@register_operator("attention.dcp_shmem_gather_q")
def dcp_shmem_gather_q(q_nope, q_rope, context, *, impl="auto"):
    """Gather BF16 Q [N,16,512]/RoPE [N,16,64] into contiguous [N,16*peers,D].

    ``context`` is a DcpShmemContext, initialized before native calls. ``auto``
    selects AscendC on arch22. Every peer supplies the same N; N may exceed the
    scratch capacity. The operation launches on the current stream.
    """
    return get_impl_by_name("attention.dcp_shmem_gather_q", impl)(
        q_nope, q_rope, context
    )


@register_operator("attention.dcp_shmem_output_reduce")
def dcp_shmem_output_reduce(output, maxima, sums, context, *, impl="auto"):
    """Exchange and merge BF16 O [N,16*peers,512] into the owner's [N,16,512].

    ``maxima`` and ``sums`` are contiguous FP32 [N,16*peers] SFA softmax statistics.
    ``context`` is an initialized DcpShmemContext. ``auto`` selects AscendC on
    arch22. Weights are softmax(maxima + log(sums)) across peers; accumulation is
    FP32 followed by BF16 rounding. All peers use the same N and call order.
    """
    return get_impl_by_name("attention.dcp_shmem_output_reduce", impl)(
        output, maxima, sums, context
    )
