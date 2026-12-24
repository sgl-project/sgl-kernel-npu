# SPDX-License-Identifier: Apache-2.0
"""Ascend A3 W8A8 attention output projection with a dedicated HCCL window."""

import logging
from typing import Optional

import torch
import torch.distributed as dist
import torch_npu

logger = logging.getLogger(__name__)

_NCHW, _ND = 0, 2
_A3_SOC_FAMILY = 25

# Mirror the AscendC tile layout and HCCL workspace in op_kernel/o_proj_allreduce.h.
_MAX_M = 8
_MAX_K = 2048
_MTE_BLOCK_BYTES = 32
_K_ALIGNMENT = 2 * _MTE_BLOCK_BYTES  # Two vector cores split each INT8 row.
_TILE_N = 256
_MAX_TILES = 24
_FRACTAL_K = 32
_TP_SIZES = (2, 4, 8, 16)


def _dense(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.device.type == "npu" and torch_npu.get_npu_format(tensor) not in (
        _NCHW,
        _ND,
    ):
        return torch_npu.npu_format_cast(tensor, _ND)
    return tensor


def _supports_weight(weight: torch.Tensor) -> bool:
    if weight.ndim != 2 or weight.dtype != torch.int8:
        return False
    k, n = weight.shape
    return (
        0 < k <= _MAX_K
        and k % _K_ALIGNMENT == 0
        and 0 < n <= _TILE_N * _MAX_TILES
        and n % _TILE_N == 0
    )


def packed_weight_shape(k: int, n: int) -> tuple[int, int, int, int]:
    return n // _TILE_N, k // _FRACTAL_K, _TILE_N, _FRACTAL_K


def pack_weight(weight: torch.Tensor) -> torch.Tensor:
    """Pack logical INT8 [K, N] as flattened [N/256, K/32, 256, 32]."""
    if not _supports_weight(weight):
        raise ValueError(
            f"Unsupported o_proj weight {weight.dtype} {list(weight.shape)}"
        )
    tiles, fragments, tile_n, fractal_k = packed_weight_shape(*weight.shape)
    return (
        _dense(weight)
        .t()
        .reshape(tiles, tile_n, fragments, fractal_k)
        .permute(0, 2, 1, 3)
        .contiguous()
        .view(-1)
    )


def _gather(group, value):
    peers = [None] * dist.get_world_size(group)
    dist.all_gather_object(peers, value, group=group)
    return peers


class OProjAllReduce:
    """One single-host TP group, shared by all layers in submission order.

    Create and close collectively on the TP CPU group. All ranks must submit
    identical logical shapes and quantization modes on one stream. Never switch
    to a different collective after a launch failure.
    """

    def __init__(self, cpu_group, device_group, context, workspace):
        self.cpu_group = cpu_group
        self.device_group = device_group
        self.rank = dist.get_rank(cpu_group)
        self.world = dist.get_world_size(cpu_group)
        self._context = context
        self.workspace = workspace

    @staticmethod
    def max_batch_size(weight: torch.Tensor, world_size: int) -> int:
        """Return the physical row limit, or zero for an unsupported shard or TP size."""
        if world_size not in _TP_SIZES or not _supports_weight(weight):
            return 0
        return _MAX_M

    @classmethod
    def create(cls, cpu_group, device_group) -> Optional["OProjAllReduce"]:
        """Return None on all ranks if any rank cannot prepare the kernel."""
        world = dist.get_world_size(cpu_group)
        if world not in _TP_SIZES:
            return None
        rank = dist.get_rank(cpu_group)
        ready = False
        root = None
        try:
            # The main library registers both bindings only in supported builds.
            # All ranks must vote even if a local binding or HCCL API is absent.
            is_a3 = torch_npu._C._npu_get_soc_version() // 10 == _A3_SOC_FAMILY
            if is_a3 and hasattr(torch.ops.npu, "o_proj_allreduce"):
                context = torch.classes.npu.OProjHcclContext()
                ready = context.available()
                if ready and rank == 0:
                    root = context.root_info()
        except (AttributeError, OSError, RuntimeError) as exc:
            logger.warning("Cannot prepare o_proj AllReduce on rank %d: %s", rank, exc)
            ready = False
        peers = _gather(cpu_group, (ready, root))
        if not all(ok for ok, _ in peers) or peers[0][1] is None:
            return None

        # No rank may open channels until every peer has its own HCCL window.
        try:
            context.init_comm(rank, world, peers[0][1])
        except RuntimeError as exc:
            logger.warning("Cannot initialize o_proj HCCL on rank %d: %s", rank, exc)
            ready = False
        if not all(_gather(cpu_group, ready)):
            context.close()
            return None

        workspace = None
        try:
            workspace = context.connect()
        except RuntimeError as exc:
            logger.warning("Cannot connect o_proj HCCL on rank %d: %s", rank, exc)
        torch.npu.synchronize()
        if not all(_gather(cpu_group, workspace is not None)):
            context.close()
            return None
        return cls(cpu_group, device_group, context, workspace)

    def reset_stream(self) -> None:
        """Allow recapture on another stream without moving the HCCL window."""
        torch.npu.synchronize()
        self._context.reset_stream()

    def close(self) -> None:
        if self.workspace is None:
            return
        torch.npu.synchronize()
        # A peer may still be writing to our window until it too has drained.
        dist.barrier(group=self.cpu_group)
        self.workspace = None
        self._context.close()

    def __call__(
        self,
        x: torch.Tensor,
        packed_weight: torch.Tensor,
        scale: torch.Tensor,
        offset: torch.Tensor,
        deq_scale: torch.Tensor,
        quant_bias: torch.Tensor,
        dynamic: bool,
    ) -> torch.Tensor:
        """Project BF16 or prepared INT8 [M, K] and return the BF16 TP sum.

        For prepared dynamic INT8, scale holds M per-token FP32 scales.
        Otherwise scale and offset are FP32 scalars. deq_scale is FP32 [N],
        and quant_bias is INT32 [N], used only on rank zero in static mode.
        """
        if self.workspace is None:
            raise RuntimeError("o_proj HCCL context has been closed")
        # Strides and offsets may differ by rank. Normalize them locally
        # instead of selecting a different collective on one rank.
        x = _dense(x).contiguous()
        if x.data_ptr() % _MTE_BLOCK_BYTES:
            x = x.clone()
        out = x.new_empty((x.shape[0], deq_scale.numel()), dtype=torch.bfloat16)
        torch.ops.npu.o_proj_allreduce(
            x,
            packed_weight,
            _dense(scale).contiguous(),
            offset,
            deq_scale,
            quant_bias,
            out,
            self.workspace,
            self.rank,
            self.world,
            dynamic,
        )
        return out
