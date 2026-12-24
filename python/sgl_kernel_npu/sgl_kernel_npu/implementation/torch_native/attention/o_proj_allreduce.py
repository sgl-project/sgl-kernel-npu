# SPDX-License-Identifier: Apache-2.0
"""Unfused W8A8 projection with the ordinary tensor-parallel collective."""

import torch
import torch.distributed as dist
import torch_npu

from ....attention.o_proj_allreduce import packed_weight_shape


def o_proj_allreduce(x, packed, scale, offset, deq_scale, quant_bias, dynamic, ctx):
    m, k = x.shape
    n = deq_scale.numel()
    weight = packed.view(packed_weight_shape(k, n)).permute(1, 3, 0, 2).reshape(k, n)
    if x.dtype == torch.int8:
        q = x.contiguous()
        token_scale = scale.reshape(m) if dynamic else None
    elif dynamic:
        q, token_scale = torch_npu.npu_dynamic_quant(
            x.contiguous(), dst_type=torch.int8
        )
    else:
        q = torch_npu.npu_quantize(
            x.contiguous(),
            scale.repeat(k).to(x.dtype),
            offset.repeat(k).to(x.dtype),
            torch.qint8,
            -1,
            False,
        )
        token_scale = None
    out = torch_npu.npu_quant_matmul(
        q,
        weight,
        deq_scale.bfloat16() if dynamic else deq_scale,
        pertoken_scale=token_scale,
        bias=quant_bias if not dynamic and ctx.rank == 0 else None,
        output_dtype=torch.bfloat16,
    )
    dist.all_reduce(out, group=ctx.device_group)
    return out
