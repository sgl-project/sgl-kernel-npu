# SPDX-License-Identifier: Apache-2.0
"""FP32 reference arithmetic for BF16 and MXFP8 NT projections."""

import torch


def bf16_gemm_nt(x, weight, out):
    out.copy_(x.float() @ weight.float().T)


def _dequantize(operand):
    values, packed = operand
    # Reinterpret each word as two consecutive group-32 exponents.
    exponents = packed.flatten().view(torch.uint8).reshape(values.size(0), -1)
    scale = (exponents.int() << 23).view(torch.float32)
    return (values.float().unflatten(-1, (-1, 32)) * scale.unsqueeze(-1)).flatten(-2)


def fp8_gemm_nt(x, weight, out):
    out.copy_(_dequantize(x) @ _dequantize(weight).T)
