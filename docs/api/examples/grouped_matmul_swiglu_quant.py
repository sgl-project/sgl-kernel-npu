"""Run the public fused GMM API with W8A8 or W4A8 weights."""

import argparse

import torch
import torch_npu
from sgl_kernel_npu.operators.moe import grouped_matmul_swiglu_quant


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quant", choices=("w8a8", "w4a8"), default="w8a8")
    parser.add_argument(
        "--impl", choices=("ascendc", "torch_native"), default="ascendc"
    )
    args = parser.parse_args()
    torch.npu.config.allow_internal_format = True
    torch.manual_seed(17)
    experts, rows, k, n = 2, 8, 64, 128
    x = torch.randint(-32, 32, (rows, k), dtype=torch.int8, device="npu")
    x_scale = torch.full((rows,), 1 / 32, dtype=torch.float32, device="npu")
    ends = torch.tensor([3, rows], dtype=torch.int64, device="npu")
    scales = torch.full((experts, n), 1 / 64, dtype=torch.float32, device="npu")
    assist = None
    if args.quant == "w4a8":
        weight = torch.randint(-8, 8, (experts, k, n), dtype=torch.int8, device="npu")
        packed = (weight[..., ::2] & 15) | (weight[..., 1::2] << 4)
        assist = 8 * weight.float().sum(dim=1) * scales
        weight = torch_npu.npu_format_cast(packed.contiguous(), 29).view(torch.int32)
        scales = scales.view(torch.int32).to(torch.int64)
    else:
        weight = torch.randint(-32, 32, (experts, k, n), dtype=torch.int8, device="npu")
        weight = torch_npu.npu_format_cast(weight, 29)

    y, y_scale = grouped_matmul_swiglu_quant(
        x,
        weight,
        scales,
        x_scale,
        ends,
        10.0,
        weight_assist_matrix=assist,
        impl=args.impl,
    )
    print("y", y.shape, y.dtype)
    print("y_scale", y_scale.shape, y_scale.dtype)


if __name__ == "__main__":
    main()
