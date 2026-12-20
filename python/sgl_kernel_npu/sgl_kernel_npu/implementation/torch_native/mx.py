"""CPU reference for MX operands. Packed FP4 and FP8 conversion need no NPU kernels."""

import torch


def unpack_mx(operand):
    if isinstance(operand, torch.Tensor):
        return operand.cpu().float()

    data, scales = (t.cpu() for t in operand)
    if data.dtype == torch.int8:
        # Two signed E2M1 values per byte, low nibble first.
        codes = torch.stack((data & 15, (data >> 4) & 15), dim=-1).flatten(-2)
        values = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device="cpu")
        data = values[(codes & 7).long()] * torch.where(codes < 8, 1.0, -1.0)
    if scales.dtype == torch.int16:
        # MQA packs two consecutive UE8M0 exponent bytes per int16.
        scales = torch.exp2(scales.contiguous().view(torch.uint8).float() - 127)
    return data.float() * scales.repeat_interleave(32, dim=-1)
