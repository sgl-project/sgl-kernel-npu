import numpy as np
import torch
from sgl_kernel_npu.norm.l1_norm import l1_norm


def test_l1_norm():
    input = torch.randn(2048, 8).to(torch.bfloat16).npu()
    res = l1_norm(input)

    # gloden
    input = input.to(torch.float32).cpu().numpy()
    ans = input / input.sum(axis=-1, keepdims=True)

    assert (
        np.testing.assert_allclose(
            res.cpu().numpy(),
            ans,
            rtol=5e-3,
        )
        is None
    )


def test_l1_norm_fp16_large_row_sum():
    # The row sum (4096 * 20 = 81920) exceeds the FP16 maximum of 65504. It
    # must be accumulated in FP32, or every element of the row becomes 0.
    input = torch.full((8, 4096), 20.0, dtype=torch.float16).npu()
    res = l1_norm(input)

    np.testing.assert_allclose(res.cpu().numpy(), np.full((8, 4096), 1 / 4096))
    np.testing.assert_allclose(res.sum(dim=-1).cpu().numpy(), np.ones(8), rtol=1e-5)


if __name__ == "__main__":
    test_l1_norm()
    test_l1_norm_fp16_large_row_sum()
