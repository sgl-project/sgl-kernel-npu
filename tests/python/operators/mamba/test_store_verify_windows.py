import pytest
import torch
from sgl_kernel_npu.operators.mamba.store_verify_windows import store_verify_windows
from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

pytestmark = pytest.mark.skipif(
    get_hardware().generation is not Generation.ARCH22, reason="requires ARCH22"
)


@pytest.mark.parametrize(
    "width, mapped, dtype", [(4, True, torch.float32), (4, False, torch.bfloat16)]
)
def test_store_verify_windows(width, mapped, dtype):
    rows, channels, state = 5, 256, 9
    x = torch.randn(rows, channels, state + width).bfloat16().npu()
    valid = (torch.arange(rows * width).remainder(3) != 0).npu()
    destinations = torch.tensor([7, 4, 0, 2, 5], device="npu") if mapped else None
    cache = torch.full((8, width + 1, channels, state), 7, device="npu", dtype=dtype)
    expected = cache.clone()
    store_verify_windows(x, valid, cache, width, destinations)
    store_verify_windows(x, valid, expected, width, destinations, impl="torch_native")
    assert torch.equal(cache, expected)
