import pytest
import torch
from sgl_kernel_npu.operators.embedding.ple_window_ids import ple_window_ids
from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

pytestmark = pytest.mark.skipif(
    get_hardware().generation is not Generation.ARCH22, reason="requires ARCH22"
)


@pytest.mark.parametrize("rows", [0, 1, 17, 193])
def test_ple_window_ids(rows):
    torch.manual_seed(37)
    eos = 101
    contexts = torch.randint(1, 150000, (3, 49), dtype=torch.int32)
    contexts[:, :2] = eos
    contexts[1, 10:13] = eos
    contexts[2, 1::3] = eos
    owners = torch.arange(rows).remainder(3).int()
    offsets = torch.arange(rows).remainder(45).int()
    multipliers = torch.tensor([0x6B9F0E2F5BB17BED, 0x783B9AEC275594E3, 277])
    sizes = torch.arange(317, 333)
    heads = torch.arange(16) * 1000
    args = tuple(
        x.npu() for x in (contexts, owners, offsets, multipliers, sizes, heads)
    )
    out = ple_window_ids(*args, eos)
    expected = ple_window_ids(*args, eos, impl="torch_native")
    assert torch.equal(out, expected)
