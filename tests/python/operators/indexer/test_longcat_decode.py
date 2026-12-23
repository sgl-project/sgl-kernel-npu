import pytest
import torch
from sgl_kernel_npu.operators.indexer import (
    load_longcat_lsa,
    longcat_lsa,
    prepare_longcat_lsa,
)
from sgl_kernel_npu.operators.moe import longcat_inverse, longcat_swiglu_quant
from sgl_kernel_npu.operators.speculative import stage_draft_inputs
from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

pytestmark = pytest.mark.skipif(
    get_hardware().generation != Generation.ARCH35, reason="Ascend 950"
)


def test_inverse():
    ids = torch.stack([torch.randperm(12) for _ in range(16)]).int().npu()
    ids[0, 0] = -1
    torch.testing.assert_close(
        longcat_inverse(ids), longcat_inverse(ids, impl="torch_native")
    )
    with pytest.raises(ValueError):
        longcat_inverse(ids[:4])


def test_swiglu():
    gate = torch.randn((16, 40960), dtype=torch.bfloat16, device="npu")
    gate[0, :128] = 0
    q, s = longcat_swiglu_quant(gate)
    q0, s0 = longcat_swiglu_quant(gate, impl="torch_native")
    torch.testing.assert_close(s, s0, rtol=0.01, atol=1e-6)
    torch.testing.assert_close(q.float(), q0.float(), rtol=0.15, atol=0.003)


def test_draft_inputs():
    sources = [
        torch.arange(32, device="npu", dtype=torch.int32)[1 : 2 * n : 2]
        for n in (4, 12, 4, 4, 4, 4)
    ]
    sources[4] = sources[4].float()[:, None]
    sources[5] = sources[5][:, None]

    def run(impl):
        dst = [
            torch.full(
                (16,), -1, device="npu", dtype=torch.float32 if i == 4 else torch.int64
            )
            for i in range(6)
        ]
        counts = [torch.zeros((8,), dtype=torch.int32, device="npu") for _ in range(2)]
        stage_draft_inputs(sources, dst, counts, impl=impl)
        return dst + counts

    torch.testing.assert_close(run("auto"), run("torch_native"))


@pytest.mark.parametrize("width", [1, 4])
def test_lsa(width):
    if not load_longcat_lsa():
        pytest.skip("optional LongCat extension not built")
    # Construct distinct positive scores in two BF16 channels.
    ids = torch.arange(4096, device="npu", dtype=torch.int32)
    key = torch.zeros((32, 128, 1, 128), device="npu", dtype=torch.bfloat16)
    key.view(-1, 128)[:, 0] = (ids // 128).bfloat16()
    key.view(-1, 128)[:, 1] = (ids % 128).bfloat16()
    q = torch.zeros((2 * width, 32, 128), device="npu", dtype=torch.bfloat16)
    q[:, 0, 0] = 128
    q[:, 0, 1] = 1
    w = torch.ones((2 * width, 32), device="npu")
    pages = ids[:32].repeat(2, 1).contiguous()
    lengths = torch.tensor([width, 4096], device="npu", dtype=torch.int32)
    plan = prepare_longcat_lsa(lengths, width)
    actual = longcat_lsa(q, key, w, pages, lengths, width, metadata=plan)
    expected = longcat_lsa(q, key, w, pages, lengths, width, impl="torch_native")
    torch.testing.assert_close(actual, expected)
