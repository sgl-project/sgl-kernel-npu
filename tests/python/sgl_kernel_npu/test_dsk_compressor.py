import pytest
import torch

from sgl_kernel_npu.operators.attention import dsk_compressor

pytestmark = pytest.mark.skipif(
    not hasattr(torch.ops.cce, "dsk_compressor"), reason="requires arch35 cce_dsk_compressor"
)


def reference(rows, cache, blocks, starts, gamma, ratio):
    batch, length, _ = rows.shape
    out = torch.zeros(batch, (length + ratio - 1) // ratio, 512, dtype=torch.bfloat16)
    for b, (block, start) in enumerate(zip(blocks.tolist(), starts.tolist())):
        if block < 0:
            continue
        seq = rows[b]
        if start % ratio:
            seq = torch.cat([cache[block, (start - 1) % 8][None], seq])
        valid = len(seq) // ratio
        if valid:
            data = seq[:valid * ratio].view(valid, ratio, 1024)
            kv, gate = data.chunk(2, dim=-1)
            pool = (kv * gate.softmax(1)).sum(1).bfloat16().float()
            out[b, :valid] = pool * torch.rsqrt(pool.square().mean(-1, True) + 1e-6) * gamma.float()
        for j in range(max(0, length - 8), length):
            cache[block, (start + j) % 8] = rows[b, j]
    return out


@pytest.mark.parametrize("length", [1, 2, 6, 8, 9, 16, 17, 33, 2049])
@pytest.mark.parametrize("ratio", [1, 2])
def test_compressor_tail(length, ratio):
    torch.manual_seed(12)
    blocks, starts = torch.tensor([2, 0, -1], dtype=torch.int32), torch.tensor([7, 8192, 5], dtype=torch.int32)
    gamma = torch.randn(512).bfloat16()
    rows = torch.randn(3, length, 1024)
    rows[..., 512:] *= 50
    cache = torch.randn(4, 8, 1024)
    npu_cache = cache.npu()
    actual = torch.ops.cce.dsk_compressor(
        rows.npu(), npu_cache, blocks.npu(), starts.npu(), gamma.npu(), ratio, 1e-6
    )
    expected = reference(rows, cache, blocks, starts, gamma, ratio)
    torch.testing.assert_close(npu_cache.cpu(), cache, rtol=0, atol=0)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0.015, atol=0.002)


@pytest.mark.parametrize("length", [1, 6, 8])
def test_projection_and_cache(length):
    torch.manual_seed(886)
    x = torch.randn(2, length, 5120).bfloat16()
    weights = (torch.randn(1024, 5120) * 0.01).bfloat16()
    blocks = torch.tensor([1, 0], dtype=torch.int32)
    starts = torch.tensor([8192, 9], dtype=torch.int32)
    cache = torch.randn(3, 8, 1024)
    gamma = torch.randn(512).bfloat16()
    npu_cache = cache.npu()
    y = dsk_compressor(x.npu(), weights.npu(), npu_cache, blocks.npu(), starts.npu(), gamma.npu())
    rows = x.float() @ weights.float().T
    expected = reference(rows, cache, blocks, starts, gamma, 2)
    torch.testing.assert_close(npu_cache.cpu(), cache, rtol=1e-4, atol=2e-5)
    torch.testing.assert_close(y.cpu(), expected, rtol=0.015, atol=0.002)


@pytest.mark.parametrize("batch,length,ratio", [(21, 7, 1), (32, 8, 2), (65, 7, 2)])
def test_short_batch_schedule(batch, length, ratio):
    torch.manual_seed(123)
    blocks = torch.arange(batch, dtype=torch.int32).flip(0)
    blocks[::9] = -1
    starts = torch.arange(batch, dtype=torch.int32)
    rows = torch.randn(batch, length, 1024)
    gamma = torch.randn(512).bfloat16()
    cache = torch.randn(batch, 8, 1024)
    device_cache = cache.npu()
    actual = torch.ops.cce.dsk_compressor(
        rows.npu(), device_cache, blocks.npu(), starts.npu(), gamma.npu(), ratio, 1e-6
    )
    expected = reference(rows, cache, blocks, starts, gamma, ratio)
    torch.testing.assert_close(device_cache.cpu(), cache, rtol=0, atol=0)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0.015, atol=0.002)
