import pytest
import torch

from tests.python.utils.common import require_test_impl


def _make_random_kv_cache(num_blocks: int, block_size: int, row_bytes: int, device):
    raw = torch.randint(
        0, 256, (num_blocks, block_size, 1, row_bytes), dtype=torch.uint8, device=device
    )
    if row_bytes == 544:
        # Clean valid FP8 payloads + well-conditioned BF16 scales
        vals = (
            torch.randn(num_blocks, block_size, 1, 512, device=device)
            .clamp(-400, 400)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )
        scales = (
            (torch.rand(num_blocks, block_size, 1, 16, device=device) * 0.5 + 0.05)
            .to(torch.bfloat16)
            .view(torch.uint8)
        )
        raw[..., :512] = vals
        raw[..., 512:544] = scales
    elif row_bytes == 320:
        scales = (
            (torch.rand(num_blocks, block_size, 1, 32, device=device) * 0.5 + 0.05)
            .to(torch.bfloat16)
            .view(torch.uint8)
        )
        raw[..., 256:320] = scales
    elif row_bytes == 528:
        vals = (
            torch.randn(num_blocks, block_size, 1, 512, device=device)
            .clamp(-400, 400)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )
        exps = torch.randint(
            120, 134, (num_blocks, block_size, 1, 16), dtype=torch.uint8, device=device
        )
        raw[..., :512] = vals
        raw[..., 512:528] = exps
    elif row_bytes == 288:
        scales = (
            (torch.rand(num_blocks, block_size, 1, 32, device=device) * 0.5 + 0.05)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )
        raw[..., 256:288] = scales
    return raw


@pytest.mark.parametrize(
    "kv_format,row_bytes",
    [
        ("mxfp8_bf16", 544),
        ("mxfp4_bf16", 320),
        ("mxfp8_ue8m0", 528),
        ("mxfp4_e4m3", 288),
    ],
)
def test_load_paged_kv_cache_accuracy(kv_format, row_bytes):
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("NPU required")
    from sgl_kernel_npu.operators.mem_cache import load_paged_kv_cache

    require_test_impl(load_paged_kv_cache, "tilelang")
    device = torch.device("npu")
    num_blocks, block_size = 8, 128
    kv_cache = _make_random_kv_cache(num_blocks, block_size, row_bytes, device)
    # Mix full pages, partial pages, and -1 zero-fill segments
    segments = torch.tensor(
        [
            [2, 13, 128, 0],
            [5, 0, 128, 115],
            [-1, 0, 17, 243],
            [0, 0, 64, 260],
        ],
        dtype=torch.int32,
        device=device,
    )
    total_k = 324

    out_tl = load_paged_kv_cache(
        kv_cache, segments, total_k, kv_format=kv_format, impl="tilelang"
    )
    out_ref = load_paged_kv_cache(
        kv_cache, segments, total_k, kv_format=kv_format, impl="torch_native"
    )
    torch.npu.synchronize()

    assert out_tl.shape == (total_k, 512)
    assert out_tl.dtype == torch.bfloat16
    assert torch.allclose(out_tl.float(), out_ref.float(), rtol=1e-2, atol=1e-2)
    # Verify zero-fill segment is exact zeros
    assert torch.equal(out_tl[243:260], torch.zeros_like(out_tl[243:260]))
