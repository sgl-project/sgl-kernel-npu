import pytest
import torch

from sgl_kernel_npu.operators.attention import (
    flash_mla_sparse_prefill,
    fused_flash_mla_prefill,
)


def _dequant_packed_mxfp8(out_fp8: torch.Tensor, out_sf: torch.Tensor) -> torch.Tensor:
    rows, groups, width = out_fp8.shape
    sf_u8 = out_sf.contiguous().view(torch.uint8).view(rows, groups, width // 32)
    scales = (sf_u8.to(torch.int32) << 23).view(torch.float32)
    vals = out_fp8.float().view(rows, groups, width // 32, 32)
    return (vals * scales.unsqueeze(-1)).view(rows, groups, width)


def test_flash_mla_sparse_prefill_accuracy():
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("NPU required")
    device = torch.device("npu")
    T, H, S, K, D = 64, 64, 512, 256, 512
    q = torch.randn(T, H, D, dtype=torch.bfloat16, device=device) * 0.2
    kv = torch.randn(S, 1, D, dtype=torch.bfloat16, device=device) * 0.2
    indices = torch.randint(0, S, (T, 1, K), dtype=torch.int32, device=device)
    indices[0, :, :] = -1  # all-masked row
    indices[:, :, 192:] = -1
    sinks = torch.randn(H, dtype=torch.float32, device=device) * 0.1

    out_npu = flash_mla_sparse_prefill(
        q, kv, indices, softmax_scale=D**-0.5, sinks=sinks, impl="flash_mla"
    )
    out_ref = flash_mla_sparse_prefill(
        q, kv, indices, softmax_scale=D**-0.5, sinks=sinks, impl="torch_native"
    )
    torch.npu.synchronize()

    cos = torch.nn.functional.cosine_similarity(
        out_npu[1:].float().flatten(), out_ref[1:].float().flatten(), dim=0
    ).item()
    assert cos > 0.999, f"cosine similarity too low: {cos}"
    assert torch.equal(out_npu[0], torch.zeros_like(out_npu[0]))


def test_fused_flash_mla_prefill_accuracy():
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("NPU required")
    device = torch.device("npu")
    T, H, S, K, D = 64, 64, 512, 256, 512
    q = torch.randn(T, H, D, dtype=torch.bfloat16, device=device) * 0.2
    kv = torch.randn(S, 1, D, dtype=torch.bfloat16, device=device) * 0.2
    indices = torch.randint(0, S, (T, 1, K), dtype=torch.int32, device=device)
    indices[0, :, :] = -1
    positions = torch.arange(T, dtype=torch.int32, device=device)
    angles = torch.randn(T + 16, 32, dtype=torch.float32, device=device)
    cos_sin_cache = torch.cat((angles.cos(), angles.sin()), dim=-1).contiguous()
    sinks = torch.randn(H, dtype=torch.float32, device=device) * 0.1
    dead_rows = torch.zeros(T, dtype=torch.bool, device=device)
    dead_rows[0] = True
    dead_rows[5] = True

    out_fp8, out_sf = fused_flash_mla_prefill(
        q,
        kv,
        indices,
        positions,
        cos_sin_cache,
        softmax_scale=D**-0.5,
        sinks=sinks,
        dead_rows=dead_rows,
        n_wv_group=8,
        impl="flash_mla",
    )
    ref_fp8, ref_sf = fused_flash_mla_prefill(
        q,
        kv,
        indices,
        positions,
        cos_sin_cache,
        softmax_scale=D**-0.5,
        sinks=sinks,
        dead_rows=dead_rows,
        n_wv_group=8,
        impl="torch_native",
    )
    torch.npu.synchronize()

    deq_npu = _dequant_packed_mxfp8(out_fp8, out_sf)
    deq_ref = _dequant_packed_mxfp8(ref_fp8, ref_sf)
    live = ~dead_rows
    cos = torch.nn.functional.cosine_similarity(
        deq_npu[live].flatten(), deq_ref[live].flatten(), dim=0
    ).item()
    assert cos > 0.998, f"cosine similarity too low: {cos}"
    assert torch.equal(
        out_fp8.view(torch.int8)[dead_rows],
        torch.zeros_like(out_fp8.view(torch.int8)[dead_rows]),
    )
    assert torch.equal(out_sf[dead_rows], torch.zeros_like(out_sf[dead_rows]))
