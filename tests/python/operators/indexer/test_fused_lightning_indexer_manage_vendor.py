"""Random BF16 Q4 full-visible LIM parity against the vendor causal indexer."""

import json
import math

import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")
pytest.importorskip("sgl_kernel_npu")

CAPACITY = 12288
TOPK = 2048
ROUTES = 4
LENGTH = 16389


@pytest.fixture(autouse=True)
def cpu_reference_device():
    with torch.device("cpu"):
        yield


def _lim_case(length=LENGTH):
    device = torch.device("npu", torch.npu.current_device())
    source_capacity = (length + 127) // 128 * 128
    query = torch.zeros(ROUTES, 32, 128, dtype=torch.bfloat16, device=device)
    query[:, :, 0] = 1
    weights = torch.full((ROUTES, 32), 1 / 32, dtype=query.dtype, device=device)
    key = torch.zeros(
        source_capacity // 128, 128, 1, 128, dtype=query.dtype, device=device
    )
    key_flat = key.view(-1, 128)
    key_flat[:, 0] = -8
    key_flat[:TOPK, 0] = 4
    # Each query must select its newest visible token, including the partial
    # page that the stable-prefix MTP policy omits. Future rows score highest.
    key_flat[length - ROUTES : length, 0] = 16

    def vector(value):
        return torch.tensor([value], dtype=torch.int32, device=device)

    ids = torch.empty((ROUTES, TOPK), dtype=torch.int32, device=device)
    misses = torch.empty((1, 32768), dtype=torch.int32, device=device)
    return [
        weights,
        query,
        key,
        torch.arange(source_capacity // 128, dtype=torch.int32, device=device)[None],
        vector(ROUTES),
        vector(length),
        vector(length),
        vector(CAPACITY),
        vector(-2),
        vector(0),
        torch.full((1, source_capacity), -1, dtype=torch.int32, device=device),
        ids,
        torch.empty_like(ids),
        torch.empty(ROUTES, dtype=torch.int32, device=device),
        misses,
        torch.empty_like(misses),
        vector(0),
    ]


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "length", [16385, 64000], ids=["partial-16k-page", "serving-64k"]
)
def test_q4_random_vendor_causal_selection_and_attention(length):
    if not torch.npu.is_available():
        pytest.skip("NPU is required")
    args = _lim_case(length)
    gen = torch.Generator().manual_seed(20261028 + length)
    q = torch.randn((ROUTES, 32, 128), generator=gen).to(torch.bfloat16)
    keys = torch.randn((args[2].shape[0] * 128, 128), generator=gen).to(torch.bfloat16)
    weights = torch.rand((ROUTES, 32), generator=gen).to(torch.bfloat16)
    args[1].copy_(q)
    args[0].copy_(weights)
    args[2].copy_(keys.view(-1, 128, 1, 128))
    torch.ops.npu.fused_lightning_indexer_manage(*args, full_visible=True)
    vendor = torch_npu.npu_lightning_indexer(
        query=args[1],
        key=args[2],
        weights=args[0],
        actual_seq_lengths_query=args[4],
        actual_seq_lengths_key=args[5],
        block_table=args[3],
        layout_query="TND",
        layout_key="PA_BSND",
        sparse_count=TOPK,
        sparse_mode=3,
    )
    vendor = vendor[0] if isinstance(vendor, (tuple, list)) else vendor
    torch.npu.synchronize()
    actual = args[11].cpu().long()
    reference = vendor.cpu().view(ROUTES, TOPK).long()
    slots = args[12].cpu().long()
    count = int(args[16].item())
    assert 0 < count <= CAPACITY
    miss_sources = args[14].cpu()[0, :count].long()
    miss_slots = args[15].cpu()[0, :count].long()
    assert miss_slots.unique().numel() == count
    resident = torch.full((CAPACITY,), -1, dtype=torch.long)
    resident[miss_slots] = miss_sources
    payload = torch.randn((length, 576), generator=gen)
    attn_q = torch.randn((ROUTES, 4, 576), generator=gen)
    for route in range(ROUTES):
        visible = length - ROUTES + route + 1
        a, b = actual[route], reference[route]
        assert torch.all((a >= 0) & (a < visible))
        assert torch.all((b >= 0) & (b < visible))
        torch.testing.assert_close(resident[slots[route]], a, rtol=0, atol=0)
        # The FP32 score oracle describes the observed TopK boundary and ties;
        # it is diagnostic because the native BF16 reduction can round differently.
        scores = torch.relu(q[route].float() @ keys[:visible].float().T)
        scores = (scores * weights[route].float()[:, None]).sum(0)
        ranked = scores.topk(TOPK + 1).values
        cutoff, margin = float(ranked[TOPK - 1]), float(ranked[TOPK - 1] - ranked[TOPK])
        set_a, set_b = set(a.tolist()), set(b.tolist())
        selected_a, selected_b = payload[a], payload[b]
        scores_a = attn_q[route] @ selected_a.T / math.sqrt(576)
        scores_b = attn_q[route] @ selected_b.T / math.sqrt(576)
        out_a = torch.softmax(scores_a, dim=-1) @ selected_a[:, :512]
        out_b = torch.softmax(scores_b, dim=-1) @ selected_b[:, :512]
        diff = out_a - out_b
        print(
            "LIM_VENDOR_METRICS "
            + json.dumps(
                {
                    "length": length,
                    "route": route,
                    "intersection": len(set_a & set_b),
                    "topk": TOPK,
                    "fp32_boundary_margin": margin,
                    "fp32_boundary_ties": int((scores == cutoff).sum()),
                    "lim_below_fp32_cutoff": int((scores[a] < cutoff).sum()),
                    "vendor_below_fp32_cutoff": int((scores[b] < cutoff).sum()),
                    "lim_min_score_minus_cutoff": float(scores[a].min() - cutoff),
                    "vendor_min_score_minus_cutoff": float(scores[b].min() - cutoff),
                    "attention_max_abs": float(diff.abs().max()),
                    "attention_rms": float(diff.square().mean().sqrt()),
                }
            )
        )
        torch.testing.assert_close(out_a, out_b, rtol=0.01, atol=0.002)
