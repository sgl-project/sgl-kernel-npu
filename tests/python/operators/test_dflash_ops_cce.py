import pytest
import torch
import torch_npu  # noqa: F401
import sgl_kernel_npu  # noqa: F401
from sgl_kernel_npu.operators.mem_cache.cache_locations import (
    cache_loc_assign,
    cache_loc_update,
)
from sgl_kernel_npu.operators.speculative.dflash_ops import (
    dflash_selector_walk,
    vocab_topk,
)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "num_rows,vocab_size,k",
    [
        (1, 248320, 16),
        (7, 248320, 16),      # bs=1 split-V
        (28, 248320, 16),     # bs=4 split-V
        (56, 248320, 16),     # bs=8 single-stage
        (112, 124160, 16),    # bs=16 TP=2
        (7, 62080, 16),       # bs=1 TP=4
        (5, 4097, 8),         # tail tile + non-power-of-two V
        (4, 128, 32),         # tiny V
    ],
)
def test_vocab_topk_parity(dtype, num_rows, vocab_size, k):
    torch.manual_seed(42)
    x = torch.randn(num_rows, vocab_size, dtype=dtype, device="npu")
    ref_v, ref_i = torch.topk(x, k, dim=-1)
    out_v, out_i = vocab_topk(x, k, impl="cce")
    assert out_v.dtype == dtype
    assert out_i.dtype == torch.int64
    assert torch.equal(out_v, ref_v), f"val mismatch max={(out_v - ref_v).abs().max()}"
    # For tied values in bf16/fp16, verify values match identically and indices map to identical values
    gathered = torch.gather(x, -1, out_i)
    assert torch.equal(gathered, out_v)
    if dtype == torch.float32:
        assert torch.equal(out_i, ref_i)


def test_vocab_topk_ties_and_all_zeros():
    x = torch.zeros(7, 248320, dtype=torch.bfloat16, device="npu")
    out_v, out_i = vocab_topk(x, 16, impl="cce")
    assert torch.equal(out_v, torch.zeros(7, 16, dtype=torch.bfloat16, device="npu"))
    expected_ids = torch.arange(16, dtype=torch.int64, device="npu").unsqueeze(0).expand(7, -1)
    assert torch.equal(out_i, expected_ids)

    # Adversarial strictly increasing values across 248K
    inc = torch.arange(248320, dtype=torch.float32, device="npu").unsqueeze(0).expand(3, -1).contiguous()
    ref_v, ref_i = torch.topk(inc, 16, dim=-1)
    out_v, out_i = vocab_topk(inc, 16, impl="cce")
    assert torch.equal(out_v, ref_v)
    assert torch.equal(out_i, ref_i)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("bs", [1, 4, 8, 16, 32])
@pytest.mark.parametrize("mode", ["greedy", "sample", "mixed"])
def test_dflash_selector_walk_parity(dtype, bs, mode):
    torch.manual_seed(123)
    slots, top_k = 7, 16
    scores = torch.randn(bs, slots, top_k, top_k, dtype=dtype, device="npu")
    cand_ids = torch.randint(0, 248320, (bs, slots, top_k), dtype=torch.int64, device="npu")
    uniforms = torch.rand(bs, slots, dtype=torch.float32, device="npu")
    temps = torch.empty(bs, dtype=torch.float32, device="npu").uniform_(0.5, 1.5)
    if mode == "greedy":
        greedy = torch.ones(bs, dtype=torch.bool, device="npu")
    elif mode == "sample":
        greedy = torch.zeros(bs, dtype=torch.bool, device="npu")
    else:
        greedy = (torch.arange(bs, device="npu") % 2) == 0

    # Reference PyTorch implementation (exact match to SGLang CandidateSelector.sample_path)
    t_view = temps.view(-1, 1)
    init_p = torch.softmax(scores[:, 0, 0].float() / t_view, dim=-1)
    init_idx = uniforms[:, :1].ge(init_p.cumsum(dim=-1)).sum(dim=-1).clamp_max(top_k - 1)
    trans_p = torch.softmax(scores[:, 1:].float() / t_view[:, :, None, None], dim=-1)
    lmaps = uniforms[:, 1:, None, None].ge(trans_p.cumsum(dim=-1)).sum(dim=-1).clamp_max(top_k - 1)
    init_idx = torch.where(greedy, scores[:, 0, 0].argmax(dim=-1), init_idx)
    lmaps = torch.where(greedy[:, None, None], scores[:, 1:].argmax(dim=-1), lmaps)
    idx = init_idx
    path = [idx]
    for e in range(slots - 1):
        idx = lmaps[:, e].gather(-1, idx[:, None])[:, 0]
        path.append(idx)
    path_idx = torch.stack(path, dim=1)
    ref_tok = cand_ids.gather(-1, path_idx.unsqueeze(-1))[:, :, 0]
    realized = trans_p.gather(2, path_idx[:, :-1, None, None].expand(-1, -1, 1, top_k))[:, :, 0]
    ref_q = torch.cat((init_p.unsqueeze(1), realized), dim=1)
    ref_q = torch.where(
        greedy[:, None, None],
        torch.nn.functional.one_hot(path_idx, top_k).float(),
        ref_q,
    )

    out_tok, out_q = dflash_selector_walk(scores, cand_ids, uniforms, temps, greedy, impl="cce")
    assert torch.equal(out_tok, ref_tok)
    assert torch.allclose(out_q, ref_q, atol=1e-4, rtol=1e-4), f"max_diff={(out_q - ref_q).abs().max()}"


@pytest.mark.parametrize("req_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("bs", [1, 4, 16, 64])
@pytest.mark.parametrize("variable", [False, True])
def test_cache_loc_update_and_assign_parity(req_dtype, bs, variable):
    torch.manual_seed(7)
    pool_rows, row_width = 128, 4096
    token_pool = torch.randint(0, 100000, (pool_rows, row_width), dtype=torch.int32, device="npu")
    req_idx = torch.randperm(pool_rows, device="npu")[:bs].to(req_dtype)
    start = torch.randint(0, 2000, (bs,), dtype=torch.int64, device="npu")
    lens = (
        torch.randint(1, 33, (bs,), dtype=torch.int64, device="npu")
        if variable
        else torch.full((bs,), 8, dtype=torch.int64, device="npu")
    )
    end = start + lens
    total = int(lens.sum().item())

    out_cce = torch.empty(total, dtype=torch.int32, device="npu")
    out_ref = torch.empty(total, dtype=torch.int32, device="npu")
    cache_loc_update(req_idx, token_pool, start, end, out_cce, impl="cce")
    cache_loc_update(req_idx, token_pool, start, end, out_ref, impl="torch_native")
    assert torch.equal(out_cce, out_ref)

    src_vals = torch.randint(0, 100000, (total,), dtype=torch.int32, device="npu")
    pool_cce = token_pool.clone()
    pool_ref = token_pool.clone()
    cache_loc_assign(req_idx, pool_cce, start, end, src_vals, impl="cce")
    cache_loc_assign(req_idx, pool_ref, start, end, src_vals, impl="torch_native")
    assert torch.equal(pool_cce, pool_ref)
