# BSD 3-Clause License
# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

"""Ascend 950 sparse MLA with a shared paged BF16 [latent | RoPE] cache."""

import pytest
import sgl_kernel_npu  # noqa: F401  Register the bundled vendor before torch_npu.
import torch


PAGE, LATENT, ROPE, TOPK = 128, 512, 64, 2048
SCALE = 192**-0.5
TAILS = (1, 16, 31, 32, 33, 63, 64, 65, 127, 128, 129, 300, 2048, 4097)


@pytest.fixture(scope="module")
def device():
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name():
        pytest.skip("Packed BF16 sparse flash attention requires Ascend 950")
    return torch.device("npu", torch.npu.current_device())


def _inputs(device, heads, lengths, *, selected=None, mode=3, lse=False):
    """One query per request, with independently permuted pages and sparse IDs."""
    gen = torch.Generator().manual_seed(20261224)
    batch = len(lengths)
    width = (max(lengths) + PAGE - 1) // PAGE
    pages = batch * width
    table = torch.randperm(pages, generator=gen, dtype=torch.int32).view(batch, width)
    indices = torch.full((batch, 1, TOPK), -1, dtype=torch.int32)
    query = torch.randn(batch, heads, LATENT + ROPE, generator=gen).bfloat16()
    cache = torch.randn(pages, PAGE, 1, LATENT + ROPE, generator=gen).bfloat16()

    # Compute on CPU before splitting either operand. Select the last valid
    # token even when top-k samples only part of a long sequence.
    expected = torch.zeros(batch, heads, LATENT, dtype=torch.float32)
    expected_lse = torch.full((batch, heads), -torch.inf, dtype=torch.float32)
    for i, length in enumerate(lengths):
        count = min(length, TOPK) if selected is None else selected[i]
        if count == 0:
            continue
        indices[i, 0, 0] = length - 1
        indices[i, 0, 1:count] = torch.randperm(length - 1, generator=gen)[: count - 1]
        ids = indices[i, 0, :count].long()
        rows = cache[table[i, ids // PAGE].long(), ids % PAGE, 0].float()
        scores = (query[i].float() @ rows.T) * SCALE
        expected[i] = scores.softmax(dim=-1) @ rows[:, :LATENT]
        expected_lse[i] = scores.logsumexp(dim=-1)

    args = dict(
        query=query[..., :LATENT].contiguous().to(device),
        query_rope=query[..., LATENT:].contiguous().to(device),
        sparse_indices=indices.to(device),
        scale_value=SCALE,
        block_table=table.to(device),
        actual_seq_lengths_query=torch.arange(1, batch + 1, dtype=torch.int32).to(device),
        actual_seq_lengths_kv=torch.tensor(lengths, dtype=torch.int32).to(device),
        sparse_block_size=1,
        layout_query="TND",
        layout_kv="PA_BSND",
        sparse_mode=mode,
        attention_mode=2,
        return_softmax_lse=lse,
    )
    return args, cache.to(device), expected, expected_lse


def _call(args, key, key_rope=None):
    result = torch.ops.npu.sgl_sparse_flash_attention(
        **args, key=key, value=key, key_rope=key_rope
    )
    return tuple(t.cpu() for t in result)


def _check_paged(device, heads, lengths, **kwargs):
    args, packed, expected, expected_lse = _inputs(device, heads, lengths, **kwargs)
    split = _call(
        args, packed[..., :LATENT].contiguous(), packed[..., LATENT:].contiguous()
    )
    actual = _call(args, packed)
    for got, ref in zip(actual, split):
        torch.testing.assert_close(got, ref, rtol=0, atol=0)

    out, maximum, total = actual
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out.float(), expected, atol=0.004, rtol=0.03)
    assert maximum.dtype == total.dtype == torch.float32
    if args["return_softmax_lse"]:
        assert maximum.shape == total.shape == (1, len(lengths), heads)
        lse = (maximum + total.log()).squeeze(0)
        torch.testing.assert_close(lse, expected_lse, atol=0.005, rtol=0.001)
    else:
        assert maximum.numel() == total.numel() == 0


@pytest.mark.parametrize("heads", [8, 16, 32, 64])
@pytest.mark.parametrize("lse", [False, True])
def test_paged_bf16_tails(device, heads, lse):
    _check_paged(device, heads, TAILS, lse=lse)


def test_paged_bf16_long_context(device):
    _check_paged(device, 8, [32768], mode=0)


def test_paged_bf16_graph_replay(device):
    # A previously nonempty row must not retain its output across replays.
    args, cache, _, _ = _inputs(device, 16, [257, 257], mode=0, lse=True)

    def run():
        return torch.ops.npu.sgl_sparse_flash_attention(**args, key=cache, value=cache)

    run()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out, maximum, total = run()
    for counts in ([129, 0], [0, 1], [257, 128]):
        # _inputs uses the same seed for query, cache and page table each time.
        updated, _, ref, ref_lse = _inputs(
            device, 16, [257, 257], selected=counts, mode=0, lse=True
        )
        args["sparse_indices"].copy_(updated["sparse_indices"])
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(out.cpu().float(), ref, atol=0.004, rtol=0.03)
        lse = (maximum.cpu() + total.cpu().log()).squeeze(0)
        torch.testing.assert_close(lse, ref_lse, atol=0.005, rtol=0.001)


@pytest.mark.parametrize("heads", [8, 64])
@pytest.mark.parametrize("lse", [False, True])
def test_paged_bf16_padded_selection(device, heads, lse):
    # A local DCP shard may have fewer valid sparse IDs than its KV length.
    selected = [0, 1, 127, 128, 129, 257]
    _check_paged(
        device, heads, [512] * len(selected), selected=selected, mode=0, lse=lse
    )


@pytest.mark.parametrize("mode", [0, 3])
def test_paged_bf16_prefill(device, mode):
    # Two chunks in TND. Query offsets are cumulative, KV lengths are per request.
    heads = 8
    q_lengths = [5, 33]
    lengths = [130, 257]
    owner = torch.repeat_interleave(torch.arange(2), torch.tensor(q_lengths))
    visible = [n - m + j + 1 for n, m in zip(lengths, q_lengths) for j in range(m)]
    args, cache, _, _ = _inputs(device, heads, lengths, mode=mode, lse=True)
    gen = torch.Generator().manual_seed(123)
    query = torch.randn(len(owner), heads, LATENT + ROPE, generator=gen).bfloat16()
    ids = torch.full((len(owner), 1, TOPK), -1, dtype=torch.int32)
    rows = cache.cpu().squeeze(2)
    table = args["block_table"].cpu().long()
    expected, lses = [], []
    for i, limit in enumerate(visible):
        indices = torch.randperm(limit, generator=gen)
        ids[i, 0, :limit] = indices
        keys = rows[table[owner[i], indices // PAGE], indices % PAGE].float()
        scores = query[i].float() @ keys.T * SCALE
        expected.append(scores.softmax(-1) @ keys[:, :LATENT])
        lses.append(scores.logsumexp(-1))
    args.update(
        query=query[..., :LATENT].contiguous().to(device),
        query_rope=query[..., LATENT:].contiguous().to(device),
        sparse_indices=ids.to(device),
        actual_seq_lengths_query=torch.tensor(q_lengths).cumsum(0).int().to(device),
    )
    ref = _call(args, cache[..., :LATENT].contiguous(), cache[..., LATENT:].contiguous())
    out, maximum, total = _call(args, cache)
    for got, split in zip((out, maximum, total), ref):
        torch.testing.assert_close(got, split, rtol=0, atol=0)
    torch.testing.assert_close(out.float(), torch.stack(expected), atol=0.004, rtol=0.03)
    torch.testing.assert_close(
        (maximum + total.log()).squeeze(0), torch.stack(lses), atol=0.005, rtol=0.001
    )


def test_split_bf16_tnd_kv(device):
    # Dense TND KV remains a split-only layout. Restore logical page order.
    args, cache, expected, expected_lse = _inputs(device, 8, [257], mode=0, lse=True)
    table = args.pop("block_table")
    rows = cache.index_select(0, table[0].long()).flatten(0, 1)[:257]
    args["layout_kv"] = "TND"
    out, maximum, total = _call(
        args, rows[..., :LATENT].contiguous(), rows[..., LATENT:].contiguous()
    )
    torch.testing.assert_close(out.float(), expected, atol=0.004, rtol=0.03)
    torch.testing.assert_close(
        (maximum + total.log()).squeeze(0), expected_lse, atol=0.005, rtol=0.001
    )


@pytest.mark.parametrize(
    "invalid, error",
    [
        ("separate_value", "same contiguous"),
        ("noncontiguous", "same contiguous"),
        ("missing_query_rope", "requires query_rope"),
        ("extra_key_rope", "no key_rope"),
        ("indices_dtype", "sparse_indices must be int32"),
        ("rope_dtype", "query_rope dtype must match"),
        ("sparse_block_size", "workspace query failed"),
        ("heads", "workspace query failed"),
    ],
)
def test_invalid_packed_bf16(device, invalid, error):
    heads = 4 if invalid == "heads" else 8
    args, cache, _, _ = _inputs(device, heads, [129])
    args.update(key=cache, value=cache)
    if invalid == "separate_value":
        args["value"] = cache.clone()
    elif invalid == "noncontiguous":
        strided = cache.transpose(0, 1).contiguous().transpose(0, 1)
        assert not strided.is_contiguous()
        args["key"] = args["value"] = strided
    elif invalid == "missing_query_rope":
        args["query_rope"] = None
    elif invalid == "extra_key_rope":
        args["key_rope"] = cache[..., LATENT:].contiguous()
    elif invalid == "indices_dtype":
        args["sparse_indices"] = args["sparse_indices"].long()
    elif invalid == "rope_dtype":
        args["query_rope"] = args["query_rope"].half()
    elif invalid == "sparse_block_size":
        args["sparse_block_size"] = 2
    with pytest.raises(RuntimeError, match=error):
        torch.ops.npu.sgl_sparse_flash_attention(**args)
