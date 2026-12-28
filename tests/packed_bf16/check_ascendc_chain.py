"""Exercise both cache writers, paged decode and optional SFA on the same pages."""

import argparse

import sgl_kernel_npu
import torch
from check_ascendc_prolog import make_inputs
from sgl_kernel_npu.operators.attention import (
    packed_kv_rmsnorm_rope_cache,
    packed_mla_decode,
    packed_mla_prolog,
    sparse_flash_attention,
)


def check_chain(*, check_sfa=False):
    # Nonconsecutive pages, the first writer fills prefix rows and the second
    # writer appends one token per request at a page boundary and in a tail.
    lengths = [129, 17]
    scale = 256**-0.5
    ids = torch.tensor([[3, 0], [2, -1]], dtype=torch.int32)
    table = ids.npu()
    cache = torch.zeros((4, 128, 1, 576), dtype=torch.bfloat16, device="npu")
    slots = torch.cat((torch.arange(128) + 3 * 128, torch.arange(16) + 2 * 128))
    gen = torch.Generator().manual_seed(23)
    x = torch.randn((144, 1, 1, 576), generator=gen).bfloat16().npu()
    gamma = torch.ones(512, dtype=x.dtype, device=x.device)
    cos = torch.ones((144, 1, 1, 64), dtype=x.dtype, device=x.device)
    sin = torch.zeros_like(cos)
    alias, _, _ = packed_kv_rmsnorm_rope_cache(x, gamma, cos, sin, slots.npu(), cache)
    assert alias.data_ptr() == cache.data_ptr()

    inputs = make_inputs(2)
    split = {k: t for k, t in inputs.items() if isinstance(t, torch.Tensor)}
    del split["kr_cache"]
    split["kv_cache"] = cache
    split["cache_index"] = torch.tensor([0, 2 * 128 + 16], dtype=torch.int64, device="npu")
    q, qr, _, _ = packed_mla_prolog(**split, impl="ascendc")
    out = packed_mla_decode(q[:, None], qr[:, None], cache, table, lengths, scale)
    if check_sfa:
        # Select every visible token to give both readers the same CPU reference.
        indices = torch.full((len(lengths), 1, 2048), -1, dtype=torch.int32)
        for i, length in enumerate(lengths):
            indices[i, 0, :length] = torch.arange(length, dtype=torch.int32)
        sparse_out, _, _ = sparse_flash_attention(
            q, cache, cache, indices.npu(), scale,
            query_rope=qr,
            block_table=table,
            actual_seq_lengths_query=torch.arange(1, len(lengths) + 1, dtype=torch.int32).npu(),
            actual_seq_lengths_kv=torch.tensor(lengths, dtype=torch.int32).npu(),
            layout_query="TND",
            layout_kv="PA_BSND",
            impl="ascendc",
        )
        assert sparse_out.shape == q.shape
    rows = cache.cpu().float()
    queries = torch.cat((q.cpu(), qr.cpu()), -1).float()
    for i, length in enumerate(lengths):
        pos = torch.arange(length)
        keys = rows[ids[i, pos // 128].long(), pos % 128, 0]
        assert torch.all(keys.abs().sum(1) > 0), "missing prefix or new token"
        ref = torch.softmax((queries[i] @ keys.T) * scale, -1) @ keys[:, :512]
        torch.testing.assert_close(out[i, 0].float().cpu(), ref, atol=0.02, rtol=0.02)
        if check_sfa:
            torch.testing.assert_close(sparse_out[i].float().cpu(), ref, atol=0.02, rtol=0.02)
    assert rows[1].count_nonzero() == 0
    print("PASS shared KV allocation, two writers, nonconsecutive pages and decode")
    if check_sfa:
        print("PASS sparse flash attention on the same packed BF16 cache")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--sfa", action="store_true", help="Check SFA against the same CPU reference")
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    torch.set_num_threads(2)
    check_chain(check_sfa=args.sfa)
