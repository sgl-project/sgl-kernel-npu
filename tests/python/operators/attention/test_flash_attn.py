"""Ascend 950 FlashAttention parity and independent FP32 attention checks."""

import math
from itertools import accumulate

import pytest
import torch

pytest.importorskip("torch_npu")
from sgl_kernel_npu.operators.attention import flash_attn, flash_attn_metadata
from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware


def _reference(q, k, v, q_lens, kv_lens, page_table, mask_mode):
    page_size = k.shape[1]
    group_size = q.shape[1] // k.shape[2]
    scale = q.shape[-1] ** -0.5
    outputs = []
    start = 0
    for q_len, kv_len, pages in zip(q_lens, kv_lens, page_table):
        indices = pages[: math.ceil(kv_len / page_size)]
        query = q[start : start + q_len].float().transpose(0, 1)
        key = k[indices].flatten(0, 1)[:kv_len].float().transpose(0, 1)
        value = v[indices].flatten(0, 1)[:kv_len].float().transpose(0, 1)
        key = key.repeat_interleave(group_size, dim=0)
        value = value.repeat_interleave(group_size, dim=0)
        scores = (query @ key.transpose(-1, -2)) * scale
        if mask_mode == 3:
            q_pos = torch.arange(q_len, device="cpu")[:, None]
            kv_pos = torch.arange(kv_len, device="cpu")[None, :]
            scores = scores.masked_fill(kv_pos > q_pos + kv_len - q_len, -torch.inf)
        outputs.append((scores.softmax(dim=-1) @ value).transpose(0, 1))
        start += q_len
    return torch.cat(outputs).to(q.dtype)


@pytest.mark.parametrize(
    "num_heads_q,num_heads_kv,head_dim,q_lens,kv_lens,mask_mode,return_lse,dtype",
    [
        pytest.param(
            24, 4, 256, (128,), (128,), 3, False, torch.bfloat16, id="qwen-tp1-prefill"
        ),
        pytest.param(
            12,
            2,
            256,
            (32, 7),
            (137, 77),
            3,
            True,
            torch.bfloat16,
            id="qwen-tp2-ragged-prefix",
        ),
        pytest.param(
            24,
            4,
            256,
            (1, 1),
            (257, 33),
            0,
            True,
            torch.bfloat16,
            id="qwen-tp1-decode-partial-pages",
        ),
        pytest.param(8, 2, 128, (1,), (65,), 0, False, torch.float16, id="fp16-decode"),
    ],
)
def test_flash_attn(
    impl_pair,
    num_heads_q,
    num_heads_kv,
    head_dim,
    q_lens,
    kv_lens,
    mask_mode,
    return_lse,
    dtype,
):
    if get_hardware().generation != Generation.ARCH35:
        pytest.skip("FlashAttention requires arch35")
    upstream = pytest.importorskip("cann_ops_transformer.ops")
    if not all(
        hasattr(upstream, name) for name in ("flash_attn", "flash_attn_metadata")
    ):
        pytest.skip("The CANN extension needs both FlashAttention APIs")
    device = torch.get_default_device()
    generator = torch.Generator(device="cpu").manual_seed(42)
    page_size = 128
    page_counts = [math.ceil(length / page_size) for length in kv_lens]
    total_pages = sum(page_counts)
    table = torch.zeros(
        (len(kv_lens), max(page_counts)), dtype=torch.int32, device="cpu"
    )
    start = 0
    for entry, count in zip(table, page_counts):
        entry[:count] = torch.arange(
            total_pages - start - 1, total_pages - start - count - 1, -1, device="cpu"
        )
        start += count
    q = torch.randn(
        (sum(q_lens), num_heads_q, head_dim),
        generator=generator,
        dtype=dtype,
        device="cpu",
    )
    kv_shape = (total_pages, page_size, num_heads_kv, head_dim)
    k = torch.randn(kv_shape, generator=generator, dtype=dtype, device="cpu")
    v = torch.randn(kv_shape, generator=generator, dtype=dtype, device="cpu")
    q_npu, k_npu, v_npu = (tensor.to(device) for tensor in (q, k, v))
    attributes = dict(
        cu_seqlens_q=torch.tensor(
            [0, *accumulate(q_lens)], dtype=torch.int32, device=device
        ),
        seqused_kv=torch.tensor(kv_lens, dtype=torch.int32, device=device),
        max_seqlen_q=max(q_lens),
        mask_mode=mask_mode,
        layout_q="TND",
        layout_kv="PA_BBND",
        layout_out="TND",
    )
    metadata_args = (num_heads_q, num_heads_kv, head_dim)
    metadata = flash_attn_metadata(*metadata_args, **attributes)
    direct_metadata = upstream.flash_attn_metadata(*metadata_args, **attributes)
    kwargs = dict(
        block_table=table.to(device),
        attn_mask=(
            torch.ones((2048, 2048), dtype=torch.int8, device=device).triu_(1)
            if mask_mode == 3
            else None
        ),
        softmax_scale=head_dim**-0.5,
        return_softmax_lse=return_lse,
        **attributes,
    )
    args = (q_npu, k_npu, v_npu)
    actual, lse = flash_attn(*args, metadata=metadata, impl=impl_pair[0], **kwargs)
    expected, expected_lse = upstream.flash_attn(
        *args, metadata=direct_metadata, **kwargs
    )
    # Consume the schedules and compare the tensors they produce.
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(lse.cpu(), expected_lse.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(
        actual.cpu(),
        _reference(q, k, v, q_lens, kv_lens, table, mask_mode),
        rtol=0.015,
        atol=0.008,
    )
    explicit, _ = flash_attn(
        *args, metadata=metadata, impl="cann_ops_transformer", **kwargs
    )
    torch.testing.assert_close(explicit.cpu(), actual.cpu(), rtol=0, atol=0)
