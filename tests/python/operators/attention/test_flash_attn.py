"""Ascend 950 FlashAttention accuracy and separate attention/schedule profiles."""

import math
import sys
from itertools import accumulate
from unittest.mock import Mock

import pytest
import torch

pytest.importorskip("torch_npu")
from sgl_kernel_npu.operators.attention import flash_attn, flash_attn_metadata
from sgl_kernel_npu.operators.utils.cann import detect_cann_version
from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware
from sgl_kernel_npu.operators.utils.registry import list_impls

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.common import get_skip_acc_check, get_test_impls, make_executor
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

# (local Q heads, KV heads, head dimension, Q lengths, KV lengths, dtype).
perf_shape = [
    (24, 4, 256, (128,), (128,), torch.bfloat16),
    (24, 4, 256, (1, 1), (257, 33), torch.bfloat16),
    (8, 2, 128, (1,), (65,), torch.float16),
]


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
    if not detect_cann_version().startswith("9.2."):
        pytest.skip("The CANN FlashAttention integration requires CANN 9.2.x")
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
    attributes = {
        "cu_seqlens_q": torch.tensor(
            [0, *accumulate(q_lens)], dtype=torch.int32, device=device
        ),
        "seqused_kv": torch.tensor(kv_lens, dtype=torch.int32, device=device),
        "max_seqlen_q": max(q_lens),
        "mask_mode": mask_mode,
        "layout_q": "TND",
        "layout_kv": "PA_BBND",
        "layout_out": "TND",
    }
    metadata_args = (num_heads_q, num_heads_kv, head_dim)
    selected_impl, _ = get_test_impls()
    metadata_impl = (
        selected_impl if selected_impl in list_impls(flash_attn_metadata) else "auto"
    )
    metadata = flash_attn_metadata(*metadata_args, impl=metadata_impl, **attributes)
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
    # Compare the public backends independently of the CANN parity check.
    executor = check_accuracy(
        flash_attn,
        args=args,
        kwargs=dict(metadata=metadata, **kwargs),
        standard={
            # Preserve the previous BF16 tolerance and use the shared FP16 default.
            "torch.bfloat16": AccuracyStandard(atol=0.008, rtol=0.015),
            # CANN and the reference use different FP32 reduction orders for LSE.
            "torch.float32": AccuracyStandard(atol=1e-3, rtol=1e-3),
        },
    )
    # Check opaque schedules through their consumer before profiling either API.
    checked = get_skip_acc_check() is not True
    if checked:
        direct_metadata = upstream.flash_attn_metadata(*metadata_args, **attributes)
        expected = upstream.flash_attn(*args, metadata=direct_metadata, **kwargs)
        for impl in ("auto", "cann_ops_transformer"):
            actual_metadata = flash_attn_metadata(
                *metadata_args, impl=impl, **attributes
            )
            actual = flash_attn(*args, metadata=actual_metadata, impl=impl, **kwargs)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            if not return_lse:
                torch.testing.assert_close(
                    actual[1],
                    torch.empty(0, dtype=torch.float32, device=device),
                    rtol=0,
                    atol=0,
                )

    # The attention executor reuses the prepared schedule. Only this second
    # executor measures schedule generation, which has no torch_native backend.
    metadata_executor = make_executor(
        flash_attn_metadata,
        args=metadata_args,
        kwargs=attributes,
        impl=metadata_impl,
        impl_ref="direct_cann_consumer",
        accuracy_checked=checked,
    )
    shape = (num_heads_q, num_heads_kv, head_dim, q_lens, kv_lens, dtype)
    check_performance(executor, enable_perf=shape in perf_shape)
    check_performance(metadata_executor, enable_perf=shape in perf_shape)


@pytest.mark.parametrize("impl", ["auto", "cann_ops_transformer"])
@pytest.mark.parametrize("operator", [flash_attn, flash_attn_metadata])
def test_flash_attn_cann_version(monkeypatch, operator, impl):
    if get_hardware().generation != Generation.ARCH35:
        pytest.skip("FlashAttention requires arch35")
    module = sys.modules[operator.__module__]
    backend = Mock()
    monkeypatch.setattr(module, "_cann_fn", backend)
    args = (24, 4, 256) if operator is flash_attn_metadata else (None, None, None)
    for version in ("9.1.0", "9.3.0", "9.20.0"):
        monkeypatch.setattr(module, "detect_cann_version", Mock(return_value=version))
        with pytest.raises(RuntimeError, match=r"requires CANN 9\.2\.x"):
            operator(*args, impl=impl)
    backend.assert_not_called()
    monkeypatch.setattr(module, "detect_cann_version", lambda: "9.2.1")
    assert operator(*args, impl=impl) is backend.return_value
    backend.assert_called_once()


@pytest.mark.parametrize("layout_kv", ["PA_BBND", "PA_BNBD"])
def test_flash_attn_torch_native(layout_kv):
    if get_skip_acc_check():
        pytest.skip("Independent numerical checks disabled by --skip-acc-check")
    if get_hardware().generation != Generation.ARCH35:
        pytest.skip("FlashAttention requires arch35")
    # Logical keys [0, 1, 2] span pages [1, 0]. The last slot is padding.
    q = torch.tensor([[[1], [-1]], [[1], [-1]]], dtype=torch.float16)
    k = torch.tensor([2, 99, 0, 1], dtype=q.dtype).reshape(2, 2, 1, 1)
    v = torch.tensor([4, 99, 1, 2], dtype=q.dtype).reshape_as(k)
    if layout_kv == "PA_BNBD":
        k, v = k.transpose(1, 2), v.transpose(1, 2)
    kwargs = {
        "block_table": torch.tensor([[1, 0]], dtype=torch.int32),
        "cu_seqlens_q": torch.tensor([0, 2], dtype=torch.int32),
        "cu_seqlens_kv": torch.tensor([0, 3], dtype=torch.int32),
        "layout_q": "TND",
        "layout_out": "TND",
        "layout_kv": layout_kv,
        "softmax_scale": math.log(2),
        "mask_mode": 3,
        "impl": "torch_native",
    }
    output, lse = flash_attn(q, k, v, return_softmax_lse=True, **kwargs)
    # With one prefix token, head 0 has weights [1, 2] then [1, 2, 4].
    # Head 1 has their reciprocals.
    expected = q.new_tensor([[[5 / 3], [4 / 3]], [[3], [12 / 7]]])
    torch.testing.assert_close(output, expected)
    torch.testing.assert_close(
        lse, torch.tensor([[3.0, 7.0], [1.5, 1.75]], dtype=torch.float32).log()
    )
    _, placeholder = flash_attn(q, k, v, **kwargs)
    torch.testing.assert_close(placeholder, torch.empty(0, dtype=torch.float32))
