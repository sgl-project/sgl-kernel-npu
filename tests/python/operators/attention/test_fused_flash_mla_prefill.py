"""Synthetic V4.1 prefill geometry from randgun/sglang#163."""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.common import get_test_impls, require_test_impl
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

perf_shape = [(64, 64, 1024, 640)]


def generate_data(shape, with_sinks, norm, prefix):
    rows, heads, kv_rows, topk = shape
    torch.manual_seed(42)
    q = torch.randn(rows, heads, 512, dtype=torch.bfloat16)
    if norm:
        head_scale = (torch.arange(heads) % 4 + 1).float() / 2
        q = (q.float() * head_scale[None, :, None]).bfloat16()
    kv = torch.randn(kv_rows, 1, 512, dtype=torch.bfloat16)
    positions = torch.arange(rows, dtype=torch.int64) + 1
    angles = torch.randn(rows + 1, 32)
    indices = (
        (torch.arange(topk, dtype=torch.int32)[None, :] + positions[:, None] * 17)
        .remainder(kv_rows)
        .to(torch.int32)
    )
    # Window and compressed sparse indices may contain interspersed holes.
    indices[:, 1::7] = -1
    indices[:, 5::11] = kv_rows
    indices[-2].fill_(-1)
    kwargs = dict(
        q=q,
        kv=kv,
        indices=indices,
        positions=positions,
        cos_sin_cache=torch.cat((angles.cos(), angles.sin()), dim=-1),
        softmax_scale=512**-0.5,
        sinks=torch.randn(heads) if with_sinks else None,
        enable_q_norm=norm,
        rms_norm_eps=1e-4,
    )
    if with_sinks:
        dead_rows = torch.zeros(rows, dtype=torch.bool)
        dead_rows[-1] = True  # Padding metadata can suppress an otherwise valid row.
        kwargs["dead_rows"] = dead_rows[:, None] if prefix else dead_rows
    if prefix:
        lengths = torch.full((rows,), topk, dtype=torch.int32)
        lengths[::2] = topk // 2 + 1
        lengths[0] = 0
        kwargs.update(
            indices=indices[:, None],
            topk_length=lengths[:, None],
            positions=positions[:, None],
            n_wv_group=16,
        )
    return kwargs


def _dequantize(result):
    out, sf = result
    assert out.dtype == torch.float8_e4m3fn and sf.dtype == torch.int16
    assert out.device == sf.device
    assert out.is_contiguous()
    assert sf.shape == (*out.shape[:-1], out.size(-1) // 64)
    pitch = (out.size(0) + 15) // 16 * 16
    assert sf.stride() == (1, pitch * sf.size(-1), pitch)
    values = out.view(torch.uint8).cpu().view(torch.float8_e4m3fn).float()
    scales = sf.cpu().contiguous().view(torch.uint8).float()
    return values * torch.exp2(scales - 127).repeat_interleave(32, dim=-1)


@pytest.mark.parametrize(
    "shape,with_sinks,norm,prefix",
    [
        # DSV4.1 C4 and SWA geometry (64 heads, window=128, index_topk=512).
        pytest.param((64, 64, 1024, 640), True, False, False, id="v41-c4-plus-swa"),
        pytest.param((8, 64, 256, 128), False, False, False, id="v41-swa-only"),
        pytest.param(
            (5, 128, 257, 130),
            True,
            True,
            True,
            id="128-heads-norm-prefix-and-index-tail",
            marks=pytest.mark.extra_checks,
        ),
    ],
)
def test_fused_flash_mla_prefill(shape, with_sinks, norm, prefix):
    from sgl_kernel_npu.operators.attention import fused_flash_mla_prefill

    require_test_impl(fused_flash_mla_prefill, get_test_impls()[0])
    kwargs = generate_data(shape, with_sinks, norm, prefix)
    # FlashMLA's fused prefill test uses an E4M3 mantissa-step tolerance.
    # Decode both outputs to compare values across power-of-two scale boundaries.
    executor = check_accuracy(
        fused_flash_mla_prefill,
        kwargs=kwargs,
        result_transform=_dequantize,
        standard={"torch.float32": AccuracyStandard(atol=1.1e-3, rtol=1.01 / 8)},
    )
    out, sf = executor()
    rows, heads, _, _ = shape
    groups = kwargs.get("n_wv_group", 8)
    assert out.shape == (rows, groups, heads * 512 // groups)
    assert sf.shape == (rows, groups, heads * 8 // groups)
    assert out.device == kwargs["q"].device
    data = out.view(torch.uint8).cpu()
    scales = sf.cpu()
    # The all-masked row is not explicitly marked dead, so the provider's
    # max_logits sentinel must clear both outputs even when sinks are enabled.
    assert not data[-2].any() and not scales[-2].any()
    if with_sinks:
        assert not data[-1].any() and not scales[-1].any()
    if prefix:
        assert not data[0].any() and not scales[0].any()
    assert data[1].any()
    check_performance(executor, enable_perf=shape in perf_shape)


@pytest.mark.extra_checks
def test_single_key_inverse_rope_and_scale_packing():
    from sgl_kernel_npu.operators.attention import fused_flash_mla_prefill

    require_test_impl(fused_flash_mla_prefill, get_test_impls()[0])
    torch.manual_seed(42)
    # Four exact scales repeat across 32-channel groups. With only one
    # selected KV, attention is identity and inverse RoPE is a quarter turn.
    powers = (torch.arange(16) % 4 - 2).float()
    value = torch.exp2(powers).repeat_interleave(32)
    kv = torch.stack((value, -value)).reshape(2, 1, 512).bfloat16()
    table = torch.cat((torch.zeros(1, 32), torch.ones(1, 32)), dim=-1)
    kwargs = dict(
        q=torch.randn(1, 64, 512, dtype=torch.bfloat16),
        kv=kv,
        indices=torch.tensor([[-1, 0, 2]], dtype=torch.int32),
        positions=torch.zeros(1, dtype=torch.int32),
        cos_sin_cache=table,
        softmax_scale=512**-0.5,
    )
    executor = check_accuracy(
        fused_flash_mla_prefill, kwargs=kwargs, result_transform=_dequantize
    )
    out, sf = executor()
    # Use the exact BF16 value supplied to attention. Device exp2 may
    # differ by one FP32 ULP before the input is rounded to BF16.
    expected = kv[0, 0].cpu().float()
    expected[-63::2].neg_()
    assert torch.equal(_dequantize((out, sf)), expected.repeat(64).reshape(1, 8, 4096))
    # 2**(p-8) is the smallest power-of-two scale that keeps 2**p in E4M3.
    exponent_bytes = (powers.cpu() - 8 + 127).to(torch.uint8)
    assert torch.equal(
        sf.cpu().contiguous().view(torch.uint8),
        exponent_bytes.repeat(64).reshape(1, 8, 128),
    )
