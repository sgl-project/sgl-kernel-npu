"""Synthetic V4.1 decode geometry from randgun/sglang@d4b9066231."""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.common import get_test_impls, require_test_impl
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

perf_shape = [(8, 64, 128, 288), (8, 64, 128, 0), (16, 64, 128, 0)]


def _require_decode(op):
    impl = get_test_impls()[0]
    require_test_impl(op, impl)
    if impl in ("auto", "flash_mla"):
        provider = pytest.importorskip("flash_mla")
        if not hasattr(
            getattr(provider, "fused_norm_rope_attn_rope_cast", None), "decode"
        ):
            pytest.skip("FlashMLA wheel lacks fused decode")


def generate_data(shape):
    rows, heads, topk, extra_width = shape
    torch.manual_seed(42)
    q = torch.randn(rows, heads, 512, dtype=torch.bfloat16)
    positions = torch.arange(rows, dtype=torch.int32) + 1
    angles = torch.randn(rows + 1, 32)
    cache = torch.empty(2, 128, 1, 528, dtype=torch.uint8)
    cache[..., :512] = (
        torch.randn(2, 128, 1, 512).to(torch.float8_e4m3fn).view(torch.uint8)
    )
    cache[..., 512:] = (torch.arange(16, dtype=torch.int32) % 3 + 124).to(torch.uint8)
    indices = (
        torch.arange(topk, dtype=torch.int32)[None, :] + positions[:, None] * 71
    ) % 256
    extra_indices = (indices + 37) % 256
    lengths = torch.full((rows,), topk, dtype=torch.int32)
    live = torch.ones(rows, dtype=torch.bool)
    if shape in perf_shape and not extra_width:
        live = None
    elif rows > 2:
        lengths[-2:] = 0
        indices[-2:] = -1
        live[-3] = False
    kwargs = dict(
        q=q,
        k_cache=cache,
        indices=indices[:, None],
        topk_length=lengths,
        positions=positions,
        cos_sin_cache=torch.cat((angles.cos(), angles.sin()), -1),
        softmax_scale=512**-0.5,
        live_rows=live,
    )
    if extra_width:
        extra = cache.clone()
        if extra_width == 288:
            extra = torch.randint(0, 256, (2, 128, 1, 288), dtype=torch.uint8)
            extra[..., 256:] = (
                torch.full((32,), 0.0625).to(torch.float8_e4m3fn).view(torch.uint8)
            )
        extra_lengths = torch.full_like(lengths, topk // 2)
        extra_lengths[-1] = 0
        kwargs.update(
            extra_k_cache=extra,
            extra_indices=extra_indices,
            extra_topk_length=extra_lengths,
            sinks=torch.randn(heads),
        )
    return kwargs


def _dequantize(result):
    out, sf = result
    assert out.dtype == torch.float8_e4m3fn and sf.dtype == torch.int16
    assert sf.stride(0) == 1 and out.size(-1) == 64 * sf.size(-1)
    scales = sf.cpu().contiguous().view(torch.uint8).float()
    values = out.view(torch.uint8).cpu().view(torch.float8_e4m3fn).float()
    return values * torch.exp2(scales - 127).repeat_interleave(32, -1)


@pytest.mark.parametrize(
    "shape,norm,groups",
    [
        pytest.param((8, 64, 128, 288), False, 8, id="v41-64h-window-fp4-extra"),
        pytest.param((8, 64, 128, 0), False, 8, id="window-8-no-mask"),
        pytest.param((16, 64, 128, 0), False, 8, id="window-16-aligned-no-mask"),
        pytest.param((1, 64, 128, 0), False, 8, id="v41-window-only"),
        pytest.param(
            (2, 64, 128, 0),
            False,
            4,
            id="window-64h-4-groups",
            marks=pytest.mark.extra_checks,
        ),
        pytest.param(
            (5, 128, 64, 528),
            True,
            8,
            id="extra-fp8-norm-tail",
            marks=pytest.mark.extra_checks,
        ),
    ],
)
def test_fused_flash_mla_decode(shape, norm, groups):
    from sgl_kernel_npu.operators.attention import fused_flash_mla_decode

    _require_decode(fused_flash_mla_decode)
    kwargs = generate_data(shape)
    kwargs.update(enable_q_norm=norm, rms_norm_eps=1e-4, n_wv_group=groups)
    # Compare decoded values across exponent boundaries, using FlashMLA's
    # sparse decode E4M3 tolerance (one mantissa step plus a small zero floor).
    executor = check_accuracy(
        fused_flash_mla_decode,
        kwargs=kwargs,
        result_transform=_dequantize,
        standard={"torch.float32": AccuracyStandard(1.1e-3, 1.01 / 8)},
    )
    out, sf = executor()
    rows, heads, dim = kwargs["q"].shape
    width = heads * dim // groups
    assert out.shape == (rows, groups, width)
    assert sf.shape == (rows, groups, width // 64)
    if shape[0] > 2 and kwargs["live_rows"] is not None:
        for t in (-3, -1):
            assert not out[t].view(torch.uint8).any()
            assert not sf[t].any()
        assert out[-2].view(torch.uint8).any()
    check_performance(executor, enable_perf=shape in perf_shape)


@pytest.mark.parametrize(
    "extra_width", [pytest.param(0, id="main-only"), pytest.param(288, id="fp4-extra")]
)
def test_fused_flash_mla_decode_dead_rows_and_padding(extra_width):
    from sgl_kernel_npu.operators.attention import fused_flash_mla_decode

    _require_decode(fused_flash_mla_decode)
    kwargs = generate_data((4, 64, 65, extra_width))
    indices = kwargs["indices"][:, 0]
    indices.fill_(-1)
    indices[:, -1] = 5  # Valid IDs outside the prefix must be ignored.
    indices[1, 1] = 1
    indices[3, 1] = 3
    kwargs["topk_length"].fill_(2)
    kwargs["positions"] = kwargs["positions"].to(torch.int64)[:, None]
    live_rows = kwargs["live_rows"].fill_(True)
    live_rows[3] = False
    kwargs["live_rows"] = live_rows[:, None]
    if extra_width:
        extra_indices = kwargs["extra_indices"][:, :33].contiguous()
        extra_indices.fill_(-1)
        extra_indices[:, -1] = 6
        extra_indices[2, 0] = 2
        kwargs["extra_indices"] = extra_indices
        kwargs["extra_topk_length"].fill_(2)

    executor = check_accuracy(
        fused_flash_mla_decode,
        kwargs=kwargs,
        result_transform=_dequantize,
        standard={"torch.float32": AccuracyStandard(1.1e-3, 1.01 / 8)},
    )
    out, sf = executor()
    # All holes in both prefixes and explicitly dead rows zero both outputs.
    # A nonempty prefix in either pool alone is sufficient for a live result.
    for t in range(4):
        active = t == 1 or (t == 2 and extra_width != 0)
        assert bool(out[t].view(torch.uint8).any()) == active
        assert bool(sf[t].any()) == active


@pytest.mark.extra_checks
def test_partial_extra_pool():
    from sgl_kernel_npu.operators.attention import fused_flash_mla_decode

    require_test_impl(fused_flash_mla_decode, "auto")
    kwargs = generate_data((1, 64, 128, 0))
    with pytest.raises(ValueError, match="provide extra"):
        fused_flash_mla_decode(**kwargs, extra_k_cache=kwargs["k_cache"])


@pytest.mark.parametrize(
    "extra_width",
    [pytest.param(0, id="main-only"), pytest.param(288, id="fp4-extra")],
)
def test_unused_cache_row_does_not_affect_reference(extra_width):
    from sgl_kernel_npu.operators.attention import fused_flash_mla_decode

    with torch.device("cpu"):
        data = generate_data((1, 64, 64, extra_width))
        data["indices"] = data["indices"][:, 0]
        data["indices"].fill_(-1)
        data["indices"][0, 0] = 1
        data["topk_length"].fill_(1)
        if extra_width:
            data["extra_indices"].fill_(-1)
            data["extra_indices"][0, 0] = 1
            data["extra_topk_length"].fill_(1)
        expected = fused_flash_mla_decode(**data, impl="torch_native")
        if extra_width:
            data["extra_k_cache"][0, 0, 0, 256] = 0x7F
        else:
            data["k_cache"][0, 0, 0, 0] = 0x7F
        actual = fused_flash_mla_decode(**data, impl="torch_native")
        assert torch.isfinite(_dequantize(actual)).all()
        for a, b in zip(actual, expected):
            assert torch.equal(
                a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
            )


def test_decode_cache_scale_boundaries():
    from sgl_kernel_npu.implementation.torch_native.attention.fused_flash_mla_decode import (
        _gather,
    )

    with torch.device("cpu"):
        cache = torch.zeros((1, 2, 1, 528), dtype=torch.uint8)
        cache[..., :512] = 0x38  # E4M3 one
        cache[0, 1, 0, 512:517] = torch.tensor([0, 1, 224, 225, 255])
        kv, _ = _gather(cache, torch.tensor([[1]]), torch.tensor([1]))
        assert kv[0, 0, :160:32].tolist() == [0, 2**-126, 2**97, 2**97, 2**97]


def test_decode_scale_one_changes_attention():
    from sgl_kernel_npu.operators.attention import fused_flash_mla_decode

    with torch.device("cpu"):
        data = generate_data((1, 64, 64, 0))
        data["q"].zero_()
        data["q"][..., 0] = 2.0**120
        cache = data["k_cache"].zero_()
        cache[..., 512:] = 127
        cache[0, 1, 0, 0] = 0x68  # E4M3 64
        cache[0, 2, 0, 32] = 0x38  # E4M3 one
        data["indices"].fill_(-1)
        data["indices"][0, 0, :2] = torch.tensor([1, 2], dtype=torch.int32)
        data["topk_length"].fill_(2)
        data["softmax_scale"] = 1.0
        # Direct FP8 output rounds both scales to zero. The two KV logits
        # are [0, 0] or [1, 0], so channel 32 exposes the second probability.
        for byte, expected in ((0, 0.5), (1, 0.28125)):
            cache[0, 1, 0, 512] = byte
            result = fused_flash_mla_decode(**data, impl="torch_native")
            assert (_dequantize(result)[..., 32] == expected).all()
