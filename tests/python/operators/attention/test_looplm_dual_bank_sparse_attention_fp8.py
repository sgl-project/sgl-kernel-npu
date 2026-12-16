"""GLM-5.4 looplm_dual_bank_sparse_attention fp8 KV accuracy tests (arch35 only)."""

import pytest
import torch
from sgl_kernel_npu.operators.attention import looplm_dual_bank_sparse_attention
from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

from tests.python.operators.attention.test_looplm_dual_bank_sparse_attention import (
    CCE_DIMS,
    _to_npu,
    generate_dual_bank_data,
)
from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.standards import AccuracyStandard

pytestmark = pytest.mark.skipif(
    get_hardware().generation != Generation.ARCH35,
    reason="looplm_dual_bank_sparse_attention targets arch35 only",
)

FP8_RECORD_BYTES = 656
FP8_LATENT = 512
FP8_ROPE_BYTES = 128
FP8_SCALE_OFF = 640
FP8_MAX = 448.0

# The kernel dequantizes to bf16 and the reference dequantizes in fp32 before
# the same bf16 casts, so the same bound as the bf16 kernel applies.
_STD_FP8 = {
    "torch.float32": AccuracyStandard(atol=1e-3, rtol=1e-3),
    "torch.bfloat16": AccuracyStandard(atol=2e-2, rtol=2e-2),
}
# fp8 -> bf16 kernel vs the bf16 kernel on the same data: per-element E4M3 has
# a 3-bit mantissa (~6% worst case) and attention averages many candidates.
_STD_QUANT = {"torch.bfloat16": AccuracyStandard(atol=5e-2, rtol=5e-2)}
# GLM-5.4 production shapes plus page/tile and masking edge cases.
_CFGS = [
    pytest.param(
        dict(q_lens=[2, 1], kv_lens=[3000, 2600], page_size=128, **CCE_DIMS),
        id="glm54-decode-b2",
    ),
    pytest.param(
        dict(q_lens=[1, 1, 1], kv_lens=[2048, 128, 1], page_size=128, **CCE_DIMS),
        id="kv-shorter-than-topk",
    ),
    pytest.param(
        dict(q_lens=[4, 2], kv_lens=[300, 129], page_size=64, **CCE_DIMS), id="page-64"
    ),
    pytest.param(
        dict(q_lens=[3], kv_lens=[3], page_size=128, **CCE_DIMS),
        id="window-crosses-start",
    ),
    pytest.param(
        dict(
            q_lens=[2, 2],
            kv_lens=[500, 400],
            page_size=128,
            mask_all_rows=(1, 2),
            **CCE_DIMS,
        ),
        id="masked-rows",
    ),
    pytest.param(
        dict(
            q_lens=[2, 1], kv_lens=[3000, 2600], page_size=128, pad_rows=2, **CCE_DIMS
        ),
        id="padded-batch",
    ),
    pytest.param(
        dict(
            q_lens=[2, 1],
            kv_lens=[3000, 2600],
            page_size=128,
            separate_current_table=True,
            **CCE_DIMS,
        ),
        id="separate-block-tables",
    ),
    pytest.param(
        dict(
            q_lens=[1] * 8,
            kv_lens=[4096, 3000, 2049, 1025, 300, 129, 128, 1],
            page_size=128,
            **CCE_DIMS,
        ),
        id="glm54-batch8-mixed",
    ),
    pytest.param(
        dict(q_lens=[2, 1], kv_lens=[70, 33], page_size=1, **CCE_DIMS), id="page-1"
    ),
    pytest.param(
        dict(q_lens=[2, 2], kv_lens=[8193, 4097], page_size=128, **CCE_DIMS),
        id="kv-tail-page",
    ),
    pytest.param(
        dict(q_lens=[16], kv_lens=[6000], page_size=128, **CCE_DIMS),
        id="glm54-prefill-16",
    ),
    pytest.param(
        dict(
            q_lens=[2, 1],
            kv_lens=[3000, 2600],
            page_size=128,
            seed=1,
            profile="outlier",
            **CCE_DIMS,
        ),
        id="outlier-values",
    ),
    pytest.param(
        dict(
            q_lens=[2, 1],
            kv_lens=[3000, 2600],
            page_size=128,
            seed=2,
            profile="large",
            **CCE_DIMS,
        ),
        id="large-logits",
    ),
    pytest.param(
        dict(
            q_lens=[2, 1],
            kv_lens=[3000, 2600],
            page_size=128,
            index_span=0.02,
            **CCE_DIMS,
        ),
        id="sparse-topk-span",
    ),
]


def _npu_available():
    try:
        import torch_npu  # noqa: F401
    except Exception:
        return False
    try:
        return torch.npu.is_available()
    except Exception:
        return False


requires_npu = pytest.mark.skipif(
    not _npu_available(), reason="requires an Ascend NPU (arch35)"
)


def _quantize_latent(kv):
    """bf16 [P,Bs,1,512] -> (E4M3 codes, per-128 fp32 scales)."""
    shape = kv.shape
    flat = kv.float().reshape(-1, FP8_LATENT)
    blocks = flat.reshape(-1, FP8_LATENT // 128, 128)
    amax = blocks.abs().amax(-1).clamp_min(1e-12)
    scales = amax / FP8_MAX
    codes = (blocks / scales.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX)
    codes = codes.to(torch.float8_e4m3fn).view(torch.uint8)
    return (
        codes.reshape(shape),
        scales.reshape(*shape[:-1], FP8_LATENT // 128),
    )


def _fp8_pack(data, *, row_pad=0):
    """Re-host both banks as packed fp8 records; returns (data, backing)."""
    packed = dict(data)
    backing = {}
    pitch = FP8_RECORD_BYTES + row_pad
    for bank in ("prefix", "current"):
        kv, kr = data[f"{bank}_kv"], data[f"{bank}_kr"]
        pages, page_size = kv.shape[0], kv.shape[1]
        codes, scales = _quantize_latent(kv)
        # A padded storage is indexed through an explicit stride; the dense
        # case needs no slice and stays contiguous.
        storage = torch.zeros(pages, page_size, 1, pitch, dtype=torch.uint8)
        storage[..., :FP8_LATENT] = codes
        storage[..., FP8_LATENT : FP8_LATENT + FP8_ROPE_BYTES] = (
            kr.reshape(pages, page_size, 1, -1).contiguous().view(torch.uint8)
        )
        storage[..., FP8_SCALE_OFF:FP8_RECORD_BYTES] = scales.contiguous().view(
            torch.uint8
        )
        if row_pad:
            record = torch.as_strided(
                storage,
                (pages, page_size, 1, FP8_RECORD_BYTES),
                (page_size * pitch, pitch, pitch, 1),
            )
        else:
            record = storage
        packed[f"{bank}_kv"] = record
        packed[f"{bank}_kr"] = torch.empty(pages, page_size, 1, 0, dtype=torch.bfloat16)
        backing[bank] = storage
    return packed, backing


def _packed_to_npu(packed, backing):
    """Move the fixture to NPU without densifying strided record views."""
    out = {
        key: (value.npu() if isinstance(value, torch.Tensor) else value)
        for key, value in packed.items()
        if key not in ("prefix_kv", "current_kv")
    }
    npu_backing = {}
    for bank in ("prefix", "current"):
        storage = backing[bank].npu()
        src = packed[f"{bank}_kv"]
        out[f"{bank}_kv"] = torch.as_strided(
            storage, src.shape, src.stride(), src.storage_offset()
        )
        npu_backing[bank] = storage
    return out, npu_backing


def _call(data, *, return_stats=False):
    return looplm_dual_bank_sparse_attention(
        data["query"],
        data["query_rope"],
        data["prefix_kv"],
        data["prefix_kr"],
        data["current_kv"],
        data["current_kr"],
        data["topk_indices"],
        data["window_indices"],
        data["block_table"],
        data["actual_seq_qlen"],
        data["actual_seq_lengths_kv"],
        data["scale"],
        impl="cce",
        current_block_table=data.get("current_block_table"),
        return_stats=return_stats,
    )


@requires_npu
@pytest.mark.parametrize("cfg", _CFGS)
def test_fp8_cce_matches_torch_native(cfg):
    """fp8 CCE vs torch_native on the same packed records."""
    packed, backing = _fp8_pack(generate_dual_bank_data(**cfg))
    data, _ = _packed_to_npu(packed, backing)
    check_accuracy(
        looplm_dual_bank_sparse_attention,
        kwargs=data,
        impl="cce",
        impl_ref="torch_native",
        standard=_STD_FP8,
    )


@requires_npu
def test_fp8_split_k_matches_torch_native():
    """Split-K is opt-in (default off since the form can be selected at
    runtime): the merged output must still match the reference."""
    packed, backing = _fp8_pack(
        generate_dual_bank_data(
            q_lens=[2, 1], kv_lens=[3000, 2600], page_size=128, **CCE_DIMS
        )
    )
    data, _ = _packed_to_npu(packed, backing)
    check_accuracy(
        looplm_dual_bank_sparse_attention,
        kwargs={**data, "enable_split_k": True},
        impl="cce",
        impl_ref="torch_native",
        standard=_STD_FP8,
    )


@requires_npu
@pytest.mark.parametrize(
    "row_pad",
    [
        pytest.param(0, id="pitch-656"),
        pytest.param(4, id="pitch-660-16B-offset"),
        pytest.param(16, id="pitch-672-32B-aligned"),
    ],
)
def test_fp8_record_pitch(row_pad):
    """Record pitches 656/660/672, including the 16B-off 660 case."""
    packed, backing = _fp8_pack(
        generate_dual_bank_data(
            q_lens=[2, 1], kv_lens=[3000, 2600], page_size=128, **CCE_DIMS
        ),
        row_pad=row_pad,
    )
    assert packed["prefix_kv"].stride(1) == FP8_RECORD_BYTES + row_pad
    assert packed["prefix_kv"].shape[-1] == FP8_RECORD_BYTES
    if row_pad:
        assert not packed["prefix_kv"].is_contiguous()
        assert backing["prefix"].shape[-1] == FP8_RECORD_BYTES + row_pad
    data, _ = _packed_to_npu(packed, backing)
    assert data["prefix_kv"].stride(1) == FP8_RECORD_BYTES + row_pad
    check_accuracy(
        looplm_dual_bank_sparse_attention,
        kwargs=data,
        impl="cce",
        impl_ref="torch_native",
        standard=_STD_FP8,
    )


@requires_npu
def test_fp8_vs_bf16_kernel_quantization_bound():
    """fp8 vs bf16 kernel on the same data: end-to-end E4M3 error bound."""
    dense = _to_npu(
        generate_dual_bank_data(
            q_lens=[2, 1], kv_lens=[3000, 2600], page_size=128, **CCE_DIMS
        )
    )
    packed, backing = _fp8_pack(
        generate_dual_bank_data(
            q_lens=[2, 1], kv_lens=[3000, 2600], page_size=128, **CCE_DIMS
        )
    )
    fp8_data, _ = _packed_to_npu(packed, backing)
    out_bf16 = _call(dense)
    out_fp8 = _call(fp8_data)
    torch.testing.assert_close(
        out_fp8.float(),
        out_bf16.float(),
        atol=_STD_QUANT["torch.bfloat16"].atol,
        rtol=_STD_QUANT["torch.bfloat16"].rtol,
    )


@requires_npu
def test_fp8_empty_bank1():
    """All -1 top-k with a valid window: only bank 2 contributes, and the
    guarded softmax reference must not overflow through the fp8 path."""
    packed, backing = _fp8_pack(
        generate_dual_bank_data(
            q_lens=[2, 1], kv_lens=[300, 200], page_size=128, **CCE_DIMS
        )
    )
    npu, _ = _packed_to_npu(packed, backing)
    npu["topk_indices"] = torch.full_like(npu["topk_indices"], -1)
    check_accuracy(
        looplm_dual_bank_sparse_attention,
        kwargs=npu,
        impl="cce",
        impl_ref="torch_native",
        standard=_STD_FP8,
    )


@requires_npu
def test_fp8_global_max_reference_high_spread():
    """Window logits far above the first tile: global-max exp reference required."""
    data = generate_dual_bank_data(
        q_lens=[1], kv_lens=[2000], page_size=128, profile="large", **CCE_DIMS
    )
    q0 = data["query"][0, 0].float()  # [d], head 0
    # Bank 1 scores 0; the window bank scores far above it. All window
    # candidates share one row, so the exact output is that row's V.
    data["prefix_kv"] = torch.zeros_like(data["prefix_kv"])
    data["prefix_kr"] = torch.zeros_like(data["prefix_kr"])
    data["current_kv"] = (
        (0.5 * q0)
        .to(data["current_kv"].dtype)
        .expand_as(data["current_kv"])
        .contiguous()
    )
    data["current_kr"] = torch.zeros_like(data["current_kr"])
    # Fixture sanity: the window logit sits beyond the fp32 exp range relative
    # to the first tile's (zero) max.
    assert float(q0 @ q0) * 0.5 * data["scale"] > 88.0
    packed, backing = _fp8_pack(data)
    npu, _ = _packed_to_npu(packed, backing)
    check_accuracy(
        looplm_dual_bank_sparse_attention,
        kwargs=npu,
        impl="cce",
        impl_ref="torch_native",
        standard=_STD_FP8,
    )


@requires_npu
def test_fp8_return_stats_bitwise():
    """``out`` does not depend on the statistics fold: the out-only launch is
    bit-identical to the 3-output launch, padding rows included."""
    packed, backing = _fp8_pack(
        generate_dual_bank_data(
            q_lens=[2, 1], kv_lens=[3000, 2600], page_size=128, pad_rows=2, **CCE_DIMS
        )
    )
    npu, _ = _packed_to_npu(packed, backing)
    out, _, _ = _call(npu, return_stats=True)
    only = _call(npu, return_stats=False)
    assert isinstance(only, torch.Tensor)
    assert torch.equal(only, out)
    assert float(only[3:].float().abs().max()) == 0.0


@requires_npu
def test_fp8_single_valid_key():
    """One candidate in the union: softmax is exactly 1, so ``out`` must be
    the dequantized V row and ``sum`` exactly 1.0."""
    fixture = generate_dual_bank_data(q_lens=[1], kv_lens=[1], page_size=1, **CCE_DIMS)
    packed, backing = _fp8_pack(fixture)
    packed["window_indices"] = torch.full_like(packed["window_indices"], -1)
    npu, _ = _packed_to_npu(packed, backing)

    codes, scales = _quantize_latent(fixture["prefix_kv"])
    expected = (
        codes.view(torch.float8_e4m3fn).float().reshape(-1, 4, 128)
        * scales.reshape(-1, 4, 1)
    ).reshape(-1, CCE_DIMS["d"])
    slot = int(fixture["block_table"][0, 0])
    expected_row = expected[slot].to(npu["query"].dtype)

    out, _, total = _call(npu, return_stats=True)
    bf16_std = _STD_FP8["torch.bfloat16"]
    torch.testing.assert_close(
        out[0].float(),
        expected_row.reshape(1, -1).expand_as(out[0]).float(),
        atol=bf16_std.atol,
        rtol=bf16_std.rtol,
    )
    assert torch.equal(total, torch.ones_like(total))


@requires_npu
@pytest.mark.parametrize("cfg", _CFGS)
def test_fp8_strided_pitch_bit_identical(cfg):
    """660-byte pitch must be bit-identical to the dense 656-byte pitch."""
    dense, _ = _packed_to_npu(*_fp8_pack(generate_dual_bank_data(**cfg)))
    strided, _ = _packed_to_npu(*_fp8_pack(generate_dual_bank_data(**cfg), row_pad=4))
    for got, want in zip(
        _call(dense, return_stats=True), _call(strided, return_stats=True)
    ):
        assert torch.equal(got, want)
