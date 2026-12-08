"""fp8_e4m3 KV tests for the fused LoopLM dual-bank sparse attention.

The operator takes the arch35 packed record, one per token:

    [ latent 512B e4m3 | rope 128B bf16 | 4 x fp32 scale (per 128 latent) ]

so ``*_kv`` is the whole 656-byte record and ``*_kr`` is empty. These cases
build that layout from the bf16 fixture, then check

* the CCE fp8 variant against ``torch_native`` on the *same* packed inputs
  (validates the in-kernel dequant: offsets, per-128 scale semantics, layout),
* the fp8 result against the bf16 kernel on the same logical data (end-to-end
  quantization error bound),
* strided records whose row pitch is 656 / 660 / 672: 660 is the case the
  kernel could not read with a 32B-block gather and now handles with the
  byte-granular copy,
* NPU graph capture + replay under in-place input rewrites, and
* performance: the shared profiler baseline plus a multi-round NPUGraph
  replay that reports fp8 vs bf16 device time on identical shapes.

Run only these cases with::

    pytest tests/python/operators/attention/test_looplm_dual_bank_sparse_attention_fp8.py -s
"""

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
from tests.python.utils.performance import check_performance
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
# Profiling shape: four decode requests across every tile count.
_PERF_CFG = dict(
    q_lens=[1, 1, 1, 1],
    kv_lens=[8192, 4096, 2048, 1024],
    page_size=128,
    **CCE_DIMS,
)
# Accuracy shapes mirror the bf16 suite one for one: production lengths,
# sub-top-k KV, page sizes 1/64/128, a window crossing the sequence start, a
# masked row, DP padding, two page-id spaces, an 8-request mixed batch, the
# tail page, a 16-row prefill, outliers, large logits and a 98%-masked Top-K
# row. Every case is also replayed through the strided-pitch check below.
_CFGS = [
    pytest.param(
        dict(q_lens=[2, 1], kv_lens=[3000, 2600], page_size=128, **CCE_DIMS),
        id="production",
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
        id="batch-8-mixed-shapes",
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
        id="prefill-16-rows",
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
    """[P,Bs,1,512] bf16 -> (uint8 codes, [P,Bs,1,4] fp32 scales).

    One scale per 128 latent elements, ``amax / 448``, the arch35 DSA recipe.
    Runs on CPU: the fixture lives there until ``_to_npu``.
    """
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
    """Re-host both banks as packed fp8 records; returns (data, backing).

    ``row_pad`` widens the row pitch without widening the record, exactly the
    strided-pool case SGLang hands over. The ``*_kr`` tensors become empty
    because the rope lives inside the record.
    """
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
    """Move the fixture to the NPU *without* densifying the record views.

    ``.npu()`` on a strided slice returns a contiguous copy, which would turn
    the 660-byte pitch case back into 656. Moving the backing storage and
    re-applying ``as_strided`` keeps the exact stride the kernel validates.
    """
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


def _graph_us(fn, *, warmup=5, rounds=20):
    """Average device time of one captured NPUGraph replay.

    Graph replay removes host launch overhead, so this is the number the
    sglang decode path actually pays. Warmup replays run outside the timed
    window; ``rounds`` replays are timed as one span and divided.
    """
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    # Capture on the current stream so the timing events bracket the replay.
    with torch.npu.graph(graph, auto_dispatch_capture=True):
        fn()
    for _ in range(warmup):
        graph.replay()
    torch.npu.synchronize()
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(rounds):
        graph.replay()
    end.record()
    torch.npu.synchronize()
    return start.elapsed_time(end) * 1000.0 / rounds


@requires_npu
@pytest.mark.parametrize("cfg", _CFGS)
def test_fp8_cce_matches_torch_native(cfg):
    """The fp8 kernel vs the reference on the same packed records.

    Both sides dequantize the same codes with the same per-128 scales, so this
    isolates the kernel's offsets, scale indexing and fractal write-back; any
    swap (rope at 512 vs 640, wrong scale block, wrong pitch) fails here.
    """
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
    """Record pitch 656/660/672. 660 puts every other row 16B off a 32B
    boundary, which the bf16 path's 32B-block gather cannot read; the fp8
    variant reads it in place with the byte-granular copy."""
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
    """The fp8 kernel against the bf16 kernel on the same logical data: the
    difference is the E4M3 quantization of the KV, nothing else. Guards the
    end-to-end error envelope (5% output, see ``_STD_QUANT``)."""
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
def test_fp8_empty_bank2():
    """All -1 window with a valid top-k: only bank 1 contributes."""
    packed, backing = _fp8_pack(
        generate_dual_bank_data(
            q_lens=[2, 2], kv_lens=[500, 400], page_size=128, **CCE_DIMS
        )
    )
    npu, _ = _packed_to_npu(packed, backing)
    npu["window_indices"] = torch.full_like(npu["window_indices"], -1)
    check_accuracy(
        looplm_dual_bank_sparse_attention,
        kwargs=npu,
        impl="cce",
        impl_ref="torch_native",
        standard=_STD_FP8,
    )


@requires_npu
def test_fp8_large_logits_empty_bank1():
    """Empty bank 1 with window logits beyond the fp32 exp range: the
    first-non-empty-tile reference must keep exp() finite."""
    packed, backing = _fp8_pack(
        generate_dual_bank_data(q_lens=[1], kv_lens=[2000], page_size=128, **CCE_DIMS)
    )
    npu, _ = _packed_to_npu(packed, backing)
    npu["topk_indices"] = torch.full_like(npu["topk_indices"], -1)
    npu["query"] = (npu["query"].float() * 60).to(npu["query"].dtype)
    assert npu["query"].float().abs().max().item() > 100  # fixture sanity
    check_accuracy(
        looplm_dual_bank_sparse_attention,
        kwargs=npu,
        impl="cce",
        impl_ref="torch_native",
        standard=_STD_FP8,
    )


@requires_npu
def test_fp8_global_max_reference_high_spread():
    """First top-K tile low, window (bank 2, processed last) far higher.

    The fp8 exp reference must be the GLOBAL row max, like the SDK
    ``kv_quant_sparse_flash_attention`` (``maximum = max(logit)``), not the
    first non-empty tile's max. With a first-tile reference the window's
    ``logit - ref`` exceeds the fp32 exp range; the fp8 kernel's first pass
    folds the true global max, so every exponent is <= 0.
    """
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
def test_fp8_cumulative_ends_empty_request():
    """Cumulative ends with a flat tail (requests owning no rows), plus a
    separate current page table."""
    packed, backing = _fp8_pack(
        generate_dual_bank_data(
            q_lens=[1, 2, 0, 0],
            kv_lens=[3000, 2600, 128, 1],
            page_size=128,
            separate_current_table=True,
            **CCE_DIMS,
        )
    )
    npu, _ = _packed_to_npu(packed, backing)
    assert npu["actual_seq_qlen"].tolist() == [1, 3, 3, 3]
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
    """Every shape and distribution: the 660-byte pitch (16B off a 32B
    boundary) must produce bit-identical out/max/sum to the dense 656-byte
    pitch. This is the tolerance-free guard for the row-pitch addressing."""
    dense, _ = _packed_to_npu(*_fp8_pack(generate_dual_bank_data(**cfg)))
    strided, _ = _packed_to_npu(*_fp8_pack(generate_dual_bank_data(**cfg), row_pad=4))
    for got, want in zip(
        _call(dense, return_stats=True), _call(strided, return_stats=True)
    ):
        assert torch.equal(got, want)


@requires_npu
def test_fp8_pool_pitch_rejections():
    """The 4 fp32 scales at byte 640 need a 4B-aligned row base, so a pitch
    that is not a multiple of 4 is rejected before launch (658 bytes here)."""
    packed, backing = _fp8_pack(
        generate_dual_bank_data(q_lens=[1], kv_lens=[300], page_size=128, **CCE_DIMS)
    )
    pages, page_size = packed["prefix_kv"].shape[:2]
    pitch = FP8_RECORD_BYTES + 2
    storage = torch.zeros(pages, page_size, 1, pitch, dtype=torch.uint8)
    storage[..., :FP8_RECORD_BYTES] = packed["prefix_kv"].reshape(
        pages, page_size, 1, -1
    )
    record = torch.as_strided(
        storage,
        (pages, page_size, 1, FP8_RECORD_BYTES),
        (page_size * pitch, pitch, pitch, 1),
    )
    bad = dict(packed)
    bad["prefix_kv"] = record
    bad_backing = dict(backing)
    bad_backing["prefix"] = storage
    npu, _ = _packed_to_npu(bad, bad_backing)
    with pytest.raises(RuntimeError, match="multiple of 4"):
        _call(npu)


@requires_npu
@pytest.mark.extra_checks
def test_fp8_1m_kv():
    """GLM-5.4 ceiling through the fp8 path: one request, 1M-token KV."""
    packed, backing = _fp8_pack(
        generate_dual_bank_data(
            q_lens=[1], kv_lens=[1048576], page_size=128, **CCE_DIMS
        )
    )
    npu, _ = _packed_to_npu(packed, backing)
    check_accuracy(
        looplm_dual_bank_sparse_attention,
        kwargs=npu,
        impl="cce",
        impl_ref="torch_native",
        standard=_STD_FP8,
    )


@requires_npu
def test_fp8_empty_banks():
    """Both banks empty -> out=0 / max=-inf / sum=0 through the fp8 path too."""
    packed, backing = _fp8_pack(
        generate_dual_bank_data(
            q_lens=[2, 1], kv_lens=[300, 200], page_size=128, **CCE_DIMS
        )
    )
    npu, _ = _packed_to_npu(packed, backing)
    npu["topk_indices"] = torch.full_like(npu["topk_indices"], -1)
    npu["window_indices"] = torch.full_like(npu["window_indices"], -1)
    out, m, s = looplm_dual_bank_sparse_attention(
        npu["query"],
        npu["query_rope"],
        npu["prefix_kv"],
        npu["prefix_kr"],
        npu["current_kv"],
        npu["current_kr"],
        npu["topk_indices"],
        npu["window_indices"],
        npu["block_table"],
        npu["actual_seq_qlen"],
        npu["actual_seq_lengths_kv"],
        npu["scale"],
        impl="cce",
    )
    assert torch.equal(out, torch.zeros_like(out))
    assert torch.isinf(m).all() and (m < 0).all()
    assert torch.equal(s, torch.zeros_like(s))


@requires_npu
def test_fp8_structure_rejections():
    """The packed-record contract is checked before launch."""
    packed, backing = _fp8_pack(
        generate_dual_bank_data(q_lens=[1], kv_lens=[300], page_size=128, **CCE_DIMS)
    )
    npu, _ = _packed_to_npu(packed, backing)
    # A 512-wide latent view is not the record: latent + rope + scales must be
    # reachable from one pointer, so the operator asks for the full 656 bytes.
    with pytest.raises(ValueError, match="656"):
        looplm_dual_bank_sparse_attention(
            npu["query"],
            npu["query_rope"],
            npu["prefix_kv"][..., :512],
            npu["prefix_kr"],
            npu["current_kv"],
            npu["current_kr"],
            npu["topk_indices"],
            npu["window_indices"],
            npu["block_table"],
            npu["actual_seq_qlen"],
            npu["actual_seq_lengths_kv"],
            npu["scale"],
            impl="cce",
        )
    # The rope is inside the record, so a non-empty kr means a stale caller.
    with pytest.raises(ValueError, match="must be empty"):
        looplm_dual_bank_sparse_attention(
            npu["query"],
            npu["query_rope"],
            npu["prefix_kv"],
            torch.empty(
                *npu["prefix_kv"].shape[:3],
                64,
                dtype=torch.bfloat16,
                device=npu["query"].device,
            ),
            npu["current_kv"],
            npu["current_kr"],
            npu["topk_indices"],
            npu["window_indices"],
            npu["block_table"],
            npu["actual_seq_qlen"],
            npu["actual_seq_lengths_kv"],
            npu["scale"],
            impl="cce",
        )


@requires_npu
def test_fp8_graph_replay_reads_live_records():
    """Captured once on fp8 records, the replay must read the CURRENT record
    bytes, indices and page tables: the latent/rope/scales are baked as
    addresses into the graph, never as values."""
    import torch_npu  # noqa: F401

    packed, backing = _fp8_pack(
        generate_dual_bank_data(
            q_lens=[2, 1],
            kv_lens=[3000, 2600],
            page_size=128,
            separate_current_table=True,
            **CCE_DIMS,
        ),
        row_pad=4,  # the 16B-offset pitch, the hardest case for the copy
    )
    npu, npu_backing = _packed_to_npu(packed, backing)
    for _ in range(2):
        _call(npu)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=torch.npu.Stream(), auto_dispatch_capture=True):
        captured = _call(npu)

    graph.replay()
    torch.npu.synchronize()
    assert torch.equal(captured, _call(npu))
    before = captured.clone()

    # Rewrite every byte the kernel dereferences with a second legal fixture
    # (record bytes are typed: random bytes would be NaN fp8 / NaN scale).
    shuffled, shuffled_backing = _fp8_pack(
        generate_dual_bank_data(
            q_lens=[2, 1],
            kv_lens=[3000, 2600],
            page_size=128,
            separate_current_table=True,
            seed=7,
            **CCE_DIMS,
        ),
        row_pad=4,
    )
    for bank in npu_backing:
        npu_backing[bank].copy_(shuffled_backing[bank].npu())
    for key in ("topk_indices", "window_indices", "block_table", "current_block_table"):
        npu[key].copy_(shuffled[key].npu())

    graph.replay()
    torch.npu.synchronize()
    assert torch.equal(captured, _call(npu))
    assert not torch.equal(captured, before)
    # And the rewrites are still a legal request for the reference.
    check_accuracy(
        looplm_dual_bank_sparse_attention,
        kwargs=npu,
        impl="cce",
        impl_ref="torch_native",
        standard=_STD_FP8,
    )


@requires_npu
def test_fp8_cce_performance():
    """Profiler baseline on the decode shape, same method as the bf16
    ``test_cce_performance`` (warmup + active sampling, one CSV row per impl)."""
    packed, backing = _fp8_pack(generate_dual_bank_data(**_PERF_CFG))
    data, _ = _packed_to_npu(packed, backing)
    for impl, impl_ref in (("cce", "torch_native"), ("torch_native", "cce")):
        executor = check_accuracy(
            looplm_dual_bank_sparse_attention,
            kwargs=data,
            impl=impl,
            impl_ref=impl_ref,
            standard=_STD_FP8,
        )
        check_performance(executor, enable_perf=True)


@requires_npu
def test_fp8_vs_bf16_graph_timing(capsys):
    """Multi-round NPUGraph replay: bf16 vs fp8 on identical logical inputs.

    This is the regression gate the service sees. It prints both device times
    and the ratio. No performance target is asserted: the first fp8 version is
    correctness-first, and the number is the input to the optimization pass.
    """
    dense = _to_npu(generate_dual_bank_data(**_PERF_CFG))
    packed, backing = _fp8_pack(generate_dual_bank_data(**_PERF_CFG))
    fp8, _ = _packed_to_npu(packed, backing)

    t_bf16 = _graph_us(lambda: _call(dense))
    t_fp8 = _graph_us(lambda: _call(fp8))
    with capsys.disabled():
        print(
            f"\nfp8 vs bf16 decode graph: bf16={t_bf16:.1f}us fp8={t_fp8:.1f}us "
            f"ratio={t_fp8 / t_bf16:.2f}x (records 656B vs 1152B/token)"
        )
    assert t_bf16 > 0 and t_fp8 > 0
