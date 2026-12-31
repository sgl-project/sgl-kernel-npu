"""Tests for sample.radix_topk (DeepSelect on NPU arch35 + torch_native fallback)."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")

from sgl_kernel_npu.operators.sample import radix_topk
from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance

# Access the implementation module explicitly (package re-exports the function).
_MOD = sys.modules["sgl_kernel_npu.operators.sample.radix_topk"]

perf_shape = [
    (32, 129280, 5, True),
    (64, 129280, 5, True),
    (128, 129280, 5, True),
]


def _require_arch35_deepselect():
    if get_hardware().generation != Generation.ARCH35:
        pytest.skip("DeepSelect radix_topk requires NPU arch35")
    _MOD._get_deep_select.cache_clear()
    ds = _MOD._get_deep_select()
    if ds is None:
        pytest.skip("requires deep_select >= 1.1.0 (stable release)")
    return ds


def _make_distinct_scores(rows: int, vocab: int, k: int, *, device="npu"):
    """Construct finite FP32 rows with k distinct top winners to avoid tie ambiguity."""
    scores = torch.full((rows, vocab), -16.0, dtype=torch.float32)
    base_offsets = torch.arange(k, dtype=torch.int64) * 37
    ids = (torch.arange(rows, dtype=torch.int64)[:, None] * 13 + base_offsets) % vocab
    top_vals = torch.arange(k, 0, -1, dtype=torch.float32).expand(rows, -1)
    scores.scatter_(1, ids, top_vals)
    return scores.to(device)


def _sort_topk_pair(pair: tuple[torch.Tensor, torch.Tensor]):
    values, indices = pair
    order = values.argsort(dim=-1, descending=True, stable=True)
    return values.gather(-1, order), indices.gather(-1, order)


@pytest.mark.parametrize(
    "rows,vocab,k,sorted_flag",
    [
        pytest.param(4, 256, 1, True, id="small-k1-sorted"),
        pytest.param(4, 256, 5, True, id="small-k5-sorted"),
        pytest.param(4, 256, 5, False, id="small-k5-unsorted"),
        pytest.param(4, 256, 16, True, id="small-k16-sorted"),
        pytest.param(32, 129280, 5, True, id="vocab129280-r32-k5"),
        pytest.param(64, 129280, 5, True, id="vocab129280-r64-k5"),
        pytest.param(128, 129280, 5, True, id="vocab129280-r128-k5"),
    ],
)
def test_radix_topk_accuracy_and_perf(rows, vocab, k, sorted_flag):
    _require_arch35_deepselect()
    scores = _make_distinct_scores(rows, vocab, k, device="npu")
    executor = check_accuracy(
        radix_topk,
        args=(scores, k),
        kwargs={"sorted": sorted_flag},
        result_transform=None if sorted_flag else _sort_topk_pair,
    )
    check_performance(executor, enable_perf=(rows, vocab, k, sorted_flag) in perf_shape)


def test_radix_topk_noncontiguous_and_unaligned_views():
    ds = _require_arch35_deepselect()
    input_alignment, _ = ds.get_stride_requirement()

    # Non-unit inner stride (stride(1) == 2).
    full_strided = _make_distinct_scores(4, 512, 10, device="npu")
    strided_view = full_strided[:, ::2]
    assert strided_view.stride(1) == 2
    val_ds, idx_ds = radix_topk(strided_view, 5, sorted=True, impl="deepselect")
    val_ref, idx_ref = radix_topk(strided_view, 5, sorted=True, impl="torch_native")
    torch.testing.assert_close(val_ds, val_ref, rtol=0, atol=0)
    torch.testing.assert_close(idx_ds, idx_ref, rtol=0, atol=0)

    # 4-byte-unaligned base pointer slice ([:, 1:257]) with aligned row stride.
    padded = _make_distinct_scores(4, 288, 10, device="npu")
    unaligned_base = padded[:, 1:257]
    assert unaligned_base.data_ptr() % input_alignment != 0
    val_ds, idx_ds = radix_topk(unaligned_base, 5, sorted=True, impl="deepselect")
    val_ref, idx_ref = radix_topk(unaligned_base, 5, sorted=True, impl="torch_native")
    torch.testing.assert_close(val_ds, val_ref, rtol=0, atol=0)
    torch.testing.assert_close(idx_ds, idx_ref, rtol=0, atol=0)

    # Aligned padded row stride ([:, :256] of (4, 288)): executes directly without copy.
    aligned_padded = padded[:, :256]
    assert aligned_padded.data_ptr() % input_alignment == 0
    assert (
        aligned_padded.stride(0) * aligned_padded.element_size() % input_alignment == 0
    )
    val_ds, idx_ds = radix_topk(aligned_padded, 5, sorted=True, impl="deepselect")
    val_ref, idx_ref = radix_topk(aligned_padded, 5, sorted=True, impl="torch_native")
    torch.testing.assert_close(val_ds, val_ref, rtol=0, atol=0)
    torch.testing.assert_close(idx_ds, idx_ref, rtol=0, atol=0)


def test_radix_topk_nan_and_inf_rows_clamp_without_trap():
    _require_arch35_deepselect()
    rows, vocab, k = 32, 129280, 5
    logits = _make_distinct_scores(rows, vocab, k, device="cpu")
    # Row 0: all -inf -> all NaN after log_softmax.
    logits[0].fill_(float("-inf"))
    # Row 2: single +inf -> all NaN after log_softmax.
    logits[2, 7] = float("inf")
    logprobs = torch.log_softmax(logits.to("npu"), dim=-1)

    val_ds, idx_ds = radix_topk(logprobs, k, sorted=True, impl="deepselect")
    val_ref, idx_ref = radix_topk(logprobs, k, sorted=True, impl="torch_native")

    for nan_row in (0, 2):
        assert torch.isnan(val_ds[nan_row]).all()
        assert ((idx_ds[nan_row] >= 0) & (idx_ds[nan_row] < vocab)).all()
    keep = [r for r in range(rows) if r not in (0, 2)]
    torch.testing.assert_close(val_ds[keep], val_ref[keep], rtol=0, atol=0)
    torch.testing.assert_close(idx_ds[keep], idx_ref[keep], rtol=0, atol=0)


@pytest.mark.extra_checks
def test_radix_topk_sentinel_index_clamped_on_nan_row():
    scores = torch.arange(2 * 256, dtype=torch.float32, device="npu").reshape(2, 256)
    expected = scores.topk(5, dim=-1, sorted=True)
    nan_values = expected.values.clone()
    nan_values[1].fill_(float("nan"))
    sentinel_indices = expected.indices.clone()
    sentinel_indices[1].fill_(0x3F3F3F3F)

    backend = Mock()
    backend.get_stride_requirement.return_value = (32, 32)
    backend.topk.return_value = (nan_values, sentinel_indices)

    with patch.object(_MOD, "_get_deep_select", return_value=backend):
        values, indices = _MOD._auto_arch35_impl(scores, 5, sorted=True)

    backend.topk.assert_called_once_with(
        scores,
        5,
        sorted=True,
        indices_type=torch.int64,
        abort_when_nan_found=False,
    )
    torch.testing.assert_close(values[0], expected.values[0])
    torch.testing.assert_close(indices[0], expected.indices[0])
    assert torch.isnan(values[1]).all()
    assert ((indices[1] >= 0) & (indices[1] < 256)).all()


@pytest.mark.extra_checks
def test_radix_topk_view_contiguity_policy():
    class _NoCopyTensor(torch.Tensor):
        def contiguous(self, *args, **kwargs):
            raise AssertionError("should not materialize a contiguous copy")

    backend = Mock()
    backend.get_stride_requirement.return_value = (32, 32)

    # Non-unit inner stride must materialize a contiguous copy.
    strided = torch.arange(2 * 512, dtype=torch.float32, device="npu").reshape(2, 512)[
        :, ::2
    ]
    expected_strided = strided.topk(5, sorted=True)
    backend.topk.return_value = expected_strided
    with patch.object(_MOD, "_get_deep_select", return_value=backend):
        values, indices = _MOD._auto_arch35_impl(strided, 5, sorted=True)
    passed = backend.topk.call_args.args[0]
    assert passed.is_contiguous() and passed is not strided
    torch.testing.assert_close(values, expected_strided.values)
    torch.testing.assert_close(indices, expected_strided.indices)

    # 4B-unaligned base pointer must materialize a contiguous copy.
    backend.topk.reset_mock()
    unaligned = torch.arange(2 * 288, dtype=torch.float32, device="npu").reshape(
        2, 288
    )[:, 1:257]
    assert unaligned.data_ptr() % 32 != 0
    expected_unaligned = unaligned.topk(5, sorted=True)
    backend.topk.return_value = expected_unaligned
    with patch.object(_MOD, "_get_deep_select", return_value=backend):
        values, indices = _MOD._auto_arch35_impl(unaligned, 5, sorted=True)
    passed = backend.topk.call_args.args[0]
    assert passed.is_contiguous() and passed is not unaligned
    torch.testing.assert_close(values, expected_unaligned.values)
    torch.testing.assert_close(indices, expected_unaligned.indices)

    # Aligned padded row stride must NOT copy.
    backend.topk.reset_mock()
    padded = torch.arange(2 * 288, dtype=torch.float32, device="npu").reshape(2, 288)[
        :, :256
    ]
    assert padded.data_ptr() % 32 == 0
    padded_no_copy = padded.as_subclass(_NoCopyTensor)
    expected_padded = padded.topk(5, sorted=True)
    backend.topk.return_value = expected_padded
    with patch.object(_MOD, "_get_deep_select", return_value=backend):
        values, indices = _MOD._auto_arch35_impl(padded_no_copy, 5, sorted=True)
    assert backend.topk.call_args.args[0] is padded_no_copy
    torch.testing.assert_close(values, expected_padded.values)
    torch.testing.assert_close(indices, expected_padded.indices)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "bad_version", ["1.0.0", "1.1.0rc1", "1.1.0.dev0", "1.1.0.post1.dev0", "invalid"]
)
def test_radix_topk_rejects_old_or_prerelease_deepselect(monkeypatch, bad_version):
    scores = torch.arange(2 * 256, dtype=torch.float32, device="npu").reshape(2, 256)
    expected = scores.topk(5, dim=-1, sorted=True)

    def _fail_topk(*_args, **_kwargs):
        raise AssertionError(f"deep_select {bad_version} should not be called")

    fake_ds = SimpleNamespace(
        __version__=bad_version,
        get_stride_requirement=lambda: (32, 32),
        topk=_fail_topk,
    )
    monkeypatch.setitem(sys.modules, "deep_select", fake_ds)
    _MOD._get_deep_select.cache_clear()
    try:
        assert _MOD._get_deep_select() is None
        values, indices = _MOD._auto_arch35_impl(scores, 5, sorted=True)
    finally:
        _MOD._get_deep_select.cache_clear()
    torch.testing.assert_close(values, expected.values)
    torch.testing.assert_close(indices, expected.indices)


@pytest.mark.extra_checks
def test_radix_topk_auto_fallback_on_incompatible_inputs():
    backend = Mock()
    backend.get_stride_requirement.return_value = (32, 32)
    backend.topk.side_effect = AssertionError("DeepSelect should not be invoked")

    cases = [
        (torch.randn(2, 256, dtype=torch.float32, device="cpu"), 5),
        (torch.randn(2, 256, dtype=torch.bfloat16, device="npu"), 5),
        (torch.randn(2, 2, 256, dtype=torch.float32, device="npu"), 5),
        (torch.empty((0, 256), dtype=torch.float32, device="npu"), 5),
        (torch.randn(2, 257, dtype=torch.float32, device="npu"), 5),
        (torch.randn(2, 256, dtype=torch.float32, device="npu"), 0),
        (torch.randn(1, 4128, dtype=torch.float32, device="npu"), 4097),
    ]
    with patch.object(_MOD, "_get_deep_select", return_value=backend):
        for scores, k in cases:
            values, indices = _MOD._auto_arch35_impl(scores, k, sorted=True)
            ref_val, ref_idx = torch.topk(scores, k, dim=-1, sorted=True)
            torch.testing.assert_close(values, ref_val, rtol=0, atol=0)
            torch.testing.assert_close(indices, ref_idx, rtol=0, atol=0)
    backend.topk.assert_not_called()


@pytest.mark.extra_checks
def test_radix_topk_strict_deepselect_validation():
    if get_hardware().generation != Generation.ARCH35:
        pytest.skip("deepselect impl is registered only on arch35")

    with pytest.raises(ValueError, match="non-negative"):
        radix_topk(torch.zeros((2, 256), device="npu"), -1)

    with pytest.raises(ValueError, match="NPU tensor"):
        radix_topk(
            torch.zeros((2, 256), dtype=torch.float32, device="cpu"),
            5,
            impl="deepselect",
        )

    with pytest.raises(ValueError, match="2D float32"):
        radix_topk(
            torch.zeros((2, 256), dtype=torch.bfloat16, device="npu"),
            5,
            impl="deepselect",
        )
    with pytest.raises(ValueError, match="2D float32"):
        radix_topk(
            torch.zeros((2, 2, 256), dtype=torch.float32, device="npu"),
            5,
            impl="deepselect",
        )
    with pytest.raises(ValueError, match="non-empty"):
        radix_topk(
            torch.empty((0, 256), dtype=torch.float32, device="npu"),
            5,
            impl="deepselect",
        )
    with pytest.raises(ValueError, match="0 < k"):
        radix_topk(
            torch.zeros((2, 256), dtype=torch.float32, device="npu"),
            0,
            impl="deepselect",
        )

    backend = Mock()
    backend.get_stride_requirement.return_value = (32, 32)
    with patch.object(_MOD, "_get_deep_select", return_value=backend):
        with pytest.raises(ValueError, match="multiple of 32"):
            radix_topk(
                torch.zeros((2, 257), dtype=torch.float32, device="npu"),
                5,
                impl="deepselect",
            )

    with patch.object(_MOD, "_get_deep_select", return_value=None):
        with pytest.raises(RuntimeError, match="deep_select"):
            radix_topk(
                torch.zeros((2, 256), dtype=torch.float32, device="npu"),
                5,
                impl="deepselect",
            )


@pytest.mark.extra_checks
@pytest.mark.parametrize("exc_cls", [ImportError, OSError, RuntimeError])
def test_radix_topk_handles_deepselect_import_failures(monkeypatch, exc_cls):
    real_import = __import__

    def _failing_import(name, *args, **kwargs):
        if name == "deep_select":
            raise exc_cls("simulated load failure")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "deep_select", raising=False)
    monkeypatch.setattr("builtins.__import__", _failing_import)
    _MOD._get_deep_select.cache_clear()
    try:
        assert _MOD._get_deep_select() is None
    finally:
        _MOD._get_deep_select.cache_clear()
