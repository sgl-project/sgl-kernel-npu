import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance

perf_shape = [(8, 129280)]


def generate_test_data(rows, vocab, dtype, precomputed_noise, full_bias=False):
    temperatures = torch.ones(rows, dtype=torch.float32)
    if rows > 1 and not full_bias:
        temperatures[::2] = 0
    return {
        "base_logits": torch.randn(rows, vocab, dtype=dtype),
        "bias": torch.randn(rows, vocab if full_bias else vocab - 3, dtype=dtype),
        "temperatures": temperatures,
        "key": 1,
        "offset": torch.zeros(1, dtype=torch.int64),
        "step": 0,
        "step_dtype": dtype,
        "exp_noise": (
            torch.rand(rows, vocab, dtype=torch.float32) + 0.1
            if precomputed_noise
            else None
        ),
    }


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "rows,vocab",
    [
        pytest.param(1, 513, id="single-partial-tile"),
        pytest.param(8, 4097, id="batched-cross-tile"),
    ],
)
@pytest.mark.parametrize(
    "precomputed_noise", [True, False], ids=["external-noise", "philox"]
)
def test_markov_sample(rows, vocab, dtype, precomputed_noise):
    from sgl_kernel_npu.operators.sample import markov_sample_step_triton

    kwargs = generate_test_data(rows, vocab, dtype, precomputed_noise)
    executor = check_accuracy(markov_sample_step_triton, kwargs=kwargs)
    check_performance(executor, enable_perf=False)


@pytest.mark.parametrize(
    "rows,vocab,dtype",
    [pytest.param(8, 129280, torch.bfloat16, id="deepseek-v4-flash-b8")],
)
def test_markov_sample_deepseek_v4_flash(rows, vocab, dtype):
    from sgl_kernel_npu.operators.sample import markov_sample_step_triton

    # Full model vocabulary, BF16 logits and batch 8 as an example workload.
    kwargs = generate_test_data(rows, vocab, dtype, False, full_bias=True)
    executor = check_accuracy(markov_sample_step_triton, kwargs=kwargs)
    check_performance(executor, enable_perf=(rows, vocab) in perf_shape)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "softcap,vocab_limit",
    [
        pytest.param(30.0, None, id="softcap-only"),
        pytest.param(None, 3000, id="vocab-limit-only"),
        pytest.param(30.0, 3000, id="softcap-and-vocab-limit"),
    ],
)
@pytest.mark.parametrize(
    "precomputed_noise", [True, False], ids=["external-noise", "philox"]
)
def test_markov_sample_softcap_and_vocab_limit(
    dtype, softcap, vocab_limit, precomputed_noise
):
    from sgl_kernel_npu.operators.sample import markov_sample_step_triton

    device = torch.get_default_device()
    rows, vocab = 6, 4097
    kwargs = {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in generate_test_data(rows, vocab, dtype, precomputed_noise).items()
    }
    # Place a dominant spike past vocab_limit to verify masking excludes it,
    # and large magnitudes inside valid columns to exercise softcap saturation.
    kwargs["base_logits"] = kwargs["base_logits"] * 40.0
    if vocab_limit is not None:
        kwargs["base_logits"][:, vocab_limit:] = 1e4
    kwargs["softcap"] = softcap
    kwargs["vocab_limit"] = vocab_limit

    logits_triton = torch.empty((rows, vocab), dtype=dtype, device=device)
    logits_ref = torch.empty((rows, vocab), dtype=dtype, device=device)

    actual = markov_sample_step_triton(
        **kwargs, logits_out=logits_triton, impl="triton"
    )
    expected = markov_sample_step_triton(
        **kwargs, logits_out=logits_ref, impl="torch_native"
    )

    assert torch.equal(actual, expected)
    if vocab_limit is not None:
        assert (actual < vocab_limit).all()
        assert torch.isneginf(logits_triton[:, vocab_limit:]).all()
    if softcap is not None:
        finite = torch.isfinite(logits_triton)
        assert (logits_triton[finite].abs() <= softcap + 1e-2).all()
        atol = 1e-5 if dtype == torch.float32 else 1e-1
        rtol = 1e-5 if dtype == torch.float32 else 2e-2
        torch.testing.assert_close(
            logits_triton[finite].float(),
            logits_ref[finite].float(),
            atol=atol,
            rtol=rtol,
        )
    else:
        torch.testing.assert_close(logits_triton, logits_ref, atol=0, rtol=0)


@pytest.mark.parametrize("vocab_start", [1024, 1536], ids=["at-limit", "past-limit"])
def test_markov_sample_fully_excluded_vocab_limit_shard(vocab_start):
    from sgl_kernel_npu.operators.sample import markov_sample_step_triton

    device = torch.get_default_device()
    rows, shard_width, vocab_limit = 4, 1024, 1024
    dtype = torch.float32
    sentinel = 2147483647
    temps = torch.tensor([0.0, 1.0, 0.0, 0.7], dtype=torch.float32, device=device)
    offset = torch.zeros(1, dtype=torch.int64, device=device)

    rank1_base = torch.full((rows, shard_width), 1e4, dtype=dtype, device=device)
    rank1_bias = torch.randn(rows, shard_width, dtype=dtype, device=device)
    rank0_base = torch.randn(rows, shard_width, dtype=dtype, device=device)
    # All -inf row on rank 0 ensures excluded rank 1 cannot win an -inf tie.
    rank0_base[2] = float("-inf")
    rank0_bias = torch.randn(rows, shard_width, dtype=dtype, device=device)
    empty_bias = rank0_bias[:, :0]

    results = {}
    for impl in ("triton", "torch_native"):
        logits_out = torch.empty((rows, shard_width), dtype=dtype, device=device)
        standalone = markov_sample_step_triton(
            base_logits=rank1_base,
            bias=rank1_bias,
            temperatures=temps,
            key=11,
            offset=offset,
            step=3,
            step_dtype=dtype,
            vocab_start=vocab_start,
            logits_out=logits_out,
            vocab_limit=vocab_limit,
            impl=impl,
        )
        assert (standalone == sentinel).all()
        assert torch.isneginf(logits_out).all()

        captured = {}

        def _capture_rank1(partial, _captured=captured):
            _captured["rank1"] = partial
            return partial

        rank1_only = markov_sample_step_triton(
            base_logits=rank1_base,
            bias=rank1_bias,
            temperatures=temps,
            key=11,
            offset=offset,
            step=3,
            step_dtype=dtype,
            vocab_start=vocab_start,
            gather=_capture_rank1,
            vocab_limit=vocab_limit,
            impl=impl,
        )
        assert (rank1_only == sentinel).all()

        rank0_only = markov_sample_step_triton(
            base_logits=rank0_base,
            bias=rank0_bias,
            temperatures=temps,
            key=11,
            offset=offset,
            step=3,
            step_dtype=dtype,
            vocab_start=0,
            vocab_limit=vocab_limit,
            impl=impl,
        )
        gathered = markov_sample_step_triton(
            base_logits=rank0_base,
            bias=rank0_bias,
            temperatures=temps,
            key=11,
            offset=offset,
            step=3,
            step_dtype=dtype,
            vocab_start=0,
            gather=lambda p0, _captured=captured: torch.cat(
                [p0, _captured["rank1"]], dim=0
            ),
            vocab_limit=vocab_limit,
            impl=impl,
        )
        assert torch.equal(gathered, rank0_only)
        assert (gathered < vocab_limit).all()

        both_empty = markov_sample_step_triton(
            base_logits=rank0_base,
            bias=empty_bias,
            temperatures=temps,
            key=11,
            offset=offset,
            step=3,
            step_dtype=dtype,
            vocab_start=0,
            gather=lambda p0, _captured=captured: torch.cat(
                [p0, _captured["rank1"]], dim=0
            ),
            vocab_limit=vocab_limit,
            impl=impl,
        )
        assert (both_empty == sentinel).all()
        results[impl] = gathered

    assert torch.equal(results["triton"], results["torch_native"])


def test_markov_sample_softcap_near_zero_ordering():
    from sgl_kernel_npu.operators.sample import markov_sample_step_triton

    device = torch.get_default_device()
    base = torch.tensor(
        [[0.0, 1e-7], [-1e-7, 0.0], [-2e-7, -1e-7]],
        dtype=torch.float32,
        device=device,
    )
    bias = torch.zeros_like(base)
    temps = torch.zeros(base.shape[0], dtype=torch.float32, device=device)
    offset = torch.zeros(1, dtype=torch.int64, device=device)
    logits_triton = torch.empty_like(base)
    logits_ref = torch.empty_like(base)

    actual = markov_sample_step_triton(
        base_logits=base,
        bias=bias,
        temperatures=temps,
        key=1,
        offset=offset,
        step=0,
        step_dtype=torch.float32,
        logits_out=logits_triton,
        has_sampled_rows=False,
        softcap=30.0,
        impl="triton",
    )
    expected = markov_sample_step_triton(
        base_logits=base,
        bias=bias,
        temperatures=temps,
        key=1,
        offset=offset,
        step=0,
        step_dtype=torch.float32,
        logits_out=logits_ref,
        has_sampled_rows=False,
        softcap=30.0,
        impl="torch_native",
    )

    assert torch.equal(actual, expected)
    assert torch.equal(actual, torch.ones(3, dtype=torch.int64, device=device))
    assert (logits_triton[:, 1] > logits_triton[:, 0]).all()
    torch.testing.assert_close(logits_triton, logits_ref, atol=1e-12, rtol=1e-6)


@pytest.mark.extra_checks
def test_markov_sample_sharded_vocab_limit_and_softcap():
    from sgl_kernel_npu.operators.sample import markov_sample_step_triton

    device = torch.get_default_device()
    rows, shard_width, vocab_start, vocab_limit = 4, 1024, 1024, 1500
    dtype = torch.bfloat16
    base = torch.randn(rows, shard_width, dtype=dtype, device=device) * 30.0
    base[:, vocab_limit - vocab_start :] = 1e4
    bias = torch.randn(rows, shard_width, dtype=dtype, device=device)
    temps = torch.zeros(rows, dtype=torch.float32, device=device)
    offset = torch.zeros(1, dtype=torch.int64, device=device)

    logits_triton = torch.empty((rows, shard_width), dtype=dtype, device=device)
    logits_ref = torch.empty((rows, shard_width), dtype=dtype, device=device)
    actual = markov_sample_step_triton(
        base_logits=base,
        bias=bias,
        temperatures=temps,
        key=7,
        offset=offset,
        step=2,
        step_dtype=dtype,
        vocab_start=vocab_start,
        gather=lambda t: t,
        gather_logits=lambda t: t,
        logits_out=logits_triton,
        has_sampled_rows=False,
        softcap=30.0,
        vocab_limit=vocab_limit,
        impl="triton",
    )
    expected = markov_sample_step_triton(
        base_logits=base,
        bias=bias,
        temperatures=temps,
        key=7,
        offset=offset,
        step=2,
        step_dtype=dtype,
        vocab_start=vocab_start,
        gather=lambda t: t,
        gather_logits=lambda t: t,
        logits_out=logits_ref,
        has_sampled_rows=False,
        softcap=30.0,
        vocab_limit=vocab_limit,
        impl="torch_native",
    )
    assert torch.equal(actual, expected)
    assert torch.isneginf(logits_triton[:, vocab_limit - vocab_start :]).all()


@pytest.mark.extra_checks
def test_markov_sample_reuses_compilation_across_batch_and_step():
    from sgl_kernel_npu.implementation.triton.sample.markov_sample import (
        _markov_sample_finish_kernel,
        _markov_sample_partial_kernel,
    )
    from sgl_kernel_npu.operators.sample import markov_sample_step_triton

    device = torch.get_default_device()
    vocab, dtype = 2051, torch.bfloat16

    def _cache_size(kernel):
        if hasattr(kernel, "device_caches"):
            return sum(len(entry[0]) for entry in kernel.device_caches.values())
        return sum(len(entry) for entry in kernel.cache.values())

    def _run(rows, step, key):
        kwargs = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in generate_test_data(rows, vocab, dtype, False).items()
        }
        kwargs["step"] = step
        kwargs["key"] = key
        actual = markov_sample_step_triton(**kwargs, impl="triton")
        expected = markov_sample_step_triton(**kwargs, impl="torch_native")
        assert torch.equal(actual, expected)

    _run(1, 0, 1)
    partial_first = _cache_size(_markov_sample_partial_kernel)
    finish_first = _cache_size(_markov_sample_finish_kernel)

    for rows, step, key in ((2, 1, 2), (3, 2, 16), (8, 3, 17), (16, 4, 1024)):
        _run(rows, step, key)

    assert _cache_size(_markov_sample_partial_kernel) == partial_first
    assert _cache_size(_markov_sample_finish_kernel) == finish_first


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "version,expected",
    [
        ("3.2", True),
        ("3.2.0", True),
        ("3.2rc1", True),
        ("3.2.0.dev1", True),
        ("3.3", False),
        ("3.3rc1", False),
        ("3.6.0", False),
        ("4.0.0", False),
    ],
)
def test_triton_version_lt_33_parses_prereleases(version, expected):
    from sgl_kernel_npu.implementation.triton.sample._common import (
        _triton_version_lt_33,
    )

    assert _triton_version_lt_33(version) is expected


@pytest.mark.extra_checks
def test_is_arch35_caches_per_device(monkeypatch):
    import sys
    from types import SimpleNamespace

    from sgl_kernel_npu.implementation.triton.sample import _common

    calls = []

    def fake_get_device_info(dev_idx, attr):
        calls.append((dev_idx, attr))
        return (3510 if dev_idx == 0 else 2201), 0

    fake_acl = SimpleNamespace(rt=SimpleNamespace(get_device_info=fake_get_device_info))
    monkeypatch.setitem(sys.modules, "acl", fake_acl)
    _common._is_arch35_for_device.cache_clear()
    try:
        assert _common.is_arch35(0) is True
        assert _common.is_arch35(1) is False
        assert _common.is_arch35(torch.device("npu:0")) is True
        assert _common.is_arch35(torch.device("npu:1")) is False
        # Cached per device index: exactly one query per distinct device.
        assert [c[0] for c in calls] == [0, 1]
    finally:
        _common._is_arch35_for_device.cache_clear()


@pytest.mark.extra_checks
@pytest.mark.parametrize("impl", ["triton", "torch_native"])
@pytest.mark.parametrize(
    "bad_softcap",
    [0, 0.0, -1.0, float("inf"), float("-inf"), float("nan"), True, False],
)
def test_markov_sample_rejects_invalid_softcap(impl, bad_softcap):
    from sgl_kernel_npu.operators.sample import markov_sample_step_triton

    device = torch.get_default_device()
    base = torch.randn(2, 64, dtype=torch.bfloat16, device=device)
    bias = torch.zeros_like(base)
    temps = torch.zeros(2, dtype=torch.float32, device=device)
    offset = torch.zeros(1, dtype=torch.int64, device=device)
    with pytest.raises(ValueError, match="softcap"):
        markov_sample_step_triton(
            base_logits=base,
            bias=bias,
            temperatures=temps,
            key=1,
            offset=offset,
            step=0,
            step_dtype=torch.bfloat16,
            softcap=bad_softcap,
            impl=impl,
        )
