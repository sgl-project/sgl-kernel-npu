"""Public multimax tests: bit-exact bf16, fp32 tolerance, edges and graph."""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    require_distinct_impls,
)
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

# bfloat16 must match the eager rounding chain bit for bit.
EXACT_BF16 = {"torch.bfloat16": AccuracyStandard(0, 0)}
FP32_STANDARD = {"torch.float32": AccuracyStandard(1e-6, 1e-5)}

DTYPES = [
    pytest.param(torch.bfloat16, id="bf16"),
    pytest.param(torch.float32, id="fp32"),
]

# ERNIE 5.5 Flash logits width after the LM Head. Token counts below are
# synthetic decode/prefill scenarios, not captured production calls.
VOCAB_WIDTH = 32768

# Performance-monitoring shapes: every accuracy case with mode="normal" on
# these shapes also runs check_performance (see test_multimax_main_shapes).
PERF_SHAPES = [
    (1, VOCAB_WIDTH),  # decode: one token per sequence.
    (16, VOCAB_WIDTH),  # small prefill batch.
    (128, VOCAB_WIDTH),  # medium prefill batch.
    (512, VOCAB_WIDTH),  # large prefill batch.
]

MAIN_SHAPES = [
    # Performance-monitoring production cases at the 32k vocabulary width.
    pytest.param((1, 32768), id="perf-decode-1x32k-token"),
    pytest.param((16, 32768), id="perf-prefill-16x32k-tokens"),
    pytest.param((128, 32768), id="perf-prefill-128x32k-tokens"),
    pytest.param((512, 32768), id="perf-prefill-512x32k-tokens"),
    # Supplementary token-count sweep at the same vocabulary width.
    pytest.param(
        (8, 32768),
        id="sweep-8x32k-tokens",
        marks=pytest.mark.extra_checks,
    ),
    pytest.param(
        (32, 32768),
        id="sweep-32x32k-tokens",
        marks=pytest.mark.extra_checks,
    ),
    pytest.param(
        (64, 32768),
        id="sweep-64x32k-tokens",
        marks=pytest.mark.extra_checks,
    ),
    pytest.param(
        (256, 32768),
        id="sweep-256x32k-tokens",
        marks=pytest.mark.extra_checks,
    ),
    pytest.param(
        (1024, 32768),
        id="sweep-1024x32k-tokens-max-prefill",
        marks=pytest.mark.extra_checks,
    ),
    # Edge shapes: unaligned widths, masked tails and 1-D inputs.
    # These small inputs use 2048-element tiles (4096 above 32768 elements).
    # 1025 is not a 2048 multiple; 3*1025 = 3075 elements use one full tile
    # plus a 1027-element masked tail.
    pytest.param((3, 1025), id="edge-3x1025-unaligned-width-tail"),
    # Width 4097 = 2*2048 + 1 with odd rows; 7*4097 = 28679 elements =
    # 14*2048 + 7, exercising a 7-element tail in the 2048-element tile path.
    pytest.param((7, 4097), id="edge-7x4097-2048block-tail"),
    # 9*4097 = 36873 > 32768 elements = 9*4096 + 9, exercising a 9-element
    # masked tail in the 4096-element tile path.
    pytest.param((9, 4097), id="edge-9x4097-4096block-tail"),
    # 1-D input of 1024 elements fits inside one masked 2048-element tile.
    pytest.param((1024,), id="edge-1d-1024-half-block"),
    # 1-D input of 1025 elements uses one tile with a partially masked tail.
    pytest.param((1025,), id="edge-1d-1025-tail"),
    # 0-D scalar input produces a 0-D output.
    pytest.param((), id="edge-scalar"),
    # Empty inputs return without launching; bf16 is also covered by the
    # dedicated empty-input test, so these stay supplementary for fp32.
    pytest.param(
        (0, 32768),
        id="edge-empty-rows",
        marks=pytest.mark.extra_checks,
    ),
    pytest.param(
        (0,),
        id="edge-empty-1d",
        marks=pytest.mark.extra_checks,
    ),
]

MAIN_MODES = [
    pytest.param("normal", id="normal"),
    # 100x standard-normal logits, far outside the trained thresholds.
    pytest.param(
        "large",
        id="large-logits",
        marks=pytest.mark.extra_checks,
    ),
]

TRAINED_RANGES = [-2.0, 1.0, -1.0, 2.0]
TRAINED_TS = [0.5, -0.25, 0.75, 0.125]


def generate_data(shape, dtype, mode="normal"):
    """Build logits and parameters for one numeric scenario.

    Modes:
    - ``normal``: standard-normal logits with the trained ranges/ts.
    - ``large``: 100x standard-normal logits, far outside the trained
      thresholds, exercising the quadratic branches and large-magnitude
      BF16 rounding.
    - ``ranges-zero``: all thresholds are zero, so the four branches meet at
      the origin.
    - ``ts-zero``: all coefficients are zero; the transform is the identity.
    - ``mixed-ts``: coefficients with mixed signs and larger magnitudes,
      exercising all four branches with non-default weights.
    - ``nonmonotonic-ranges``: thresholds not in ascending order (r0 > r1 and
      r2 > r3), verifying each branch reads the original ``x`` independently.
    """
    torch.npu.manual_seed(42)
    ranges = torch.tensor(TRAINED_RANGES, dtype=torch.bfloat16)
    ts = torch.tensor(TRAINED_TS, dtype=torch.bfloat16)
    if mode == "normal":
        x = torch.randn(shape, dtype=dtype)
    elif mode == "large":
        x = torch.randn(shape, dtype=dtype) * 100
    elif mode == "ranges-zero":
        x = torch.randn(shape, dtype=dtype)
        ranges = torch.zeros(4, dtype=torch.bfloat16)
    elif mode == "ts-zero":
        x = torch.randn(shape, dtype=dtype)
        ts = torch.zeros(4, dtype=torch.bfloat16)
    elif mode == "mixed-ts":
        x = torch.randn(shape, dtype=dtype)
        ts = torch.tensor([1.5, -0.75, 2.0, -0.5], dtype=torch.bfloat16)
    elif mode == "nonmonotonic-ranges":
        x = torch.randn(shape, dtype=dtype)
        ranges = torch.tensor([2.0, -1.0, 1.5, -2.0], dtype=torch.bfloat16)
    else:
        raise ValueError(f"unknown mode: {mode}")
    return x, ranges, ts


def _standard(dtype):
    return EXACT_BF16 if dtype == torch.bfloat16 else FP32_STANDARD


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mode", MAIN_MODES)
@pytest.mark.parametrize("shape", MAIN_SHAPES)
def test_multimax_main_shapes(shape, mode, dtype):
    from sgl_kernel_npu.operators.activation import multimax

    x, ranges, ts = generate_data(shape, dtype, mode)
    executor = check_accuracy(
        multimax,
        args=(x, ranges, ts),
        standard=_standard(dtype),
    )
    check_performance(
        executor,
        enable_perf=(mode == "normal" and shape in PERF_SHAPES),
    )


@pytest.mark.parametrize(
    "shape",
    [
        # Wider vocabularies beyond the 32k ERNIE width.
        pytest.param((1, 65536), id="wide64k-decode-1token"),
        pytest.param((1, 131072), id="wide128k-decode-1token"),
        pytest.param((16, 65536), id="wide64k-prefill-16tokens"),
        pytest.param(
            (128, 131072),
            id="wide128k-prefill-128tokens",
            marks=pytest.mark.extra_checks,
        ),
    ],
)
@pytest.mark.parametrize("dtype", DTYPES)
def test_multimax_wide_vocab(shape, dtype):
    from sgl_kernel_npu.operators.activation import multimax

    x, ranges, ts = generate_data(shape, dtype)
    check_accuracy(multimax, args=(x, ranges, ts), standard=_standard(dtype))


PARAMETER_SHAPES = [
    # Decode-like small aligned shape.
    pytest.param((1, 4096), id="decode-1x4k"),
    # Supplementary batch sweep.
    pytest.param(
        (64, 8192),
        id="batch64-8k",
        marks=pytest.mark.extra_checks,
    ),
    # Odd rows and a width one element past the 2048-element tile boundary.
    pytest.param((7, 4097), id="unaligned-7x4097"),
]

PARAMETER_MODES = [
    pytest.param("ranges-zero", id="ranges-zero"),
    pytest.param("ts-zero", id="ts-zero-identity"),
    pytest.param("mixed-ts", id="mixed-ts"),
    pytest.param("nonmonotonic-ranges", id="nonmonotonic-ranges"),
    # Baseline duplicates the main-shape normal coverage.
    pytest.param(
        "normal",
        id="normal-baseline",
        marks=pytest.mark.extra_checks,
    ),
]


@pytest.mark.parametrize("mode", PARAMETER_MODES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", PARAMETER_SHAPES)
def test_multimax_parameter_variants(shape, dtype, mode):
    from sgl_kernel_npu.operators.activation import multimax

    x, ranges, ts = generate_data(shape, dtype, mode)
    standard = _standard(dtype)
    if mode == "ts-zero":
        # The transform is the identity, so even float32 must match exactly.
        standard = {
            "torch.bfloat16": AccuracyStandard(0, 0),
            "torch.float32": AccuracyStandard(0, 0),
        }
    check_accuracy(multimax, args=(x, ranges, ts), standard=standard)


def test_multimax_threshold_values():
    from sgl_kernel_npu.operators.activation import multimax

    ranges = torch.tensor(TRAINED_RANGES, dtype=torch.bfloat16)
    ts = torch.tensor(TRAINED_TS, dtype=torch.bfloat16)
    base = ranges.reshape(1, 4).cpu()
    adjacent = torch.cat(
        [
            base,
            (base.view(torch.int16) + 1).view(torch.bfloat16),
            (base.view(torch.int16) - 1).view(torch.bfloat16),
            torch.zeros_like(base),
        ],
        dim=1,
    )
    x = adjacent.repeat(64, 8).npu()
    check_accuracy(multimax, args=(x, ranges, ts), standard=EXACT_BF16)


@pytest.mark.parametrize(
    "layout",
    [
        pytest.param("strided-slice", id="strided-slice"),
        pytest.param("transpose", id="dense-transpose"),
    ],
)
@pytest.mark.parametrize("dtype", DTYPES)
def test_multimax_noncontiguous_input(dtype, layout):
    from sgl_kernel_npu.operators.activation import multimax

    torch.npu.manual_seed(42)
    ranges = torch.tensor(TRAINED_RANGES, dtype=torch.bfloat16)
    ts = torch.tensor(TRAINED_TS, dtype=torch.bfloat16)
    if layout == "strided-slice":
        base = torch.randn((4, 4 * 4096), dtype=dtype)
        x = base[:, ::4]
    else:
        base = torch.randn((256, 64), dtype=dtype)
        x = base.T
    assert not x.is_contiguous()
    before = x.clone()
    check_accuracy(multimax, args=(x, ranges, ts), standard=_standard(dtype))
    if not get_skip_acc_check():
        assert torch.equal(x, before), "multimax modified its input"


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((0, 32768), id="empty-rows"),
        pytest.param((0,), id="empty-1d"),
        pytest.param((3, 0), id="empty-trailing"),
    ],
)
def test_multimax_empty_input(shape):
    from sgl_kernel_npu.operators.activation import multimax

    x, ranges, ts = generate_data(shape, torch.bfloat16)
    check_accuracy(multimax, args=(x, ranges, ts), standard=EXACT_BF16)


def _same_including_nan_inf(actual, expected):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False
    if not torch.equal(actual.isnan(), expected.isnan()):
        return False
    if not torch.equal(actual.isinf(), expected.isinf()):
        return False
    nan = actual.isnan()
    if not torch.equal(actual[~nan], expected[~nan]):
        return False
    return True


@pytest.mark.extra_checks
@pytest.mark.parametrize("dtype", DTYPES)
def test_multimax_nan_inf(dtype):
    from sgl_kernel_npu.operators.activation import multimax

    if get_skip_acc_check() is True:
        pytest.skip("Accuracy checks are disabled")
    impl, impl_ref = get_test_impls()
    require_distinct_impls(multimax, impl, impl_ref)
    ranges = torch.tensor(TRAINED_RANGES, dtype=torch.bfloat16)
    ts = torch.tensor(TRAINED_TS, dtype=torch.bfloat16)
    values = torch.tensor(
        [
            float("nan"),
            float("inf"),
            float("-inf"),
            0.0,
            -0.0,
            -2.0,
            1.0,
            -1.0,
            2.0,
            1e4,
            -1e4,
        ],
        dtype=dtype,
    )
    x = values.repeat(32).reshape(32, values.numel())
    actual = multimax(x, ranges, ts, impl=impl)
    expected = multimax(x, ranges, ts, impl=impl_ref)
    assert _same_including_nan_inf(actual, expected)


def _raw_bit_view(tensor):
    if tensor.dtype == torch.bfloat16:
        return tensor.contiguous().view(torch.int16)
    return tensor.contiguous().view(torch.int32)


@pytest.mark.parametrize("dtype", DTYPES)
def test_multimax_signed_zero_and_special_bits(dtype):
    """Signed zero, NaN and infinity semantics match the reference bit for bit."""
    from sgl_kernel_npu.operators.activation import multimax

    if get_skip_acc_check() is True:
        pytest.skip("Accuracy checks are disabled")
    impl, impl_ref = get_test_impls()
    require_distinct_impls(multimax, impl, impl_ref)
    values = torch.tensor(
        [
            float("nan"),
            float("inf"),
            float("-inf"),
            -0.0,
            0.0,
            -2.0,
            2.0,
        ],
        dtype=dtype,
        device="npu",
    )
    x = values.repeat(32).reshape(32, values.numel())
    scenarios = [
        # (name, ranges, ts)
        ("trained", TRAINED_RANGES, TRAINED_TS),
        ("zero-ranges-neg-ts", [0.0, 0.0, 0.0, 0.0], [-1.0, -1.0, -1.0, -1.0]),
        # r1 = +0.0 with x = -0.0 makes x - r1 = -0.0, which relu maps to +0.0.
        ("signed-zero-r1", [-2.0, 0.0, -1.0, 2.0], [-1.0, -1.0, -1.0, -1.0]),
        ("neg-zero-coeffs", [0.0, 0.0, 0.0, 0.0], [-0.0, -0.0, -0.0, -0.0]),
        ("mixed-zero-coeffs", TRAINED_RANGES, [-0.0, -0.0, 0.0, 0.0]),
    ]
    for name, range_values, ts_values in scenarios:
        ranges = torch.tensor(range_values, dtype=torch.bfloat16, device="npu")
        ts = torch.tensor(ts_values, dtype=torch.bfloat16, device="npu")
        actual = multimax(x, ranges, ts, impl=impl)
        expected = multimax(x, ranges, ts, impl=impl_ref)
        actual_nan = actual.isnan()
        expected_nan = expected.isnan()
        assert torch.equal(actual_nan, expected_nan), name
        assert torch.equal(actual.isinf(), expected.isinf()), name
        actual_bits = _raw_bit_view(actual)
        expected_bits = _raw_bit_view(expected)
        not_nan = ~actual_nan
        assert torch.equal(actual_bits[not_nan], expected_bits[not_nan]), name
        if name == "signed-zero-r1":
            # The oriented scenario produces negative zero for x = -0.0; the
            # sign bit must match rather than collapsing to +0.0.
            assert (expected_bits[:, 3] < 0).all(), name
            assert torch.equal(actual_bits[:, 3], expected_bits[:, 3]), name


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "case,exc_type,message",
    [
        pytest.param(
            "x-not-tensor", TypeError, "x must be a torch.Tensor", id="x-not-tensor"
        ),
        pytest.param(
            "ranges-not-tensor",
            TypeError,
            "ranges and ts must be",
            id="ranges-not-tensor",
        ),
        pytest.param(
            "ts-not-tensor", TypeError, "ranges and ts must be", id="ts-not-tensor"
        ),
        pytest.param(
            "x-fp16", ValueError, "supports bfloat16 and float32", id="x-fp16"
        ),
        pytest.param("ranges-fp32", ValueError, "must be bfloat16", id="ranges-fp32"),
        pytest.param("ts-fp32", ValueError, "must be bfloat16", id="ts-fp32"),
        pytest.param("ranges-count", ValueError, r"shape \(4,\)", id="ranges-count"),
        pytest.param("ranges-2d", ValueError, r"shape \(4,\)", id="ranges-2d"),
        pytest.param("ts-2d", ValueError, r"shape \(4,\)", id="ts-2d"),
        pytest.param("ranges-strided", ValueError, "contiguous", id="ranges-strided"),
        pytest.param("ts-strided", ValueError, "contiguous", id="ts-strided"),
        pytest.param(
            "device-mismatch", ValueError, "same NPU device", id="device-mismatch"
        ),
        pytest.param(
            "ts-device-mismatch",
            ValueError,
            "same NPU device",
            id="ts-device-mismatch",
        ),
        pytest.param("x-cpu", ValueError, "requires an NPU", id="x-cpu"),
    ],
)
def test_multimax_rejects_invalid_inputs(case, exc_type, message):
    from sgl_kernel_npu.operators.activation import multimax

    ranges = torch.tensor(TRAINED_RANGES, dtype=torch.bfloat16)
    ts = torch.tensor(TRAINED_TS, dtype=torch.bfloat16)
    x = torch.randn(4, 128, dtype=torch.bfloat16)
    if case == "x-not-tensor":
        x = [1.0, 2.0]
    elif case == "ranges-not-tensor":
        ranges = TRAINED_RANGES
    elif case == "ts-not-tensor":
        ts = TRAINED_TS
    elif case == "x-fp16":
        x = x.to(torch.float16)
    elif case == "ranges-fp32":
        ranges = ranges.float()
    elif case == "ts-fp32":
        ts = ts.float()
    elif case == "ranges-count":
        ranges = ranges[:3].contiguous()
    elif case == "ranges-2d":
        ranges = ranges.reshape(1, 4)
    elif case == "ts-2d":
        ts = ts.reshape(2, 2)
    elif case == "ranges-strided":
        ranges = ranges.repeat(2)[::2]
    elif case == "ts-strided":
        ts = ts.repeat(2)[::2]
    elif case == "device-mismatch":
        ranges = ranges.cpu()
    elif case == "ts-device-mismatch":
        ts = ts.cpu()
    elif case == "x-cpu":
        x = x.cpu()
    with pytest.raises(exc_type, match=message):
        multimax(x, ranges, ts)


def test_multimax_graph_replay():
    from sgl_kernel_npu.operators.activation import multimax

    if get_skip_acc_check() is True:
        pytest.skip("Accuracy checks are disabled")
    impl, impl_ref = get_test_impls()
    require_distinct_impls(multimax, impl, impl_ref)
    x, ranges, ts = generate_data((16, 32768), torch.bfloat16)
    for _ in range(3):
        multimax(x, ranges, ts, impl=impl)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out = multimax(x, ranges, ts, impl=impl)
    for _ in range(5):
        x.normal_()
        graph.replay()
        torch.npu.synchronize()
        reference = multimax(x, ranges, ts, impl=impl_ref)
        assert torch.equal(out, reference)
