"""Test row-wise gating used by SGLang's shared experts.

The NPU branch in qwen2_moe.py:_forward_shared_experts passes an output
of shape [tokens, hidden_size] and a gate of shape [tokens, 1].
Qwen/Qwen2-57B-A14B-Instruct has hidden_size=3584:
https://huggingface.co/Qwen/Qwen2-57B-A14B-Instruct/blob/main/config.json
The 1/32-row model cases represent single-token decode and a small prefill
or decode batch. They are constructed scenarios, not captured model calls.
The performance shapes come from the legacy tests and remain synthetic.
"""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import assert_accuracy, check_accuracy
from tests.python.utils.common import get_skip_acc_check, require_test_impl
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

STANDARD = {
    "torch.float32": AccuracyStandard(atol=1e-5, rtol=1e-5),
    "torch.float16": AccuracyStandard(atol=1e-3, rtol=1e-3),
    "torch.bfloat16": AccuracyStandard(atol=1.6e-2, rtol=1.6e-2),
}

# These sizes come from the legacy kernel test and are also used for profiling.
PERF_SHAPES = [(1, 4096), (32, 4096), (128, 5120)]
ACCURACY_CASES = [
    pytest.param(shape, True, False, id=f"{shape[0]}x{shape[1]}-column-gate")
    for shape in PERF_SHAPES
] + [
    pytest.param((1, 3584), True, False, id="qwen2-57b-a14b-single-token"),
    pytest.param((32, 3584), True, False, id="qwen2-57b-a14b-32-tokens"),
    pytest.param((1, 1), False, False, id="minimum-vector-gate"),
    # More rows than vector cores, a masked column tail, and two strided inputs.
    pytest.param((257, 33), False, True, id="strided-row-loop-and-tail"),
]


def generate_data(shape, column_gate, strided, dtype):
    torch.npu.manual_seed(42)
    rows, width = shape
    if strided:
        x = torch.randn((width, rows), dtype=dtype).T
        gate = torch.randn(rows * 2, dtype=dtype)[::2]
    else:
        x = torch.randn(shape, dtype=dtype)
        gate = torch.randn(rows, dtype=dtype)
    if column_gate:
        gate = gate[:, None]
    return x, gate


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape,column_gate,strided", ACCURACY_CASES)
def test_fused_sigmoid_mul_broadcast(shape, column_gate, strided, dtype):
    from sgl_kernel_npu.operators.activation import fused_sigmoid_mul_broadcast

    x, gate = generate_data(shape, column_gate, strided, dtype)
    executor = check_accuracy(
        fused_sigmoid_mul_broadcast, args=(x, gate), standard=STANDARD
    )
    check_performance(
        executor, enable_perf=shape in PERF_SHAPES and dtype == torch.bfloat16
    )


def test_gate_broadcasts_per_row(impl_pair):
    from sgl_kernel_npu.operators.activation import fused_sigmoid_mul_broadcast

    if get_skip_acc_check():
        pytest.skip("Accuracy checks are disabled")
    impl = impl_pair[0]
    require_test_impl(fused_sigmoid_mul_broadcast, impl)
    x = torch.ones((3, 3), dtype=torch.float32)
    gate = torch.tensor([0.0, 20.0, -20.0], dtype=x.dtype)
    # Square input would also accept a gate broadcast across columns.
    expected = torch.tensor(
        [[0.5, 0.5, 0.5], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]], dtype=x.dtype
    )
    result = fused_sigmoid_mul_broadcast(x, gate, impl=impl)
    assert_accuracy(result, expected, STANDARD)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "x_shape,gate_shape,message",
    [
        ((3,), (3,), "x must be 2-D"),
        ((3, 5), (2,), "gate must be"),
        ((3, 5), (1, 3), "2-D gate must have shape"),
    ],
    ids=["x-rank", "gate-length", "gate-shape"],
)
def test_invalid_inputs(x_shape, gate_shape, message):
    from sgl_kernel_npu.operators.activation import fused_sigmoid_mul_broadcast

    x = torch.empty(x_shape)
    gate = torch.empty(gate_shape)
    with pytest.raises(ValueError, match=message):
        fused_sigmoid_mul_broadcast(x, gate)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((0, 2048), id="empty-d2048"),
        pytest.param((4, 0), id="empty-dim-d0"),
        pytest.param((1, 2048), id="decode-b1-d2048"),
        pytest.param((32, 2048), id="decode-b32-d2048"),
        pytest.param((128, 2048), id="verify-b128-d2048"),
        pytest.param((17, 3584), id="non-pow2-d3584"),
        pytest.param((17, 5120), id="tiled-d5120"),
    ],
)
def test_fused_gate_sigmoid_mul_add(shape, dtype):
    from sgl_kernel_npu.operators.activation import fused_gate_sigmoid_mul_add

    rows, width = shape
    torch.npu.manual_seed(42 + rows + width)
    h = torch.randn((rows, width), dtype=dtype, device="npu") * 0.1
    w = torch.randn((width,), dtype=dtype, device="npu") * 0.1
    s = torch.randn((rows, width), dtype=dtype, device="npu")
    r = torch.randn((rows, width), dtype=dtype, device="npu")

    check_accuracy(
        fused_gate_sigmoid_mul_add,
        args=(h, w, s),
        kwargs={"final_hidden_states": r},
        mutable_kwargs=("final_hidden_states",),
        standard=STANDARD,
    )


@pytest.mark.parametrize("weight_layout", ["1d", "row_2d", "col_2d"])
@pytest.mark.parametrize("noncontig", [False, True], ids=["contig", "noncontig"])
def test_fused_gate_sigmoid_mul_add_layouts(weight_layout, noncontig):
    """Cover non-contiguous copy-back on final_hidden_states and [1, D]/[D, 1] weights."""
    from sgl_kernel_npu.operators.activation import fused_gate_sigmoid_mul_add

    rows, width = 17, 192
    dtype = torch.bfloat16
    torch.npu.manual_seed(101 + int(noncontig))
    if noncontig:
        h = (torch.randn((width, rows), dtype=dtype, device="npu") * 0.1).T
        s = torch.randn((width, rows), dtype=dtype, device="npu").T
        r = torch.randn((width, rows), dtype=dtype, device="npu").T
        assert not h.is_contiguous()
        assert not s.is_contiguous()
        assert not r.is_contiguous()
    else:
        h = torch.randn((rows, width), dtype=dtype, device="npu") * 0.1
        s = torch.randn((rows, width), dtype=dtype, device="npu")
        r = torch.randn((rows, width), dtype=dtype, device="npu")

    w_base = torch.randn((width,), dtype=dtype, device="npu") * 0.1
    if weight_layout == "1d":
        w = w_base
    elif weight_layout == "row_2d":
        w = w_base.reshape(1, width)
    else:
        w = w_base.reshape(width, 1)

    orig_ptr = r.data_ptr()
    check_accuracy(
        fused_gate_sigmoid_mul_add,
        args=(h, w, s),
        kwargs={"final_hidden_states": r},
        mutable_kwargs=("final_hidden_states",),
        standard=STANDARD,
    )
    assert r.data_ptr() == orig_ptr
    assert (not r.is_contiguous()) is noncontig


@pytest.mark.parametrize(
    "h_dtype,w_dtype,s_dtype,r_dtype",
    [
        pytest.param(
            torch.bfloat16,
            torch.float32,
            torch.float16,
            torch.bfloat16,
            id="h_bf16-w_fp32-s_fp16-r_bf16",
        ),
        pytest.param(
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float16,
            id="h_fp16-w_bf16-s_fp32-r_fp16",
        ),
        pytest.param(
            torch.bfloat16,
            torch.float16,
            torch.bfloat16,
            torch.float32,
            id="h_bf16-w_fp16-s_bf16-r_fp32",
        ),
    ],
)
def test_fused_gate_sigmoid_mul_add_mixed_dtypes(h_dtype, w_dtype, s_dtype, r_dtype):
    """Independent {fp32, fp16, bf16} inputs are accepted and accumulated in FP32."""
    from sgl_kernel_npu.operators.activation import fused_gate_sigmoid_mul_add

    rows, width = 16, 128
    torch.npu.manual_seed(202)
    h = torch.randn((rows, width), dtype=h_dtype, device="npu") * 0.1
    w = torch.randn((width,), dtype=w_dtype, device="npu") * 0.1
    s = torch.randn((rows, width), dtype=s_dtype, device="npu")
    r = torch.randn((rows, width), dtype=r_dtype, device="npu")

    check_accuracy(
        fused_gate_sigmoid_mul_add,
        args=(h, w, s),
        kwargs={"final_hidden_states": r},
        mutable_kwargs=("final_hidden_states",),
        standard=STANDARD,
    )


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "case,message",
    [
        pytest.param("ndim", "2-D", id="rejects-3d-hidden"),
        pytest.param("shared_shape", "matching shapes", id="rejects-shared-shape"),
        pytest.param("final_shape", "matching shapes", id="rejects-final-shape"),
        pytest.param("weight_numel", "gate_weight numel", id="rejects-weight-numel"),
        pytest.param("bad_dtype_h", "Unsupported", id="rejects-int32-hidden"),
        pytest.param("bad_dtype_w", "Unsupported", id="rejects-int32-weight"),
        pytest.param("bad_dtype_s", "Unsupported", id="rejects-int32-shared"),
        pytest.param("bad_dtype_r", "Unsupported", id="rejects-int32-final"),
        pytest.param("cpu_device", "must be on an NPU", id="rejects-cpu-tensors"),
        pytest.param("cross_device", "same NPU device", id="rejects-cross-device"),
    ],
)
def test_fused_gate_sigmoid_mul_add_invalid_inputs(case, message):
    from sgl_kernel_npu.operators.activation import fused_gate_sigmoid_mul_add

    h = torch.empty((4, 16), dtype=torch.float32, device="npu")
    w = torch.empty((16,), dtype=torch.float32, device="npu")
    s = torch.empty((4, 16), dtype=torch.float32, device="npu")
    r = torch.empty((4, 16), dtype=torch.float32, device="npu")
    if case == "ndim":
        h = torch.empty((2, 2, 16), dtype=torch.float32, device="npu")
    elif case == "shared_shape":
        s = torch.empty((3, 16), dtype=torch.float32, device="npu")
    elif case == "final_shape":
        r = torch.empty((3, 16), dtype=torch.float32, device="npu")
    elif case == "weight_numel":
        w = torch.empty((8,), dtype=torch.float32, device="npu")
    elif case == "bad_dtype_h":
        h = torch.empty((4, 16), dtype=torch.int32, device="npu")
    elif case == "bad_dtype_w":
        w = torch.empty((16,), dtype=torch.int32, device="npu")
    elif case == "bad_dtype_s":
        s = torch.empty((4, 16), dtype=torch.int32, device="npu")
    elif case == "bad_dtype_r":
        r = torch.empty((4, 16), dtype=torch.int32, device="npu")
    elif case == "cpu_device":
        h, w, s, r = h.cpu(), w.cpu(), s.cpu(), r.cpu()
    elif case == "cross_device":
        w = w.cpu()
    with pytest.raises(ValueError, match=message):
        fused_gate_sigmoid_mul_add(h, w, s, r)
