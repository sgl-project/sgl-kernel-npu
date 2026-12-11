import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import assert_accuracy, check_accuracy
from tests.python.utils.performance import check_performance


def generate_test_data(dtype, rows, gate, bias, contiguous=False):
    torch.npu.manual_seed(42)
    # Keep padded-row coverage while allowing contiguous model-shaped inputs.
    storage_width = 128 if contiguous else 256
    x = torch.randn(rows, storage_width, dtype=dtype)[:, :128]
    weight = (0.5 + torch.rand(128)).to(dtype)
    bias_value = (0.1 * torch.randn(128)).to(dtype) if bias else None
    z = torch.randn(rows, storage_width, dtype=dtype)[:, :128] if gate else None
    return x, weight, bias_value, z


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.float16, torch.bfloat16],
    ids=["fp32", "fp16", "bf16"],
)
@pytest.mark.parametrize(
    "rows,size,rms,gate,before,bias,eps,contiguous",
    [
        pytest.param(1, None, False, False, True, False, 1e-5, False, id="layernorm"),
        pytest.param(
            17,
            32,
            False,
            True,
            False,
            True,
            1e-5,
            False,
            id="layernorm-pre-gate-groups",
        ),
        pytest.param(
            17,
            64,
            False,
            True,
            True,
            True,
            1e-5,
            False,
            id="layernorm-post-gate-groups",
        ),
        pytest.param(3, 64, True, False, True, True, 1e-5, False, id="rmsnorm-bias"),
        pytest.param(
            3, 32, True, True, False, False, 1e-5, False, id="rmsnorm-pre-gate"
        ),
        pytest.param(
            3, 32, True, True, True, True, 1e-5, False, id="rmsnorm-post-gate"
        ),
        # Qwen3.5-35B-A3B flattens [T, 32 / TP, 128] before gated RMSNorm.
        # It uses eps=1e-6, no bias/groups and norm_before_gate=True.
        pytest.param(
            32,
            None,
            True,
            True,
            True,
            False,
            1e-6,
            True,
            id="qwen3-5-35b-a3b-decode-t1-tp1",
        ),
        pytest.param(
            128,
            None,
            True,
            True,
            True,
            False,
            1e-6,
            True,
            id="qwen3-5-35b-a3b-decode-t16-tp4",
        ),
        pytest.param(
            8192,
            None,
            True,
            True,
            True,
            False,
            1e-6,
            True,
            id="qwen3-5-35b-a3b-prefill-t256-tp1",
        ),
    ],
)
# Compare gating order, norm kind and group-major FP32 statistics with an independent output.
def test_layer_norm_fwd(rows, size, rms, gate, before, bias, eps, contiguous, dtype):
    from sgl_kernel_npu.operators.norm import layer_norm_fwd

    x, weight, bias_value, z = generate_test_data(dtype, rows, gate, bias, contiguous)
    executor = check_accuracy(
        layer_norm_fwd,
        args=(x, weight, bias_value, eps),
        kwargs={
            "z": z,
            "group_size": size,
            "norm_before_gate": before,
            "is_rms_norm": rms,
            "activation": "silu",
        },
    )
    out, mean, rstd = executor()
    groups = 128 // (128 if size is None else size)
    assert out.shape == x.shape and out.dtype == dtype
    assert rstd.shape == (rows * groups,) and rstd.dtype == torch.float32
    if rms:
        assert mean is None
    else:
        assert mean.shape == rstd.shape and mean.dtype == torch.float32
    check_performance(executor)


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.float16, torch.bfloat16],
    ids=["fp32", "fp16", "bf16"],
)
# Use separate preallocated outputs so accuracy cannot pass by comparing one shared buffer.
def test_layer_norm_preallocated_output(dtype):
    from sgl_kernel_npu.operators.norm import layer_norm_fwd

    x, weight, bias, z = generate_test_data(dtype, 3, True, True)
    x_before = x.clone()
    dut_storage = torch.full((3, 256), -17.0, dtype=dtype)
    ref_storage = torch.full_like(dut_storage, -17.0)
    dut_out, ref_out = dut_storage[:, :128], ref_storage[:, :128]
    kwargs = {"z": z, "group_size": 32, "is_rms_norm": True}
    expected = layer_norm_fwd(
        x, weight, bias, 1e-5, out=ref_out, impl="torch_native", **kwargs
    )
    actual = layer_norm_fwd(x, weight, bias, 1e-5, out=dut_out, impl="triton", **kwargs)
    assert actual[0] is dut_out and expected[0] is ref_out
    assert_accuracy(actual, expected)
    torch.testing.assert_close(
        dut_storage[:, 128:],
        torch.full_like(dut_storage[:, 128:], -17.0),
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(
        ref_storage[:, 128:],
        torch.full_like(ref_storage[:, 128:], -17.0),
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(x, x_before, atol=0, rtol=0)


@pytest.mark.parametrize(
    "dtype,before,rms,group_size,activation",
    [
        pytest.param(
            dtype,
            before,
            rms,
            group_size,
            activation,
            id=f"{dtype_id}-{gate_id}-{norm_id}-{activation}",
            marks=(
                ()
                if (dtype, rms, group_size, activation)
                == (torch.float32, True, None, "sigmoid")
                else pytest.mark.extra_checks
            ),
        )
        for dtype, dtype_id in [
            (torch.float32, "fp32"),
            (torch.float16, "fp16"),
            (torch.bfloat16, "bf16"),
        ]
        for before, gate_id in [(True, "post-gate"), (False, "pre-gate")]
        for rms, group_size, norm_id in [
            (True, None, "rmsnorm-full"),
            (True, 64, "rmsnorm-grouped"),
            (False, 64, "layernorm-grouped"),
        ]
        for activation in [None, "swish", "silu", "sigmoid"]
    ],
)
def test_layer_norm_fwd_activations(dtype, before, rms, group_size, activation):
    from sgl_kernel_npu.operators.norm import layer_norm_fwd

    x, weight, bias_value, z = generate_test_data(
        dtype, 64, True, not rms, contiguous=True
    )
    executor = check_accuracy(
        layer_norm_fwd,
        args=(x, weight, bias_value, 1e-6),
        kwargs={
            "z": z,
            "group_size": group_size,
            "norm_before_gate": before,
            "is_rms_norm": rms,
            "activation": activation,
        },
    )
    if executor.accuracy_checked and activation == "sigmoid" and dtype == torch.float32:
        out, _, _ = executor()
        swish_out, _, _ = executor(activation="swish")
        assert not torch.allclose(out, swish_out)


def test_layer_norm_fwd_activation_aliases_and_validation():
    from sgl_kernel_npu.implementation.torch_native.norm.layer_norm_fwd import (
        layer_norm_fwd as torch_native_layer_norm_fwd,
    )
    from sgl_kernel_npu.implementation.triton.norm.layer_norm_fwd import (
        layer_norm_fwd as triton_layer_norm_fwd,
    )
    from sgl_kernel_npu.operators.norm import (
        SUPPORTED_GATE_ACTIVATIONS as NORM_SUPPORTED_GATE_ACTIVATIONS,
    )
    from sgl_kernel_npu.operators.norm import layer_norm_fwd
    from sgl_kernel_npu.operators.norm.layer_norm_fwd import SUPPORTED_GATE_ACTIVATIONS
    from sgl_kernel_npu.utils.norm_utils import (
        SUPPORTED_GATE_ACTIVATIONS as SHARED_GATE_ACTIVATIONS,
    )

    assert SUPPORTED_GATE_ACTIVATIONS == ("swish", "silu", "sigmoid")
    assert NORM_SUPPORTED_GATE_ACTIVATIONS is SHARED_GATE_ACTIVATIONS
    assert SUPPORTED_GATE_ACTIVATIONS is SHARED_GATE_ACTIVATIONS
    x, weight, _, z = generate_test_data(torch.bfloat16, 48, True, False, True)
    default_out, _, _ = layer_norm_fwd(x, weight, None, 1e-6, z=z, is_rms_norm=True)
    none_out, _, _ = layer_norm_fwd(
        x, weight, None, 1e-6, z=z, is_rms_norm=True, activation=None
    )
    swish_out, _, _ = layer_norm_fwd(
        x, weight, None, 1e-6, z=z, is_rms_norm=True, activation="swish"
    )
    silu_out, _, _ = layer_norm_fwd(
        x, weight, None, 1e-6, z=z, is_rms_norm=True, activation="silu"
    )
    torch.testing.assert_close(default_out, swish_out, atol=0, rtol=0)
    torch.testing.assert_close(none_out, swish_out, atol=0, rtol=0)
    torch.testing.assert_close(swish_out, silu_out, atol=0, rtol=0)

    for fn in (layer_norm_fwd, triton_layer_norm_fwd):
        with pytest.raises(ValueError, match="Unsupported gated RMSNorm activation"):
            fn(x, weight, None, 1e-6, z=z, is_rms_norm=True, activation="gelu")

    out = torch.empty_like(x)
    rstd = torch.empty((x.shape[0], 1), dtype=torch.float32, device=x.device)
    with pytest.raises(ValueError, match="Unsupported gated RMSNorm activation"):
        torch_native_layer_norm_fwd(
            x.reshape(x.shape[0], 1, x.shape[1]),
            weight.reshape(1, 1, x.shape[1]),
            None,
            z.reshape(x.shape[0], 1, x.shape[1]),
            out.view(x.shape[0], 1, x.shape[1]),
            None,
            rstd,
            1e-6,
            True,
            True,
            "gelu",
        )


@pytest.mark.parametrize(
    "rows,size,rms,dtype",
    [
        pytest.param(1, 32, False, torch.float32, id="grouped-layernorm"),
        pytest.param(8192, None, True, torch.bfloat16, id="gated-rmsnorm-prefill"),
    ],
)
@pytest.mark.parametrize("activation", [None, "sigmoid"])
def test_layer_norm_without_statistics(rows, size, rms, dtype, activation):
    from sgl_kernel_npu.operators.norm import layer_norm_fwd

    x, weight, bias, z = generate_test_data(dtype, rows, True, not rms, True)
    out = torch.empty_like(x)
    executor = check_accuracy(
        layer_norm_fwd,
        args=(x, weight, bias, 1e-6),
        kwargs={
            "z": z,
            "group_size": size,
            "is_rms_norm": rms,
            "out": out,
            "return_stats": False,
            "activation": activation,
        },
        mutable_kwargs=("out",),
    )
    actual, mean, rstd = executor()
    assert actual is out
    assert mean is None and rstd is None
    check_performance(executor)
