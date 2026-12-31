"""Accuracy and metadata checks for fused_q_norm_rope.

Production geometry (ERNIE 5.5 Flash HCA/DSpark attention q path): head_dim=512,
rope_dim=64, BF16, eps=1e-6, with q a strided view of the merged [q_up | gate]
projection. Inputs are synthetic. Default cases cover production contiguous and
strided shapes plus one masked-tail edge; remaining shapes, modes, metadata and
utility checks are supplementary and marked ``extra_checks``.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")
from sgl_kernel_npu.operators.rope import fused_q_norm_rope

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

STANDARD = {
    "torch.bfloat16": AccuracyStandard(atol=1e-2, rtol=1e-2),
    # FP16 has ~1e-3 resolution and the kernel rounds the normalized value to
    # FP16 before applying RoPE; one-ulp differences in that intermediate can
    # shift the rotation result by a few 1e-3, so keep a 1e-2 absolute floor
    # while retaining the tighter 1e-3 relative tolerance.
    "torch.float16": AccuracyStandard(atol=1e-2, rtol=1e-3),
}

DTYPES = [
    pytest.param(torch.bfloat16, id="bf16"),
    pytest.param(torch.float16, id="fp16"),
]

# Production BF16 performance-monitoring shapes: ERNIE decode batch size 1 and
# batch sizes 3 and 128 (TP8 local head count 8, head dim 512, rope dim 64).
PERF_SHAPES = {(1, 8, 512, 64), (3, 8, 512, 64), (128, 8, 512, 64)}


def _cpu_snapshot(value):
    if value.is_complex():
        return torch.view_as_real(value).detach().cpu().clone()
    return value.detach().cpu().clone()


def _positions(batch, max_pos, dtype, mode, generator):
    if batch == 0:
        pos = torch.empty(0, dtype=torch.int64, device="cpu")
    elif mode == "random":
        pos = torch.randint(0, max_pos, (batch,), generator=generator, device="cpu")
    elif mode == "repeated":
        half = (batch + 1) // 2
        base = torch.randint(0, max_pos, (half,), generator=generator, device="cpu")
        pos = base.repeat_interleave(2)[:batch]
    elif mode == "nonmonotonic":
        steps = torch.arange(batch, dtype=torch.int64, device="cpu")
        pos = (
            torch.where(steps % 2 == 0, steps // 2, max_pos - 1 - steps // 2) % max_pos
        )
    elif mode == "monotonic":
        pos = torch.arange(batch, dtype=torch.int64, device="cpu") % max_pos
    else:
        raise ValueError(f"unknown position mode {mode}")
    return pos.to(dtype)


def make_case(
    batch,
    num_heads,
    head_dim,
    rope_dim,
    *,
    dtype=torch.bfloat16,
    eps=1e-6,
    freqs_mode="complex",
    pos_dtype=torch.int64,
    pos_mode="random",
    strided=False,
    gate_dim=0,
    max_pos=None,
    seed=0,
):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    if max_pos is None:
        max_pos = max(32, batch * 2, 1)
    angles = torch.randn(
        max_pos,
        rope_dim // 2,
        generator=generator,
        dtype=torch.float32,
        device="cpu",
    )
    real, imag = torch.cos(angles), torch.sin(angles)
    if freqs_mode == "complex":
        freqs = torch.complex(real, imag).contiguous()
    elif freqs_mode == "float32":
        freqs = torch.stack((real, imag), dim=-1).flatten(-2).contiguous()
    else:
        raise ValueError(f"unknown freqs mode {freqs_mode}")
    positions = _positions(batch, max_pos, pos_dtype, pos_mode, generator)

    q_up = num_heads * head_dim
    if strided:
        if gate_dim == 0:
            gate_dim = 256
        base = (
            torch.randn(
                batch,
                q_up + gate_dim,
                generator=generator,
                device="cpu",
            )
            .to(dtype)
            .npu()
        )
        q = base[:, :q_up].unflatten(1, (num_heads, head_dim))
    else:
        base = None
        q = (
            torch.randn(
                batch,
                num_heads,
                head_dim,
                generator=generator,
                device="cpu",
            )
            .to(dtype)
            .npu()
        )
    freqs = freqs.npu()
    positions = positions.npu()
    out = (
        torch.full(
            (batch, num_heads, head_dim),
            -7.0,
            dtype=dtype,
            device="cpu",
        )
        .npu()
        .contiguous()
    )
    return q, out, eps, freqs, positions, base


def run_accuracy_case(
    q,
    out,
    eps,
    freqs,
    positions,
    base=None,
    *,
    standard=STANDARD,
    enable_perf=False,
):
    skip_acc = get_skip_acc_check()
    if not skip_acc:
        q_before = _cpu_snapshot(q)
        freqs_before = _cpu_snapshot(freqs)
        positions_before = _cpu_snapshot(positions)
        base_before = None if base is None else _cpu_snapshot(base)
    executor = check_accuracy(
        fused_q_norm_rope,
        args=(q,),
        kwargs={
            "q_output": out,
            "eps": eps,
            "freqs_cis": freqs,
            "positions": positions,
        },
        mutable_kwargs=("q_output",),
        standard=standard,
    )
    if not skip_acc:
        assert torch.equal(_cpu_snapshot(q), q_before), "q_input was modified"
        assert torch.equal(_cpu_snapshot(freqs), freqs_before), "freqs_cis was modified"
        assert torch.equal(
            _cpu_snapshot(positions), positions_before
        ), "positions was modified"
        if base is not None:
            assert torch.equal(
                _cpu_snapshot(base), base_before
            ), "merged projection base (including gate columns) was modified"
    check_performance(executor, enable_perf=enable_perf)
    return executor


# Default: ERNIE 5.5 Flash production geometry plus one unaligned masked tail.
SHAPES = [
    pytest.param((1, 8, 512, 64), id="ernie-b1-decode-d512-r64"),
    pytest.param((3, 8, 512, 64), id="ernie-b3-d512-r64"),
    pytest.param((128, 8, 512, 64), id="ernie-b128-d512-r64"),
    pytest.param((7, 2, 100, 24), id="edge-masked-nonpow2-d100-r24"),
]

# Supplementary shapes: minimum/tiny inputs, full-rope tails, other model
# widths, non-power-of-two head/rope dimensions and the max head_dim bound.
SHAPES_EXTRA = [
    pytest.param((0, 1, 64, 32), id="empty-b0"),
    pytest.param((1, 1, 64, 32), id="decode-h1-d64-r32"),
    pytest.param((3, 4, 64, 64), id="full-rope-d64"),
    pytest.param((17, 8, 64, 32), id="t17-h8-d64-r32"),
    pytest.param((1, 4, 128, 64), id="decode-d128"),
    pytest.param((3, 8, 128, 128), id="full-rope-d128"),
    pytest.param((17, 4, 128, 32), id="t17-h4-d128-r32"),
    pytest.param((128, 8, 128, 64), id="t128-h8-d128-r64"),
    pytest.param((1, 1, 512, 64), id="decode-h1-d512-r64"),
    pytest.param((17, 8, 512, 64), id="ernie-b17-d512-r64"),
    pytest.param((17, 4, 512, 128), id="d512-r128"),
    pytest.param((17, 8, 512, 32), id="d512-r32"),
    pytest.param((5, 1, 512, 64), id="h1-d512-r64"),
    pytest.param((5, 4, 96, 48), id="masked-d96-r48"),
    pytest.param((3, 2, 2, 2), id="minimal-d2-r2"),
    pytest.param((1, 1, 2048, 256), id="edge-max-head-dim-2048"),
]


def _run_shape(shape, dtype, *, enable_perf=False):
    batch, num_heads, head_dim, rope_dim = shape
    q, out, eps, freqs, positions, base = make_case(
        batch,
        num_heads,
        head_dim,
        rope_dim,
        dtype=dtype,
        eps=1e-6,
        seed=11,
    )
    return run_accuracy_case(
        q, out, eps, freqs, positions, base, enable_perf=enable_perf
    )


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_shapes(shape, dtype):
    _run_shape(
        shape,
        dtype,
        enable_perf=(shape in PERF_SHAPES and dtype == torch.bfloat16),
    )


@pytest.mark.extra_checks
@pytest.mark.parametrize("shape", SHAPES_EXTRA)
@pytest.mark.parametrize("dtype", DTYPES)
def test_shapes_extra(shape, dtype):
    _run_shape(shape, dtype)


@pytest.mark.extra_checks
@pytest.mark.parametrize("eps", [None, 1e-6, 1e-5], ids=["none", "1e-6", "1e-5"])
@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((3, 8, 512, 64), id="ernie-d512-r64"),
        pytest.param((7, 4, 128, 64), id="d128-r64"),
    ],
)
@pytest.mark.parametrize("dtype", DTYPES)
def test_eps_modes(shape, eps, dtype):
    batch, num_heads, head_dim, rope_dim = shape
    q, out, eps, freqs, positions, base = make_case(
        batch,
        num_heads,
        head_dim,
        rope_dim,
        dtype=dtype,
        eps=eps,
        seed=13,
    )
    run_accuracy_case(q, out, eps, freqs, positions, base)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "freqs_mode,pos_dtype,pos_mode",
    [
        pytest.param("complex", torch.int32, "random", id="complex-int32-random"),
        pytest.param("complex", torch.int64, "repeated", id="complex-int64-repeated"),
        pytest.param(
            "float32",
            torch.int32,
            "nonmonotonic",
            id="fp32-int32-nonmonotonic",
        ),
        pytest.param("float32", torch.int64, "monotonic", id="fp32-int64-monotonic"),
    ],
)
@pytest.mark.parametrize("dtype", DTYPES)
def test_freqs_and_positions(freqs_mode, pos_dtype, pos_mode, dtype):
    q, out, eps, freqs, positions, base = make_case(
        9,
        4,
        128,
        64,
        dtype=dtype,
        eps=1e-6,
        freqs_mode=freqs_mode,
        pos_dtype=pos_dtype,
        pos_mode=pos_mode,
        max_pos=32,
        seed=17,
    )
    run_accuracy_case(q, out, eps, freqs, positions, base)


def _run_strided(shape, eps, dtype):
    batch, num_heads, head_dim = shape
    gate_dim = 4 * 64
    q, out, eps, freqs, positions, base = make_case(
        batch,
        num_heads,
        head_dim,
        64,
        dtype=dtype,
        eps=eps,
        strided=True,
        gate_dim=gate_dim,
        seed=19,
    )
    if batch > 0:
        assert q.stride(-1) == 1 and q.stride(-2) == head_dim
    if batch > 1:
        assert q.stride(0) == num_heads * head_dim + gate_dim
    return run_accuracy_case(q, out, eps, freqs, positions, base)


# Default: production strided view of merged [q_up | gate] projection.
@pytest.mark.parametrize(
    "shape,eps",
    [
        pytest.param((3, 8, 512), 1e-6, id="ernie-b3-d512-strided-merged-projection"),
    ],
)
@pytest.mark.parametrize("dtype", DTYPES)
def test_strided_q_input(shape, eps, dtype):
    _run_strided(shape, eps, dtype)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "shape,eps",
    [
        pytest.param((1, 4, 128), 1e-6, id="b1-d128-strided"),
        pytest.param((17, 8, 512), 1e-6, id="ernie-b17-d512-strided"),
        pytest.param((17, 8, 512), None, id="ernie-b17-d512-strided-eps-none"),
        pytest.param((0, 4, 128), 1e-6, id="empty-b0-strided"),
    ],
)
@pytest.mark.parametrize("dtype", DTYPES)
def test_strided_q_input_extra(shape, eps, dtype):
    _run_strided(shape, eps, dtype)


@pytest.mark.extra_checks
@pytest.mark.parametrize("dtype", DTYPES)
def test_output_overwritten_and_returned(dtype):
    q, out, eps, freqs, positions, base = make_case(
        17, 8, 512, 64, dtype=dtype, eps=1e-6, seed=23
    )
    assert torch.all(out == -7.0)
    executor = run_accuracy_case(q, out, eps, freqs, positions, base)
    if not get_skip_acc_check():
        result = executor()
        assert result is out
        assert not torch.equal(
            out.detach().cpu(),
            torch.full_like(out.detach().cpu(), -7.0),
        )


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "freqs_mode", ["complex", "float32"], ids=["complex64-table", "fp32-table"]
)
def test_inputs_not_modified(freqs_mode):
    if get_skip_acc_check():
        pytest.skip("Accuracy checks are disabled")
    impl, _ = get_test_impls()
    require_test_impl(fused_q_norm_rope, impl)
    q, out, eps, freqs, positions, base = make_case(
        9,
        4,
        128,
        64,
        eps=1e-5,
        freqs_mode=freqs_mode,
        seed=29,
    )
    q_before = _cpu_snapshot(q)
    freqs_before = _cpu_snapshot(freqs)
    positions_before = _cpu_snapshot(positions)
    result = fused_q_norm_rope(q, out, eps, freqs, positions, impl=impl)
    assert result is out
    assert torch.equal(_cpu_snapshot(q), q_before)
    assert torch.equal(_cpu_snapshot(freqs), freqs_before)
    assert torch.equal(_cpu_snapshot(positions), positions_before)


@pytest.mark.extra_checks
def test_zero_input_with_eps():
    q, out, eps, freqs, positions, base = make_case(3, 4, 128, 64, eps=1e-6, seed=31)
    q = torch.zeros_like(q)
    run_accuracy_case(q, out, eps, freqs, positions, base)


@pytest.mark.extra_checks
def test_empty_batch_returns_output():
    if get_skip_acc_check():
        pytest.skip("Accuracy checks are disabled")
    impl, _ = get_test_impls()
    require_test_impl(fused_q_norm_rope, impl)
    q, out, eps, freqs, positions, base = make_case(0, 4, 128, 64, eps=1e-6, seed=37)
    result = fused_q_norm_rope(q, out, eps, freqs, positions, impl=impl)
    assert result is out
    assert out.shape == (0, 4, 128)


@pytest.mark.extra_checks
def test_empty_heads_returns_output():
    if get_skip_acc_check():
        pytest.skip("Accuracy checks are disabled")
    impl, _ = get_test_impls()
    require_test_impl(fused_q_norm_rope, impl)
    q, out, eps, freqs, positions, base = make_case(3, 0, 128, 64, eps=1e-6, seed=37)
    assert q.shape == (3, 0, 128)
    result = fused_q_norm_rope(q, out, eps, freqs, positions, impl=impl)
    assert result is out
    assert out.shape == (3, 0, 128)


def _valid_inputs(seed=41):
    q, out, eps, freqs, positions, _ = make_case(2, 4, 64, 32, eps=1e-6, seed=seed)
    return {
        "q_input": q,
        "q_output": out,
        "eps": eps,
        "freqs_cis": freqs,
        "positions": positions,
    }


def _npu(size, dtype=torch.bfloat16):
    return torch.empty(size, dtype=dtype, device="cpu").npu()


BAD_CASES = [
    pytest.param(
        lambda d: d.update(
            q_input=torch.zeros((2, 4, 64), dtype=torch.float32, device="cpu").numpy()
        ),
        TypeError,
        id="q_input-not-tensor",
    ),
    pytest.param(
        lambda d: d.update(q_output=None), TypeError, id="q_output-not-tensor"
    ),
    pytest.param(
        lambda d: d.update(freqs_cis=torch.zeros((8, 16), device="cpu").numpy()),
        TypeError,
        id="freqs-not-tensor",
    ),
    pytest.param(
        lambda d: d.update(positions=[0, 1]), TypeError, id="positions-not-tensor"
    ),
    pytest.param(lambda d: d.update(eps="1e-6"), TypeError, id="eps-str"),
    pytest.param(lambda d: d.update(eps=True), TypeError, id="eps-bool"),
    pytest.param(lambda d: d.update(eps=float("nan")), ValueError, id="eps-nan"),
    pytest.param(lambda d: d.update(eps=float("inf")), ValueError, id="eps-inf"),
    pytest.param(lambda d: d.update(eps=-1e-6), ValueError, id="eps-negative"),
    pytest.param(lambda d: d.update(eps=0.0), ValueError, id="eps-zero"),
    pytest.param(
        lambda d: d.update(q_input=d["q_input"].reshape(8, 64)),
        ValueError,
        id="q_input-rank",
    ),
    pytest.param(
        lambda d: d.update(q_output=d["q_output"].reshape(-1)),
        ValueError,
        id="q_output-rank",
    ),
    pytest.param(
        lambda d: d.update(q_input=_npu((2, 4, 64), torch.float32)),
        ValueError,
        id="q_input-dtype",
    ),
    pytest.param(
        lambda d: d.update(q_output=_npu((2, 4, 64), torch.float16)),
        ValueError,
        id="q_output-dtype",
    ),
    pytest.param(
        lambda d: d.update(q_output=_npu((2, 4, 32))),
        ValueError,
        id="q_output-shape",
    ),
    pytest.param(
        lambda d: d.update(q_output=_npu((4, 2, 64)).transpose(0, 1)),
        ValueError,
        id="q_output-noncontig",
    ),
    pytest.param(
        lambda d: d.update(q_input=_npu((2, 64, 4)).transpose(1, 2)),
        ValueError,
        id="q_input-last-stride",
    ),
    pytest.param(
        lambda d: d.update(q_input=_npu((2, 4, 72))[:, :, :64]),
        ValueError,
        id="q_input-head-stride",
    ),
    pytest.param(
        lambda d: d.update(q_input=_npu((2, 1, 1)), q_output=_npu((2, 1, 1))),
        ValueError,
        id="head-dim-lt-2",
    ),
    pytest.param(
        lambda d: d.update(q_input=_npu((2, 1, 4096)), q_output=_npu((2, 1, 4096))),
        ValueError,
        id="head-dim-too-large",
    ),
    pytest.param(
        lambda d: d.update(freqs_cis=d["freqs_cis"].reshape(-1)),
        ValueError,
        id="freqs-rank",
    ),
    pytest.param(
        lambda d: d.update(freqs_cis=_npu((8, 64), torch.float16)),
        ValueError,
        id="freqs-dtype",
    ),
    pytest.param(
        lambda d: d.update(freqs_cis=_npu((8, 63), torch.float32)),
        ValueError,
        id="freqs-odd-rope-dim",
    ),
    pytest.param(
        lambda d: d.update(freqs_cis=_npu((8, 128), torch.float32)),
        ValueError,
        id="freqs-rope-dim-gt-head",
    ),
    pytest.param(
        lambda d: d.update(freqs_cis=_npu((8, 0), torch.float32)),
        ValueError,
        id="freqs-rope-dim-zero",
    ),
    pytest.param(
        lambda d: d.update(freqs_cis=_npu((64, 8), torch.float32).transpose(0, 1)),
        ValueError,
        id="freqs-noncontig",
    ),
    pytest.param(
        lambda d: d.update(freqs_cis=_npu((0, 16), torch.complex64)),
        ValueError,
        id="freqs-no-rows",
    ),
    pytest.param(
        lambda d: d.update(positions=d["positions"].unsqueeze(0)),
        ValueError,
        id="positions-rank",
    ),
    pytest.param(
        lambda d: d.update(positions=d["positions"].cpu().to(torch.int16).npu()),
        ValueError,
        id="positions-dtype",
    ),
    pytest.param(
        lambda d: d.update(positions=d["positions"][:1]),
        ValueError,
        id="positions-length",
    ),
    pytest.param(
        lambda d: d.update(positions=d["positions"].cpu()),
        ValueError,
        id="positions-device",
    ),
    pytest.param(
        lambda d: d.update(q_output=d["q_output"].cpu()),
        ValueError,
        id="q_output-device",
    ),
    pytest.param(
        lambda d: d.update(freqs_cis=_npu((8, 32), torch.complex64).cpu()),
        ValueError,
        id="freqs-device",
    ),
    pytest.param(
        lambda d: d.update(q_output=d["q_input"]),
        ValueError,
        id="q_output-aliases-q_input",
    ),
    pytest.param(
        lambda d: d.update(freqs_cis=d["q_output"].view(torch.float32).reshape(8, 32)),
        ValueError,
        id="q_output-aliases-freqs_cis",
    ),
]


@pytest.mark.extra_checks
@pytest.mark.parametrize("mutate,error", BAD_CASES)
def test_rejects_invalid_metadata(mutate, error):
    inputs = _valid_inputs()
    mutate(inputs)
    with pytest.raises(error):
        fused_q_norm_rope(
            inputs["q_input"],
            inputs["q_output"],
            inputs["eps"],
            inputs["freqs_cis"],
            inputs["positions"],
        )


@pytest.mark.extra_checks
def test_cpu_inputs_backend_contract():
    """torch_native accepts valid CPU tensors; triton rejects CPU tensors."""
    if get_skip_acc_check():
        pytest.skip("Accuracy checks are disabled")
    inputs = _valid_inputs(seed=43)
    cpu_args = (
        inputs["q_input"].cpu(),
        inputs["q_output"].cpu(),
        inputs["eps"],
        inputs["freqs_cis"].cpu(),
        inputs["positions"].cpu(),
    )
    impl, _ = get_test_impls()
    require_test_impl(fused_q_norm_rope, impl)
    if impl == "torch_native":
        result = fused_q_norm_rope(*cpu_args, impl=impl)
        assert result is cpu_args[1]
    else:
        with pytest.raises(ValueError, match="requires NPU tensors"):
            fused_q_norm_rope(*cpu_args, impl=impl)


@pytest.mark.extra_checks
def test_rejects_unknown_impl():
    from sgl_kernel_npu.operators.utils.registry import ImplementationNotFoundError

    inputs = _valid_inputs()
    with pytest.raises(ImplementationNotFoundError):
        fused_q_norm_rope(
            inputs["q_input"],
            inputs["q_output"],
            inputs["eps"],
            inputs["freqs_cis"],
            inputs["positions"],
            impl="missing",
        )
