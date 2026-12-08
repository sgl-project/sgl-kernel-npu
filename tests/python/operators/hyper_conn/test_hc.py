"""HC4/H2560/L320 BF16 mix and combine, with FP32 production intermediates.

Independent CPU FP64 reference, BF16 output; atol=.005, rtol=.01.
Inputs and learned weights must remain unchanged; graph reads updated weights.
Qwen3.8-Flash-Next: H2560 * HC4 and low rank 320 are replicated under TP/EP.
Attention DP uses local token counts; verify B1/B8 * W4 gives T4/T32.
SGLang's gated layer-boundary adapter slices rows for SP, not hidden width;
T4096 / attention TP8 gives T512. PP also preserves the stream width.
Inputs are synthetic, not captured tensors.
"""

import pytest
import torch
from sgl_kernel_npu.operators.hyper_conn import hc_combine, hc_mix
from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

from tests.python.utils.accuracy import assert_accuracy, check_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    require_distinct_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

pytestmark = pytest.mark.skipif(
    get_hardware().generation not in {Generation.ARCH22, Generation.ARCH35},
    reason="These model operators target arch22 and arch35",
)

STANDARD = {"torch.bfloat16": AccuracyStandard(atol=0.005, rtol=0.01)}
OPERATORS = {"mix": hc_mix, "combine": hc_combine}
perf_shape = [1, 32, 4096]


def _cpu_inputs(op, rows):
    generator = torch.Generator(device="cpu").manual_seed(73)

    def rand(shape, scale=1.0):
        return (torch.randn(shape, generator=generator, device="cpu") * scale).to(
            torch.bfloat16
        )

    x = rand((rows, 10240))
    if op == "mix":
        return x, rand((320, 10240), 0.02), rand((10240, 320), 0.02), 4, 2560
    return rand((rows, 2560)), x, rand((rows, 10240)), rand((4, 10240), 0.02), 4, 2560


def generate_data(op, rows, row_offset=0):
    args = list(
        x.to("npu") if isinstance(x, torch.Tensor) else x for x in _cpu_inputs(op, rows)
    )
    # SP rank 1's residual is a contiguous row view with a nonzero offset.
    for index in [0] if op == "mix" else [0, 1, 2]:
        x = args[index]
        if row_offset:
            backing = torch.zeros(
                (rows + row_offset, x.shape[1]), dtype=x.dtype, device=x.device
            )
            args[index] = backing[row_offset:].copy_(x)
            assert args[index].storage_offset() == row_offset * x.shape[1]
    return tuple(args)


@pytest.mark.parametrize("op", ["mix", "combine"])
@pytest.mark.parametrize(
    "rows,row_offset",
    [
        pytest.param(1, 0, id="qwen3-8-flash-next-decode-b1-h10240"),
        pytest.param(8, 0, id="qwen3-8-flash-next-decode-b8-h10240"),
        pytest.param(4, 0, id="qwen3-8-flash-next-verify-b1-w4-t4-h10240"),
        pytest.param(32, 0, id="qwen3-8-flash-next-verify-b8-w4-t32-h10240"),
        pytest.param(4096, 0, id="qwen3-8-flash-next-prefill-t4096-h10240"),
        pytest.param(
            512, 512, id="qwen3-8-flash-next-sp8-prefill-local-t512-offset512"
        ),
        pytest.param(0, 0, id="edge-empty"),
        pytest.param(33, 0, id="edge-row-tail-r33"),
        pytest.param(8193, 0, id="edge-chunk-tail-r8193"),
    ],
)
def test_hc_accuracy(op, rows, row_offset):
    # Mix reduces four groups; combine adds a gated block to each residual group.
    args = generate_data(op, rows, row_offset)
    saved = [x.clone() for x in args if isinstance(x, torch.Tensor)]
    executor = check_accuracy(OPERATORS[op], args=args, standard=STANDARD)
    assert executor().is_contiguous()
    _assert_unchanged(args, saved)
    check_performance(executor, enable_perf=rows in perf_shape)


@pytest.mark.parametrize("op", ["mix", "combine"])
@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(8, id="qwen3-8-flash-next-decode-r8-h10240"),
        pytest.param(32, id="qwen3-8-flash-next-verify-b8-w4-t32-h10240"),
    ],
)
def test_hc_graph_input_and_weight_updates(op, rows):
    args = generate_data(op, rows)
    updates = [
        lambda x=x: x.mul_(-0.5).add_(0.03125)
        for x in args
        if isinstance(x, torch.Tensor)
    ]
    _check_graph_updates(OPERATORS[op], args, updates, standard=STANDARD)


@pytest.mark.extra_checks
@pytest.mark.parametrize("op", ["mix", "combine"])
@pytest.mark.parametrize("bad", ["dtype", "shape", "layout", "hc"])
def test_hc_rejects_metadata(op, bad):
    args = list(generate_data(op, 1))
    if bad == "dtype":
        args[0] = args[0].float()
    elif bad == "shape":
        args[0] = args[0][:, :-1].contiguous()
    elif bad == "layout":
        args[0] = torch.stack((args[0], args[0]), -1)[..., 0]
    else:
        args[-2] = 5
    with pytest.raises(ValueError):
        OPERATORS[op](*args)


@pytest.mark.extra_checks
def test_hc_combine_cancellation():
    args = list(generate_data("combine", 1))
    block, _, normed, weight = args[:4]
    gate = 2 * torch.sigmoid(normed.cpu().double() @ weight.cpu().double().T / 4)
    args[1] = (
        (-(block.cpu().double()[:, None, :] * gate[:, :, None]))
        .flatten(1)
        .to(device=block.device, dtype=block.dtype)
    )
    check_accuracy(hc_combine, args=args, standard=STANDARD)


@pytest.mark.parametrize("rows", [0, 1, 8, 32, 512, 8193])
def test_hc_combine_with_norm_accuracy(rows):
    impl, impl_ref = get_test_impls()
    if get_skip_acc_check() is True:
        require_test_impl(hc_combine, impl)
    else:
        require_distinct_impls(hc_combine, impl, impl_ref)
    args = generate_data("combine", rows)
    generator = torch.Generator(device="cpu").manual_seed(97)
    norm_weight = (
        (torch.randn(10240, generator=generator, device="cpu") * 0.1)
        .to(torch.bfloat16)
        .to(args[0].device)
    )
    out, out_norm = hc_combine(
        *args, norm_weight=norm_weight, norm_eps=1e-6, impl=impl
    )
    assert out.is_contiguous() and out_norm.is_contiguous()
    if get_skip_acc_check() is not True:
        ref, ref_norm = hc_combine(
            *args, norm_weight=norm_weight, norm_eps=1e-6, impl=impl_ref
        )
        assert_accuracy(out, ref, STANDARD)
        assert_accuracy(out_norm, ref_norm, STANDARD)


@pytest.mark.parametrize(
    "rows,hc,hs,lowrank",
    [
        pytest.param(4, 4, 2048, 256, id="qwen4-35b-a3b-hc4-hs2048-l256"),
        pytest.param(24, 4, 2048, 256, id="qwen4-35b-a3b-verify-r24"),
        pytest.param(40, 1, 1024, 128, id="general-hc1-hs1024-l128"),
        pytest.param(4, 5, 192, 48, id="general-odd-hc5-hs192-l48"),
        pytest.param(3, 4, 512, 100, id="general-unaligned-lowrank100"),
        pytest.param(2, 4, 5120, 256, id="general-wide-hs5120"),
        pytest.param(3, 3, 100, 32, id="general-unaligned-hs100"),
    ],
)
def test_hc_general_shapes_accuracy(rows, hc, hs, lowrank):
    impl, impl_ref = get_test_impls()
    if impl == "tilelang" and (hs % 64 != 0 or hs > 8192):
        pytest.skip("TileLang HC requires 64-aligned hs <= 8192")
    if get_skip_acc_check() is True:
        require_test_impl(hc_mix, impl)
    else:
        require_distinct_impls(hc_mix, impl, impl_ref)
    width = hc * hs
    g = torch.Generator(device="cpu").manual_seed(131 + rows + hc + hs)

    def rand(shape, scale=1.0):
        return (
            (torch.randn(shape, generator=g, device="cpu") * scale)
            .to(torch.bfloat16)
            .to("npu")
        )

    x = rand((rows, width))
    down = rand((lowrank, width), 0.02)
    up = rand((width, lowrank), 0.02)
    mix_args = (x, down, up, hc, hs)
    out_mix = hc_mix(*mix_args, impl=impl)
    assert out_mix.shape == (rows, hs) and out_mix.is_contiguous()
    if get_skip_acc_check() is not True:
        ref_mix = hc_mix(*mix_args, impl=impl_ref)
        assert_accuracy(out_mix, ref_mix, STANDARD)

    block = rand((rows, hs))
    residual = rand((rows, width))
    normed = rand((rows, width))
    weight = rand((hc, width), 0.02)
    nw = rand((width,), 0.1)
    comb_args = (block, residual, normed, weight, hc, hs)
    out_c, out_cn = hc_combine(
        *comb_args, norm_weight=nw, norm_eps=1e-6, impl=impl
    )
    assert out_c.shape == (rows, width) and out_cn.shape == (rows, width)
    assert out_c.is_contiguous() and out_cn.is_contiguous()
    if get_skip_acc_check() is not True:
        ref_c, ref_cn = hc_combine(
            *comb_args, norm_weight=nw, norm_eps=1e-6, impl=impl_ref
        )
        assert_accuracy(out_c, ref_c, STANDARD)
        assert_accuracy(out_cn, ref_cn, STANDARD)


@pytest.mark.parametrize("rows", [0, 1, 8, 32, 128])
@pytest.mark.parametrize("with_norm", [False, True])
def test_hc_fused_down_and_precomputed_gates(rows, with_norm):
    hc, hs, lowrank = 4, 2048, 256
    width = hc * hs
    g = torch.Generator(device="cpu").manual_seed(211 + rows + int(with_norm))

    def rand(shape, scale=1.0):
        return (
            (torch.randn(shape, generator=g, device="cpu") * scale)
            .to(torch.bfloat16)
            .to("npu")
        )

    x = rand((rows, width))
    down = rand((lowrank, width), 0.02)
    bw = rand((hc, width), 0.02)
    # Pad fused weight to a multiple of 16 rows as callers do on arch22.
    pad = (16 - ((lowrank + hc) % 16)) % 16
    fused_down = torch.cat(
        [down, bw, torch.zeros((pad, width), dtype=down.dtype, device=down.device)],
        dim=0,
    ).contiguous()
    up = rand((width, lowrank), 0.02)
    block = rand((rows, hs))
    residual = rand((rows, width))
    nw = rand((width,), 0.1) if with_norm else None

    mix_tr, extra_tr = hc_mix(
        x, fused_down, up, hc, hs, return_extra_rows=hc, impl="triton"
    )
    mix_ref, extra_ref = hc_mix(
        x, fused_down, up, hc, hs, return_extra_rows=hc, impl="torch_native"
    )
    assert mix_tr.shape == (rows, hs) and extra_tr.shape == (rows, hc)
    if get_skip_acc_check() is not True and rows > 0:
        assert_accuracy(mix_tr, mix_ref, STANDARD)
        assert_accuracy(extra_tr, extra_ref, STANDARD)

    out_tr = hc_combine(
        block,
        residual,
        x,
        bw,
        hc,
        hs,
        norm_weight=nw,
        norm_eps=1e-6,
        precomputed_gates=extra_tr,
        impl="triton",
    )
    out_ref = hc_combine(
        block,
        residual,
        x,
        bw,
        hc,
        hs,
        norm_weight=nw,
        norm_eps=1e-6,
        precomputed_gates=extra_ref,
        impl="torch_native",
    )
    if with_norm:
        assert out_tr[0].is_contiguous() and out_tr[1].is_contiguous()
        if get_skip_acc_check() is not True and rows > 0:
            assert_accuracy(out_tr[0], out_ref[0], STANDARD)
            assert_accuracy(out_tr[1], out_ref[1], STANDARD)
    else:
        assert out_tr.is_contiguous()
        if get_skip_acc_check() is not True and rows > 0:
            assert_accuracy(out_tr, out_ref, STANDARD)


def _tensors(args):
    return [value for value in args if isinstance(value, torch.Tensor)]


def _assert_unchanged(args, saved):
    for value, before in zip(_tensors(args), saved):
        torch.testing.assert_close(value, before, atol=0, rtol=0, equal_nan=True)


def _check_graph_updates(
    operator, args, updates, *, standard=None, kwargs=None, compare=None
):
    """Capture the public default; compare each replay to an independent reference.

    updates mutate contents at stable addresses. References run outside capture.
    compare can supply a semantic comparator for nonunique TopK outputs.
    """
    kwargs = dict(kwargs or {})
    inputs = _tensors(args)
    pointers = [x.data_ptr() for x in inputs]
    for _ in range(3):
        operator(*args, **kwargs)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = operator(*args, **kwargs)
    for change in [None, *updates]:
        if change is not None:
            change()
        saved = [x.clone() for x in inputs]
        graph.replay()
        torch.npu.synchronize()
        if compare is None:
            reference = operator(*args, **kwargs, impl="torch_native")
            assert_accuracy(output, reference, standard)
        else:
            compare(output)
        assert [x.data_ptr() for x in inputs] == pointers
        _assert_unchanged(args, saved)
    return graph, output
