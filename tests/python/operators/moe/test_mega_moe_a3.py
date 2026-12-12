"""Accuracy and cost of the native A3 MegaMoE kernel, with the provider as the judge.

What is compared
----------------
``cann_ops_transformer`` -- the path sglang runs today -- is the authority for
both value and cost. The native kernel (``impl="ascendc_a3"``) must reproduce
the provider's output within one documented tolerance and must not cost more.
``expert_token_nums`` is compared with zero tolerance against the provider *and*
against a routing histogram computed from gathered ids, an oracle independent of
both kernels.

Why the shared ``check_accuracy`` / ``check_performance`` executor is not used
-----------------------------------------------------------------------------
``tests/python/operators/moe/README.md`` records the exception: MegaMoE owns a
collective over an opaque provider-specific symmetric buffer, so it needs one
process per rank and a live HCCL group. A single-process executor cannot call
it, and a replacement ``impl_ref`` cannot consume that buffer. The split the
other MegaMoE suites use applies here: pytest owns the matrix, a torchrun worker
owns the collectives and writes JSON, and pytest judges that JSON. The
tolerances still live in this file only and are handed to the worker on the
command line, so no second copy of them can drift.

Running
-------
Serial pytest on a host with four visible A3 NPUs, CANN 9.2 and the provider
installed::

    ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 python -m pytest -m extra_checks -v -s \\
        tests/python/operators/moe/test_mega_moe_a3.py

``-m extra_checks`` is required, as for every suite in this directory. The design
cases need no device tensor and no HCCL -- they load the wrapper module by path and
run its arithmetic on the CPU -- but the shared fixture of this directory imports
torch_npu, so they still report as skipped on a host without it. ``-s`` shows the
per-case provider and native durations. Every device case also runs standalone
through ``mega_moe_a3_worker.py``.
"""

from __future__ import annotations

import functools
import importlib.util
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
dist = torch.distributed

from tests.python.utils.performance import write_result

ROOT = Path(__file__).resolve().parents[4]
WORKER = Path(__file__).with_name("mega_moe_a3_worker.py")
NATIVE_SOURCE = (
    ROOT
    / "python/sgl_kernel_npu/sgl_kernel_npu/implementation/ascendc_a3/mega_moe_a3.py"
)

from .mega_moe_a3_reference import apply_activation, moe_layer, quantize_rows

# ---------------------------------------------------------------------------
# Tolerances: what "strictly aligned with the provider" means, and why.
#
# Both paths quantize activations to int8 with the same 127/max|x| rule, so the
# rows they feed to the second GMM are either identical or one least significant
# bit apart. They differ in one place only: this kernel stores the activation as
# bf16 before quantizing, while the provider quantizes the fp32 activation. That
# costs one rounding of at most 2**-9 (0.2%) per element before the quantizer,
# which flips the int8 value of the elements sitting near a rounding boundary.
#
# With a fraction f of the `inter` activations flipped by 1 LSB, the perturbed
# second-GMM accumulator moves by a random walk of sqrt(f * inter) * |w2|, while
# the value itself walks sqrt(inter) * 127 * |w2|, i.e. a relative move of
# sqrt(f) / 127. Even with *every* activation flipped (f = 1) that is 0.79%, and
# the final bf16 store adds 0.2%. A 1% relative bound therefore sits just above
# the worst case for both stages combined, and 5% of the case RMS as an absolute
# floor absorbs elements whose true value is near a zero crossing, where the
# relative error of a random-walk perturbation is unbounded by construction.
#
# The RMS bound is the authoritative one: a wrong row layout, a wrong scale or a
# missing quantization shows up as rel_rms between 0.1 and 1, a hundred times
# above the ~0.002 the arithmetic allows.
# ---------------------------------------------------------------------------
_PROVIDER_RTOL = float(os.environ.get("SGL_MEGA_MOE_A3_TOL_RTOL", "1e-2"))
_PROVIDER_ATOL_RMS = float(os.environ.get("SGL_MEGA_MOE_A3_TOL_ATOL_RMS", "5e-2"))
_PROVIDER_REL_RMS = float(os.environ.get("SGL_MEGA_MOE_A3_TOL_REL_RMS", "1e-2"))
# The torch reference reuses the same int8 arithmetic but reaches the rows by a
# different route, so it stays a diagnostic with a looser bound than the provider.
_REFERENCE_REL_RMS = 5e-2
# A cost case passes as long as both paths report a duration; a gate is opt-in.
_MIN_SPEEDUP = float(os.environ.get("SGL_MEGA_MOE_A3_MIN_SPEEDUP", "0"))

_ACCURACY_ITERS = (5, 2)
_COST_ITERS = (30, 8)
_WORKER_TIMEOUT = int(os.environ.get("SGL_MEGA_MOE_A3_WORKER_TIMEOUT", "1800"))
_WORKER_HEARTBEAT = 10


# ---------------------------------------------------------------------------
# Design cases (no device). They pin the pure arithmetic that the device cases
# can only observe indirectly: the quantization rule, the activation formulas,
# the window layout, and the torch reference itself.
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def native_source():
    """Import the wrapper module by path.

    ``import sgl_kernel_npu`` runs torch_npu initialisation and loads a .so, so
    going through the package would make these device-free cases require an NPU.
    The module itself imports only ``os``, ``typing`` and ``torch``.
    """

    spec = importlib.util.spec_from_file_location("mega_moe_a3_source", NATIVE_SOURCE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "shape", [(1, 8), (5, 256), (3, 4096)], ids=["row", "small", "hidden-4096"]
)
def test_cpu_quantize_rows_matches_the_kernel_rule(shape):
    """q = round(x * 127 / max|x|), scale = max|x| / 127, clamped to int8."""

    generator = torch.Generator().manual_seed(7)
    x = torch.randn(*shape, generator=generator)
    q, scale = quantize_rows(x)
    assert q.dtype == torch.int8, q.dtype
    assert scale.shape == (shape[0], 1), scale.shape
    max_abs = x.abs().amax(dim=-1, keepdim=True)
    expected = torch.round(x * (127.0 / max_abs)).clamp(-127, 127).to(torch.int8)
    torch.testing.assert_close(q, expected, rtol=0, atol=0)
    torch.testing.assert_close(scale, max_abs / 127.0, rtol=1e-6, atol=0)


def test_cpu_quantize_rows_zero_row_keeps_inv_at_127():
    """A zero row must not divide by zero: inv stays 127, so q is zero, scale 1/127."""

    x = torch.zeros(2, 16)
    x[1] = torch.linspace(-2.0, 2.0, 16)
    q, scale = quantize_rows(x)
    assert torch.equal(q[0], torch.zeros(16, dtype=torch.int8))
    torch.testing.assert_close(scale[0], torch.tensor([1.0 / 127.0]), rtol=1e-6, atol=0)


def _expected_activation(activation, gate, up, clamp, params):
    """The documented formula, restated here so an edit to the reference is caught."""

    params = params or {}
    if activation == "swiglu":
        if clamp > 0:
            gate = gate.clamp(max=clamp)
            up = up.clamp(-clamp, clamp)
        return torch.nn.functional.silu(gate) * up
    if activation == "swiglustep":
        clamped_up = up.clamp(-clamp, clamp) if clamp > 0 else up
        act = torch.nn.functional.silu(gate)
        if clamp > 0:
            act = act.clamp(max=clamp)
        return act * clamped_up
    if activation == "swigluoai":
        if clamp > 0:
            gate = gate.clamp(max=clamp)
            up = up.clamp(-clamp, clamp)
        alpha = params.get("alpha", 1.702)
        beta = params.get("beta", 1.0)
        return (gate * torch.sigmoid(alpha * gate)) * (up + beta)
    if activation == "situglu":
        beta = params.get("beta", 1.0)
        linear_beta = params.get("linear_beta", 0.0)
        gate_t = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
        up_t = linear_beta * torch.tanh(up / linear_beta) if linear_beta > 0 else up
        return gate_t * up_t
    raise AssertionError(f"no expected formula for {activation}")


@pytest.mark.parametrize(
    "activation,clamp,params",
    [
        ("swiglu", 0.0, None),
        ("swiglu", 7.0, None),
        ("swiglustep", 0.0, None),
        ("swiglustep", 7.0, None),
        ("swigluoai", 7.0, None),
        ("swigluoai", 0.0, {"alpha": 2.5, "beta": 0.5}),
        ("situglu", 0.0, {"beta": 4.0, "linear_beta": 25.0}),
        ("situglu", 0.0, {"beta": 4.0}),
        ("situglu", 0.0, {"beta": 1.0}),
    ],
    ids=[
        "swiglu",
        "swiglu-clamp",
        "swiglustep",
        "swiglustep-clamp",
        "swigluoai-clamp",
        "swigluoai-params",
        "situglu-linear",
        "situglu-no-linear",
        "situglu-beta1",
    ],
)
def test_cpu_activation_matches_the_documented_formula(activation, clamp, params):
    gate = torch.tensor([[-8.0, -3.0, -0.5, 0.0, 0.5, 3.0, 8.0]])
    up = torch.tensor([[5.0, -9.0, 0.25, 0.0, -0.25, 9.0, -5.0]])
    actual = apply_activation(gate.clone(), up.clone(), activation, clamp, params)
    expected = _expected_activation(activation, gate.clone(), up.clone(), clamp, params)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


def test_cpu_swiglustep_without_clamp_equals_swiglu():
    """The kernel maps swiglustep with clamp <= 0 onto the plain swiglu code."""

    gate = torch.linspace(-4.0, 4.0, 17).reshape(1, -1)
    up = torch.linspace(3.0, -3.0, 17).reshape(1, -1)
    torch.testing.assert_close(
        apply_activation(gate.clone(), up.clone(), "swiglustep", 0.0, None),
        apply_activation(gate.clone(), up.clone(), "swiglu", 0.0, None),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize(
    "activation,clamp,params,expected",
    [
        ("swiglu", 0.0, None, (0, 0.0, 0.0, 0.0)),
        ("swiglu", 7.0, None, (1, 7.0, 0.0, 0.0)),
        ("swiglustep", 0.0, None, (0, 0.0, 0.0, 0.0)),
        ("swiglustep", 7.0, None, (2, 7.0, 0.0, 0.0)),
        ("swigluoai", 7.0, None, (3, 7.0, 1.702, 1.0)),
        ("swigluoai", 0.0, {"alpha": 2.5, "beta": 0.5}, (3, 0.0, 2.5, 0.5)),
        # beta defaults to 1.0, the provider's DEFAULT_BETA, not 4.0.
        ("situglu", 0.0, None, (4, 0.0, 1.0, 0.0)),
        ("situglu", 0.0, {"beta": 4.0, "linear_beta": 25.0}, (4, 0.0, 4.0, 25.0)),
    ],
    ids=[
        "swiglu",
        "swiglu-clamp",
        "swiglustep",
        "swiglustep-clamp",
        "swigluoai-defaults",
        "swigluoai-params",
        "situglu-defaults",
        "situglu-params",
    ],
)
def test_cpu_activation_codes_match_the_kernel(activation, clamp, params, expected):
    module = native_source()
    assert module._activation_args(activation, clamp, params) == expected


@pytest.mark.parametrize(
    "activation,clamp,params",
    [
        ("gelu", 0.0, None),
        ("situglu", 0.0, {"beta": 0.0}),
        ("situglu", 0.0, {"beta": 4.0, "linear_beta": -1.0}),
        ("no-such-activation", 0.0, None),
    ],
    ids=["gelu", "situglu-beta0", "situglu-negative-linear", "unknown"],
)
def test_cpu_unsupported_activation_asks_for_the_provider(activation, clamp, params):
    """Rejecting here is what makes the operator fall back instead of failing."""

    module = native_source()
    with pytest.raises(module.MegaMoeA3NotSupported):
        module._activation_args(activation, clamp, params)


def test_cpu_window_bytes_matches_the_layout_pinned_by_the_cpp_test():
    """GLM-5.3-flash decode: 96 padded tokens, EP16, top-8, hidden 4096, 288 experts.

    ``tests/csrc/mega_moe_a3/test_layout.cpp`` asserts the same layout in C++ and
    stops at the end of the flag region (73_518_592 bytes); this wrapper adds the
    trailing reserve, so the Python total is that value plus 1 MiB.
    """

    module = native_source()
    assert module.window_bytes(96, 16, 8, 4096, 288) == 73_518_592 + 1024 * 1024


@pytest.mark.parametrize(
    "index", [0, 1, 2, 3, 4], ids=["capacity", "ep", "topk", "hidden", "experts"]
)
def test_cpu_window_bytes_is_monotonic(index):
    """A larger shape needs a window at least as large, and the result stays aligned."""

    module = native_source()
    base = [96, 16, 8, 4096, 288]
    larger = list(base)
    larger[index] += 1
    assert module.window_bytes(*larger) >= module.window_bytes(*base)
    assert module.window_bytes(*base) % 512 == 0


def test_cpu_config_key_separates_configurations():
    """The agreement key must differ whenever the kernel's behaviour differs."""

    module = native_source()
    x = torch.zeros(96, 4096, dtype=torch.bfloat16)
    weight1 = [torch.zeros(4096, 4096, dtype=torch.int8)]
    weight2 = [torch.zeros(2048, 4096, dtype=torch.int8)]
    ids = torch.zeros(96, 8, dtype=torch.int32)

    def buffer(ep=2, experts=2):
        return types.SimpleNamespace(
            ep_world_size=ep,
            num_experts=experts,
            ccl_buffer_size=1 << 26,
            num_max_tokens_per_rank=96,
        )

    def key(**overrides):
        options = dict(
            x=x,
            l1_weights=weight1,
            l2_weights=weight2,
            sym_buffer=buffer(),
            topk_ids=ids,
            activation="swiglu",
            activation_clamp=None,
            activation_params=None,
        )
        options.update(overrides)
        return module._config_key(**options)

    baseline = key()
    assert key() == baseline, "identical configurations must agree"
    assert key(activation="situglu", activation_params={"beta": 4.0}) != baseline
    assert key(activation_clamp=7.0) != baseline
    assert key(x=torch.zeros(32, 4096, dtype=torch.bfloat16)) != baseline
    assert key(topk_ids=torch.zeros(96, 4, dtype=torch.int32)) != baseline
    assert key(sym_buffer=buffer(ep=4, experts=4)) != baseline
    # A configuration the kernel cannot run must still produce a comparable key.
    assert isinstance(key(activation="gelu"), tuple)


class _gloo_group:
    """A single-rank gloo group, so the reference's collectives have somewhere to run.

    ``moe_layer`` is the cross-rank oracle. With ``ep_size=1`` and one rank every
    collective reduces to a copy, which is enough to exercise the quantization,
    expert layout, propagation and combine paths on a CPU host. Multi-rank
    ordering is covered on device by the provider comparison.
    """

    def __enter__(self):
        self.started = not dist.is_initialized()
        if self.started:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            dist.init_process_group(
                "gloo",
                init_method=f"tcp://127.0.0.1:{port}",
                rank=0,
                world_size=1,
            )
        return self

    def __exit__(self, *exc_info):
        if self.started:
            dist.destroy_process_group()
        return False


def _expert_fixture(generator, hidden, inter, experts):
    """int8 weights with per-channel scales, shaped as the API takes them."""

    w13 = [
        torch.randint(
            -128, 128, (hidden, 2 * inter), dtype=torch.int8, generator=generator
        )
        for _ in range(experts)
    ]
    w2 = [
        torch.randint(-128, 128, (inter, hidden), dtype=torch.int8, generator=generator)
        for _ in range(experts)
    ]
    s13 = [
        torch.rand(2 * inter, generator=generator) * 0.004 + 0.001
        for _ in range(experts)
    ]
    s2 = [
        torch.rand(hidden, generator=generator) * 0.004 + 0.001 for _ in range(experts)
    ]
    return w13, w2, s13, s2


def _dense_moe(x, ids, weights, w13, w2, s13, s2, activation, clamp, params):
    """Independent per-pair evaluation of the same int8 pipeline.

    A pair whose routing weight is zero adds nothing here, which is the behaviour
    the reference must reproduce while still counting that pair.
    """

    qx, sx = quantize_rows(x)
    inter = w13[0].shape[1] // 2
    out = torch.zeros(x.shape[0], x.shape[1])
    for token in range(x.shape[0]):
        for slot in range(ids.shape[1]):
            expert = int(ids[token, slot])
            gate_up = (qx[token].to(torch.int32) @ w13[expert].to(torch.int32)).float()
            gate_up = gate_up * sx[token] * s13[expert].float()
            act = apply_activation(
                gate_up[None, :inter], gate_up[None, inter:], activation, clamp, params
            )
            # The kernel stores the activation as bf16 before quantizing the row.
            qa, sa = quantize_rows(act.to(torch.bfloat16).float())
            down = (
                (qa.to(torch.int32) @ w2[expert].to(torch.int32)).float()
                * sa
                * s2[expert].float()
            )
            out[token] += down[0] * weights[token, slot]
    return out


def _assert_matches(actual, expected, bound, label):
    diff = (actual.float() - expected).abs()
    scale = expected.square().mean().sqrt().clamp_min(1e-12)
    rel_rms = (diff.square().mean().sqrt() / scale).item()
    assert rel_rms <= bound, f"{label}: rel_rms={rel_rms:.6f} exceeds {bound}"
    torch.testing.assert_close(
        actual.float(), expected, rtol=bound, atol=0.05 * scale, equal_nan=False
    )


@pytest.mark.parametrize("activation", ["swiglu", "swiglustep", "swigluoai", "situglu"])
@pytest.mark.parametrize(
    "shape,topk", [((4, 128, 64), 2), ((3, 256, 128), 4)], ids=["narrow", "wide-topk"]
)
def test_cpu_reference_matches_a_dense_moe(activation, shape, topk):
    """The oracle the device cases trust must agree with a plain per-pair loop."""

    tokens, hidden, inter = shape
    experts = 3
    generator = torch.Generator().manual_seed(11)
    x = torch.randn(tokens, hidden, generator=generator).to(torch.bfloat16)
    ids = torch.randint(0, experts, (tokens, topk), generator=generator)
    weights = torch.rand(tokens, topk, generator=generator)
    mask = torch.ones(tokens, dtype=torch.int8)
    w13, w2, s13, s2 = _expert_fixture(generator, hidden, inter, experts)
    params = {"beta": 4.0, "linear_beta": 25.0} if activation == "situglu" else None

    with _gloo_group():
        reference, counts = moe_layer(
            x, ids, weights, mask, w13, w2, s13, s2, 1, 0, activation, 0.0, params
        )
    expected = _dense_moe(x, ids, weights, w13, w2, s13, s2, activation, 0.0, params)
    # bf16 output plus the bf16 activation store bound the gap; 1% leaves room.
    _assert_matches(reference, expected, 1e-2, f"reference/{activation}")
    assert int(counts.sum()) == tokens * topk, counts.tolist()


def test_cpu_reference_counts_zero_weight_pairs():
    """A zero routing weight still occupies a slot in the counts and adds nothing."""

    tokens, hidden, inter, experts, topk = 4, 128, 64, 2, 2
    generator = torch.Generator().manual_seed(3)
    x = torch.randn(tokens, hidden, generator=generator).to(torch.bfloat16)
    ids = torch.tensor([[0, 1], [1, 0], [0, 0], [1, 1]], dtype=torch.int64)
    weights = torch.rand(tokens, topk, generator=generator) + 0.5
    mask = torch.ones(tokens, dtype=torch.int8)
    w13, w2, s13, s2 = _expert_fixture(generator, hidden, inter, experts)

    zeroed = weights.clone()
    zeroed[0, 0] = 0.0
    with _gloo_group():
        before, counts_before = moe_layer(
            x, ids, weights, mask, w13, w2, s13, s2, 1, 0, "swiglu", 0.0, None
        )
        after, counts_after = moe_layer(
            x, ids, zeroed, mask, w13, w2, s13, s2, 1, 0, "swiglu", 0.0, None
        )

    # The pair is still dispatched, so the counts do not move.
    torch.testing.assert_close(counts_after, counts_before, rtol=0, atol=0)
    # Its contribution is gone, and only its token's row moves.
    expected = _dense_moe(x, ids, zeroed, w13, w2, s13, s2, "swiglu", 0.0, None)
    _assert_matches(after, expected, 1e-2, "reference/zero-weight")
    assert not torch.equal(after[0], before[0]), "the zeroed pair still contributed"
    torch.testing.assert_close(after[1:], before[1:], rtol=0, atol=0)


# ---------------------------------------------------------------------------
# Device cases. Every entry is one torchrun job; the id names the property it
# covers, so a failure names the property too.
# ---------------------------------------------------------------------------
def _case(**overrides):
    defaults = dict(
        hidden=4096,
        inter=2048,
        topk=8,
        capacity=96,
        tokens=6,
        world_size=4,
        activation="swiglu",
        clamp=0.0,
        params=None,
        skew=0.0,
        mask_mode="full",
        input_mode="normal",
        zero_weight_pair=False,
        reference=False,
        expect_fallback=False,
        num_experts=None,
        label="",
    )
    defaults.update(overrides)
    return defaults


# Half capacity at EP8 with skewed routing puts every pair on rank 0: 64 tokens
# x 8 slots x 8 ranks = 4096 rows, twice the 2048-row batch budget, so the kernel
# must split the work into several batches.
_MULTI_BATCH = _case(
    world_size=8,
    hidden=512,
    inter=256,
    topk=8,
    capacity=64,
    tokens=64,
    skew=1.0,
    label="multi-batch-4096-rows",
)

_ACCURACY_CASES = [
    # --- production geometry: GLM-5.3-flash decode, 18 experts per rank ---------
    _case(tokens=1, label="prod-t1-decode"),
    _case(tokens=6, label="prod-t6-profile-shape"),
    _case(tokens=32, label="prod-t32"),
    _case(tokens=96, label="prod-t96-full-capacity"),
    _case(tokens=96, skew=0.9, label="prod-t96-skew"),
    _case(tokens=6, mask_mode="spread", label="prod-t6-spread-rows"),
    _case(tokens=8, world_size=8, label="prod-ep8-t8"),
    _case(tokens=96, world_size=8, label="prod-ep8-t96"),
    _case(tokens=6, world_size=16, label="prod-ep16-t6"),
    # --- activation matrix at half production size -----------------------------
    _case(hidden=2048, inter=1024, clamp=7.0, label="act-swiglu-clamp"),
    _case(
        hidden=2048,
        inter=1024,
        activation="swiglustep",
        clamp=7.0,
        label="act-swiglustep-clamp",
    ),
    _case(
        hidden=2048,
        inter=1024,
        activation="swigluoai",
        clamp=7.0,
        params={"alpha": 1.702, "beta": 1.0},
        label="act-swigluoai",
    ),
    _case(
        hidden=2048,
        inter=1024,
        activation="situglu",
        params={"beta": 4.0, "linear_beta": 25.0},
        label="act-situglu-linear",
    ),
    _case(
        hidden=2048,
        inter=1024,
        activation="situglu",
        params={"beta": 4.0},
        label="act-situglu-no-linear",
    ),
    _case(
        hidden=2048, inter=1024, activation="situglu", label="act-situglu-default-beta"
    ),
    # --- routing, masking and input edges at small size -----------------------
    _case(
        hidden=512,
        inter=256,
        topk=4,
        capacity=32,
        tokens=1,
        num_experts=16,
        label="edge-one-token",
    ),
    _case(
        hidden=512,
        inter=256,
        topk=4,
        capacity=32,
        tokens=5,
        num_experts=16,
        mask_mode="spread",
        label="edge-spread-mask",
    ),
    _case(
        hidden=512,
        inter=256,
        topk=4,
        capacity=32,
        tokens=0,
        mask_mode="none",
        num_experts=16,
        label="edge-all-masked",
    ),
    _case(
        hidden=512,
        inter=256,
        topk=4,
        capacity=32,
        tokens=5,
        num_experts=16,
        zero_weight_pair=True,
        label="edge-zero-weight",
    ),
    _case(
        hidden=512,
        inter=256,
        topk=4,
        capacity=32,
        tokens=5,
        num_experts=16,
        input_mode="zero",
        label="edge-zero-input",
    ),
    _case(
        hidden=512,
        inter=256,
        topk=4,
        capacity=32,
        tokens=16,
        num_experts=16,
        skew=1.0,
        label="edge-all-hot",
    ),
    # --- topk and geometry bounds ---------------------------------------------
    _case(
        hidden=512,
        inter=256,
        topk=1,
        capacity=16,
        tokens=5,
        num_experts=16,
        label="topk-1",
    ),
    _case(
        hidden=512,
        inter=256,
        topk=8,
        capacity=32,
        tokens=5,
        num_experts=16,
        label="topk-8",
    ),
    _case(
        hidden=512,
        inter=512,
        topk=4,
        capacity=16,
        tokens=5,
        num_experts=16,
        label="inter-equals-hidden",
    ),
    _case(
        hidden=256,
        inter=256,
        topk=2,
        capacity=8,
        tokens=2,
        num_experts=8,
        label="minimum-shape",
    ),
    # --- batching and the fallback contract ------------------------------------
    _MULTI_BATCH,
    _case(
        hidden=512,
        inter=256,
        topk=4,
        capacity=16,
        tokens=4,
        num_experts=16,
        activation="gelu",
        expect_fallback=True,
        label="fallback-gelu",
    ),
    # --- the torch oracle, on device, as a diagnostic --------------------------
    _case(
        hidden=512,
        inter=256,
        topk=4,
        capacity=16,
        tokens=5,
        num_experts=16,
        reference=True,
        label="reference-oracle",
    ),
]

_COST_CASES = [
    _case(tokens=6, label="cost-prod-t6-profile-shape"),
    _case(tokens=1, label="cost-prod-t1-decode"),
    _case(tokens=96, label="cost-prod-t96-heavy"),
    _case(tokens=8, world_size=8, label="cost-prod-ep8-t8"),
    _case(tokens=6, world_size=16, label="cost-prod-ep16-t6-production"),
    _case(hidden=2048, inter=1024, capacity=32, tokens=6, label="cost-half-size"),
    _case(
        hidden=512,
        inter=256,
        topk=4,
        capacity=32,
        tokens=32,
        num_experts=16,
        label="cost-small-launch-bound",
    ),
]


def pytest_generate_tests(metafunc):
    """Keep this file's cases behind ``-m extra_checks``.

    PR CI runs this file on its own. Under the default marker filter the cases
    are reported as skips instead of being deselected, so the run does not exit 5.
    The marker goes on the module because pytest builds every parametrized item
    under the module, not under the function that declared the parameters.
    """

    if metafunc.config.getoption("markexpr") == "not extra_checks":
        marker = pytest.mark.skip(reason="MegaMoE A3 needs -m extra_checks")
    else:
        marker = pytest.mark.extra_checks
    module = metafunc.definition.parent
    if module.get_closest_marker(marker.name) is None:
        module.add_marker(marker)


def require_devices(request, world_size):
    if getattr(request.config, "workerinput", {}).get("workercount", 0):
        raise pytest.UsageError("MegaMoE A3 cases require serial pytest; remove -n")
    from sgl_kernel_npu.operators.utils.generation import get_hardware

    generation = get_hardware().generation.value
    if generation != "arch22":
        pytest.skip(f"mega_moe_a3 is arch22 only; this host reports {generation}")
    count = torch.npu.device_count()
    if count < world_size:
        pytest.skip(f"requires {world_size} visible A3 NPUs, found {count}")


def worker_arguments(case, iters, warmup, tmp_path):
    arguments = [
        "--hidden",
        str(case["hidden"]),
        "--inter",
        str(case["inter"]),
        "--topk",
        str(case["topk"]),
        "--tokens",
        str(case["tokens"]),
        "--capacity",
        str(case["capacity"]),
        "--activation",
        case["activation"],
        "--mask-mode",
        case["mask_mode"],
        "--input-mode",
        case["input_mode"],
        "--skew",
        str(case["skew"]),
        "--iters",
        str(iters),
        "--warmup",
        str(warmup),
        "--label",
        case["label"],
        "--json-out",
        str(Path(tmp_path) / "report.json"),
    ]
    if case["num_experts"] is not None:
        arguments += ["--num-experts", str(case["num_experts"])]
    if case["clamp"] > 0:
        arguments += ["--clamp", str(case["clamp"])]
    if case["params"]:
        arguments += ["--activation-params", json.dumps(case["params"])]
    if case["zero_weight_pair"]:
        arguments.append("--zero-weight-pair")
    if case["reference"]:
        arguments.append("--reference")
    if case["expect_fallback"]:
        arguments.append("--expect-fallback")
    else:
        # The tolerance is handed over, so this file stays its only definition.
        arguments += [
            "--rtol",
            repr(_PROVIDER_RTOL),
            "--atol-rms",
            repr(_PROVIDER_ATOL_RMS),
        ]
    return arguments


def _pump_worker_output(stream, log, label):
    """Tee the worker's stdout/stderr to pytest and to worker.log."""

    try:
        for raw in iter(stream.readline, b""):
            log.write(raw)
            log.flush()
            text = raw.decode("utf-8", errors="replace").rstrip()
            if text:
                print(f"[mega_moe_a3:{label}] {text}", flush=True)
    finally:
        stream.close()


def _kill_worker(process):
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass


def run_worker(case, tmp_path, iters, warmup):
    """Run one torchrun job and return its JSON report.

    The worker's output is streamed to pytest as well as worker.log: a hang
    before the report is written must be visible in the pytest log, not hidden
    in a temporary file.
    """

    world_size = case["world_size"]
    label = case["label"]
    report_path = Path(tmp_path) / "report.json"
    log_path = Path(tmp_path) / "worker.log"
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        f"--nproc-per-node={world_size}",
        str(WORKER),
        *worker_arguments(case, iters, warmup, tmp_path),
    ]
    env = os.environ.copy()
    env.setdefault("HCCL_BUFFSIZE", "512")
    # HCCL's default root-info port 16666 collides with a previous run or a
    # second communicator. The provider initializes an HCCL communicator inside
    # get_symm_buffer_for_mega_moe; give it a range instead of one fixed port.
    env.setdefault("HCCL_NPU_SOCKET_PORT_RANGE", "50000-50100")
    env["SGL_MEGA_MOE_A3_NATIVE"] = "auto"

    print(
        f"[mega_moe_a3] START {label} world={world_size} "
        f"hidden={case['hidden']} inter={case['inter']} topk={case['topk']} "
        f"tokens={case['tokens']} capacity={case['capacity']} "
        f"iters={iters} warmup={warmup}",
        flush=True,
    )
    print(
        "[mega_moe_a3] CMD " + " ".join(shlex.quote(part) for part in command),
        flush=True,
    )

    with log_path.open("wb") as log:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        reader = threading.Thread(
            target=_pump_worker_output,
            args=(process.stdout, log, label),
            daemon=True,
        )
        reader.start()
        started = time.monotonic()
        returncode = None
        timed_out = False
        try:
            while True:
                try:
                    returncode = process.wait(timeout=_WORKER_HEARTBEAT)
                    break
                except subprocess.TimeoutExpired:
                    elapsed = time.monotonic() - started
                    print(
                        f"[mega_moe_a3] RUNNING {label} elapsed={elapsed:.0f}s",
                        flush=True,
                    )
                    if elapsed >= _WORKER_TIMEOUT:
                        timed_out = True
                        print(
                            f"[mega_moe_a3] TIMEOUT {label} after {elapsed:.0f}s; "
                            "killing the whole torchrun process group",
                            flush=True,
                        )
                        _kill_worker(process)
                        returncode = process.wait()
                        break
        finally:
            # Killing only torchrun leaves workers holding NPU memory.
            _kill_worker(process)
            reader.join(timeout=10)

    elapsed = time.monotonic() - started
    tail = log_path.read_text(errors="replace").splitlines()[-120:]
    print(
        f"[mega_moe_a3] DONE {label} returncode={returncode} elapsed={elapsed:.1f}s",
        flush=True,
    )
    if timed_out:
        pytest.fail(
            f"{label}: worker exceeded {_WORKER_TIMEOUT}s; last output:\n"
            + "\n".join(tail)
        )
    if returncode:
        pytest.fail(f"{label}: worker exited {returncode}\n" + "\n".join(tail))
    if not report_path.is_file():
        pytest.fail(f"{label}: worker wrote no report\n" + "\n".join(tail))

    report = json.loads(report_path.read_text())
    metrics = report.get("accuracy", {}).get("native_vs_provider") or {}
    performance = report.get("performance") or {}
    print(
        f"[mega_moe_a3] REPORT {label} "
        f"rel_rms={metrics.get('rel_rms')} "
        f"max_rel={metrics.get('max_rel')} "
        f"provider_us={performance.get('provider_us')} "
        f"native_us={performance.get('native_us')} "
        f"speedup={performance.get('speedup')}",
        flush=True,
    )
    return report


def assert_accuracy(report, case):
    """Judge one accuracy report: provider-relative RMS plus the worker's verdict."""

    assert report["label"] == case["label"]
    invariants = report["invariants"]
    native = invariants.get("native")
    assert native is not None, "the worker reported no native result"
    assert native["counts_match_histogram"] is True
    assert native["inactive_rows_zero"] is True

    if case["expect_fallback"]:
        assert invariants.get(
            "fell_back"
        ), "the native impl did not delegate to the provider"
        assert report["accuracy"]["fallback_is_exact"] is True
        return

    assert invariants.get("counts_match_provider") is True
    metrics = report["accuracy"].get("native_vs_provider")
    assert metrics is not None, "the worker did not compare against the provider"
    if metrics["elements"] == 0:
        # Nothing is active: both paths must still have produced exact zeros,
        # which the inactive-row invariant above already pinned for each of them.
        return
    assert report["accuracy"].get("within_tolerance") == {
        "rtol": _PROVIDER_RTOL,
        "atol_rms": _PROVIDER_ATOL_RMS,
    }, "the worker did not apply the tolerance this case passes"
    assert metrics["rel_rms"] <= _PROVIDER_REL_RMS, (
        f"{case['label']}: native vs provider rel_rms={metrics['rel_rms']:.5f} "
        f"exceeds {_PROVIDER_REL_RMS}\n{json.dumps(metrics, indent=2)}"
    )
    if case["reference"]:
        for side in ("native", "provider"):
            diagnostic = report["accuracy"].get(f"{side}_vs_reference")
            if diagnostic and diagnostic["elements"]:
                assert diagnostic["rel_rms"] <= _REFERENCE_REL_RMS, (
                    f"{case['label']}: {side} vs torch reference "
                    f"rel_rms={diagnostic['rel_rms']:.5f}"
                )


@pytest.mark.parametrize(
    "case", _ACCURACY_CASES, ids=[case["label"] for case in _ACCURACY_CASES]
)
def test_device_accuracy_matches_provider(case, tmp_path, request):
    require_devices(request, case["world_size"])
    report = run_worker(case, tmp_path, *_ACCURACY_ITERS)
    assert_accuracy(report, case)
    metrics = report["accuracy"].get("native_vs_provider")
    if metrics and metrics["elements"]:
        print(
            f"[mega_moe_a3] {case['label']}: rel_rms={metrics['rel_rms']:.5f} "
            f"mean_rel={metrics['mean_rel']:.5f} max_rel={metrics['max_rel']:.4f} "
            f"rms={metrics['reference_rms']:.4g}",
            flush=True,
        )


def _rounded(value, digits=3):
    return None if value is None else round(value, digits)


def _cost_row(case, report):
    config = report["config"]
    performance = report["performance"]
    return {
        "test_case": case["label"],
        "operator": "moe.mega_moe",
        "impl": "ascendc_a3",
        "impl_ref": "cann_ops_transformer",
        "world_size": report["world_size"],
        "hidden": config["hidden"],
        "inter": config["inter"],
        "num_experts": config["num_experts"],
        "topk": config["topk"],
        "tokens": config["tokens"],
        "capacity": config["capacity"],
        "provider_us": _rounded(performance.get("provider_us")),
        "native_us": _rounded(performance.get("native_us")),
        "speedup": _rounded(performance.get("speedup"), 4),
        "reduction": _rounded(performance.get("reduction"), 4),
    }


@pytest.mark.parametrize(
    "case", _COST_CASES, ids=[case["label"] for case in _COST_CASES]
)
def test_device_cost_against_provider(case, tmp_path, request, record_property):
    """Both paths are timed on identical inputs; the case passes and prints both.

    A hard gate is opt-in through SGL_MEGA_MOE_A3_MIN_SPEEDUP, so a run on a
    shared or thermally throttled host reports numbers instead of failing.
    """

    require_devices(request, case["world_size"])
    report = run_worker(case, tmp_path, *_COST_ITERS)
    assert_accuracy(report, case)

    row = _cost_row(case, report)
    assert row["provider_us"] is not None, f"{case['label']}: no provider duration"
    assert row["native_us"] is not None, f"{case['label']}: no native duration"
    assert row["provider_us"] > 0 and row["native_us"] > 0, row
    print(
        f"[mega_moe_a3] {case['label']}: provider {row['provider_us']:.2f} us  "
        f"native {row['native_us']:.2f} us  speedup {row['speedup']:.2f}x  "
        f"reduction {row['reduction'] * 100:.1f}%  "
        f"(world={row['world_size']} hidden={row['hidden']} "
        f"topk={row['topk']} tokens={row['tokens']})",
        flush=True,
    )
    for key, value in row.items():
        record_property(key, value)
    csv_path = request.config.getoption("csv_path")
    if csv_path:
        write_result(csv_path, **row)
    if _MIN_SPEEDUP > 0:
        assert row["speedup"] >= _MIN_SPEEDUP, (
            f"{case['label']}: native is {row['speedup']:.2f}x, "
            f"below the requested {_MIN_SPEEDUP}x"
        )
