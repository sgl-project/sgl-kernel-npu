"""Inference-only dispatch contract for the public mHC entries.

Vendored CANN wrappers select their training path from input ``.requires_grad``
alone. The public entries must detach trainable inputs before any
implementation runs, so ``nn.Parameter`` weights never trigger backward-saving
outputs under ``no_grad``/``inference_mode``. Plain tensors and optional
``None`` slots must pass through untouched.
"""

import importlib

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")

import sgl_kernel_npu  # noqa: F401,E402

HYPER_CONN = "sgl_kernel_npu.operators.hyper_conn"
GRAD_MODES = ["no_grad", "inference_mode"]


def capture_boundary(monkeypatch, module_name, result):
    """Replace impl resolution with a recorder; no backend is imported."""
    module = importlib.import_module(f"{HYPER_CONN}.{module_name}")
    seen = {}

    def fake_get_impl_by_name(op_name, impl):
        def impl_fn(*args, **kwargs):
            seen["args"] = args
            seen["kwargs"] = kwargs
            return result

        return impl_fn

    monkeypatch.setattr(module, "get_impl_by_name", fake_get_impl_by_name)
    return module, seen


def trainable(*shapes):
    return [torch.nn.Parameter(torch.zeros(shape)) for shape in shapes]


def assert_detached(tensors):
    assert all(not t.requires_grad for t in tensors)


@pytest.mark.parametrize("mode", GRAD_MODES)
def test_mhc_pre_sinkhorn_detaches_trainable_weights(monkeypatch, mode):
    x = torch.zeros(2, 4, 8)
    phi, alpha, bias = trainable((24, 32), (3,), (24,))
    result = ("y", "post", "comb")
    module, seen = capture_boundary(monkeypatch, "mhc_pre_sinkhorn", result)
    with getattr(torch, mode)():
        out = module.mhc_pre_sinkhorn(x, phi, alpha, bias)
    assert out is result
    assert seen["args"][0] is x
    assert_detached(seen["args"][1:4])


@pytest.mark.parametrize("mode", GRAD_MODES)
def test_mhc_post_detaches_trainable_weights(monkeypatch, mode):
    x = torch.zeros(2, 4, 8)
    h_res, h_out, h_post = trainable((2, 4, 4), (2, 8), (2, 4))
    result = ("mixed",)
    module, seen = capture_boundary(monkeypatch, "mhc_post", result)
    with getattr(torch, mode)():
        out = module.mhc_post(x, h_res, h_out, h_post)
    assert out is result
    assert seen["args"][0] is x
    assert_detached(seen["args"][1:4])


@pytest.mark.parametrize("mode", GRAD_MODES)
def test_mhc_pre_dpskv4_detaches_trainable_weights(monkeypatch, mode):
    x = torch.zeros(2, 8)
    fn, scale, base = trainable((24, 32), (3,), (24,))
    result = ("y", "post", "comb")
    module, seen = capture_boundary(monkeypatch, "mhc_pre_dpskv4", result)
    with getattr(torch, mode)():
        out = module.mhc_pre_dpskv4(x, fn, scale, base, 4, 20, 1e-6, 1e-6)
    assert out is result
    assert seen["args"][0] is x
    assert_detached(seen["args"][1:4])


@pytest.mark.parametrize("mode", GRAD_MODES)
def test_mhc_pre_dpskv4_detaches_pre_mix(monkeypatch, mode):
    x = torch.zeros(2, 8)
    fn, scale, base = trainable((24, 32), (3,), (24,))
    pre_mix = torch.nn.Parameter(torch.zeros(2, 4))
    result = ("y", "post", "comb")
    module, seen = capture_boundary(monkeypatch, "mhc_pre_dpskv4", result)
    with getattr(torch, mode)():
        out = module.mhc_pre_dpskv4(
            x, fn, scale, base, 4, 20, 1e-6, 1e-6, pre_mix=pre_mix
        )
    assert out is result
    assert_detached(seen["args"][1:4])
    assert not seen["kwargs"]["pre_mix"].requires_grad
    assert seen["kwargs"]["return_pre"] is False


@pytest.mark.parametrize("mode", GRAD_MODES)
def test_mhc_post_dpskv4_detaches_trainable_weights(monkeypatch, mode):
    x = torch.zeros(2, 4, 8)
    residual, post, comb = trainable((2, 4, 4), (2, 4), (2, 4, 4))
    result = ("mixed",)
    module, seen = capture_boundary(monkeypatch, "mhc_post_dpskv4", result)
    with getattr(torch, mode)():
        out = module.mhc_post_dpskv4(x, residual, post, comb)
    assert out is result
    assert seen["args"][0] is x
    assert_detached(seen["args"][1:4])


def test_plain_tensors_pass_through_unchanged(monkeypatch):
    x = torch.zeros(2, 4, 8)
    phi = torch.zeros(24, 32)
    alpha = torch.zeros(3)
    bias = torch.zeros(24)
    result = ("y", "post", "comb")
    module, seen = capture_boundary(monkeypatch, "mhc_pre_sinkhorn", result)
    out = module.mhc_pre_sinkhorn(x, phi, alpha, bias)
    assert out is result
    assert all(a is b for a, b in zip(seen["args"][:4], (x, phi, alpha, bias)))
