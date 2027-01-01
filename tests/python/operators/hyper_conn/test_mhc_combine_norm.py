"""Check both mHC outputs and the source-to-destination matrix convention."""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

perf_shape = [(8, 4, 5120), (128, 4, 5120)]


def generate_data(shape, with_post):
    tokens, copies, hidden = shape
    data = dict(
        residual=torch.randn(shape, dtype=torch.bfloat16),
        pre=torch.rand(tokens, copies),
        norm_weight=torch.randn(hidden, dtype=torch.bfloat16),
        eps=1e-6,
    )
    if with_post:
        data.update(
            layer_output=torch.randn(tokens, hidden, dtype=torch.bfloat16),
            post=2 * torch.rand(tokens, copies),
            comb=torch.rand(tokens, copies, copies),
        )
    return data


@pytest.mark.parametrize("shape", [(rows, 4, 5120) for rows in [0, 1, 8, 49, 128, 512]])
@pytest.mark.parametrize("with_post", [True, False])
def test_mhc_combine_norm(shape, with_post):
    from sgl_kernel_npu.operators.hyper_conn import mhc_combine_norm

    executor = check_accuracy(
        mhc_combine_norm,
        kwargs=generate_data(shape, with_post),
        standard={"torch.bfloat16": AccuracyStandard(0.008, 0.008)},
    )
    check_performance(executor, enable_perf=shape in perf_shape)


@pytest.mark.parametrize("impl", ["triton", "torch_native"])
def test_asymmetric_post_and_supplied_pre(impl):
    from sgl_kernel_npu.operators.hyper_conn import mhc_combine_norm

    data = generate_data((2, 4, 5120), True)
    residual = data["residual"]
    before = residual.clone()
    data["post"].zero_()
    data["comb"].copy_(torch.eye(4).roll(1, dims=1).expand(2, 4, 4))
    data["pre"].zero_()
    data["pre"][0, 0] = 1
    data["pre"][1, 2] = 1
    updated, normalized = mhc_combine_norm(**data, impl=impl)
    torch.testing.assert_close(residual, before, atol=0, rtol=0)
    torch.testing.assert_close(updated, before.roll(1, dims=1), atol=0, rtol=0)
    selected = torch.stack((before[0, 3], before[1, 1])).float()
    inv_rms = torch.rsqrt(selected.square().mean(-1, keepdim=True) + data["eps"])
    expected = (selected * inv_rms * data["norm_weight"].float()).bfloat16()
    torch.testing.assert_close(normalized, expected, atol=0.008, rtol=0.008)


@pytest.mark.parametrize("impl", ["triton", "torch_native"])
def test_combine_without_post_aliases_residual(impl):
    from sgl_kernel_npu.operators.hyper_conn import mhc_combine_norm

    data = generate_data((3, 4, 5120), False)
    data["pre"].zero_()
    data["norm_weight"] = torch.nn.Parameter(data["norm_weight"])
    updated, normalized = mhc_combine_norm(**data, impl=impl)
    assert updated.data_ptr() == data["residual"].data_ptr()
    assert not normalized.requires_grad
    assert not normalized.count_nonzero().item()


def test_invalid_post_group_and_layout():
    from sgl_kernel_npu.operators.hyper_conn import mhc_combine_norm

    data = generate_data((3, 4, 5120), True)
    for name in ("post", "comb", "layer_output"):
        with pytest.raises(ValueError, match="together"):
            mhc_combine_norm(**dict(data, **{name: None}))
    with pytest.raises(TypeError, match="pre"):
        mhc_combine_norm(**dict(data, pre=data["pre"].bfloat16()))
    with pytest.raises(ValueError, match="comb"):
        mhc_combine_norm(**dict(data, comb=data["comb"].transpose(1, 2)))
    with pytest.raises(ValueError, match="residual"):
        mhc_combine_norm(**dict(data, residual=data["residual"][:, :, :4096]))
    with pytest.raises(ValueError, match="eps"):
        mhc_combine_norm(**dict(data, eps=0))


@pytest.mark.extra_checks
@pytest.mark.parametrize("with_post", [False, True])
def test_mhc_combine_norm_replay(with_post):
    from sgl_kernel_npu.operators.hyper_conn import mhc_combine_norm

    data = generate_data((17, 4, 5120), with_post)
    for warmup in range(3):
        mhc_combine_norm(**data)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = mhc_combine_norm(**data)
    for stream in range(4):
        data["residual"].add_(0.25)
        data["pre"].zero_()
        data["pre"][:, stream] = 1
        if with_post:
            data["comb"].copy_(torch.rand_like(data["comb"]))
            data["post"].copy_(torch.rand_like(data["post"]))
            data["layer_output"].neg_()
        graph.replay()
        torch.npu.synchronize()
        updated, normalized = mhc_combine_norm(**data, impl="torch_native")
        torch.testing.assert_close(result[0], updated, rtol=0.008, atol=0.008)
        torch.testing.assert_close(result[1], normalized, rtol=0.008, atol=0.008)
