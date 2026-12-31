"""Fixed-width Engram verify: slot selection, boundaries and graph reuse."""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance


def generate_data(batch, width, dtype, images):
    tokens = batch * width
    ids = torch.arange(tokens, dtype=dtype) % 97
    positions = (torch.arange(batch)[:, None] % 5 + torch.arange(width)).flatten()
    slots = (torch.arange(batch, dtype=dtype) * 7 + 2) % (batch + 3)
    history = torch.arange((batch + 3) * 3, dtype=torch.int32).view(-1, 3) % 97
    kwargs = {}
    if images:
        ids[1::7] = 2**35 + 11 if dtype == torch.int64 else 1000003
        ids[2::13] = 100
        history[::2, -1] = 1000000
        kwargs = {"image_token_id": 100, "mm_pad_shift": 1000000}
    mapping = (torch.arange(101) * 13 + 5) % 101
    multipliers = (torch.arange(8).view(2, 4) * 2 + 1) * (2**48 + 1)
    primes = torch.tensor([101, 103, 107, 109, 113, 127, 131, 137]).repeat(2, 3, 1)
    offsets = torch.arange(48).view(2, 24) * 137
    args = (ids, positions, slots, history, mapping, multipliers, primes, offsets, 3)
    return args, kwargs


@pytest.mark.parametrize(
    "batch,width", [(1, 4), (3, 5), (8, 6), (128, 6), (7, 7), (9, 8)]
)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("images", [False, True])
def test_engram_verify_hash(batch, width, dtype, images):
    from sgl_kernel_npu.operators.embedding import engram_verify_hash

    args, kwargs = generate_data(batch, width, dtype, images)
    before = args[3].clone()
    executor = check_accuracy(engram_verify_hash, args=args, kwargs=kwargs)
    torch.testing.assert_close(args[3], before, rtol=0, atol=0)
    check_performance(
        executor, enable_perf=width == 6 and dtype == torch.int64 and images
    )


@pytest.mark.parametrize("impl", ["triton", "torch_native"])
def test_engram_verify_hash_boundaries(impl):
    from sgl_kernel_npu.operators.embedding import engram_verify_hash

    args, kwargs = generate_data(2, 4, torch.int64, True)
    ids, positions, slots, history, mapping, multipliers, primes, offsets, pad = args
    ids.copy_(torch.tensor([7, 8, 9, 10, 1, 2**35 + 1, 2, 3]))
    positions.copy_(torch.tensor([0, 1, 2, 3, 9, 10, 11, 12]))
    slots.copy_(torch.tensor([2, 1]))
    history[1].copy_(torch.tensor([18, 1000000, 4], dtype=torch.int32))
    mapping.copy_(torch.arange(101))
    multipliers.fill_(1)
    result = engram_verify_hash(*args, **kwargs, impl=impl)
    windows = [
        [7, pad, pad, pad],
        [8, 7, pad, pad],
        [9, 8, 7, pad],
        [10, 9, 8, 7],
        [1, 4, pad, pad],
        [pad, pad, pad, pad],
        [2, pad, pad, pad],
        [3, 2, pad, pad],
    ]
    for row, (current, prev, older, oldest) in enumerate(windows):
        pair = current ^ prev
        triple = pair ^ older
        values = torch.tensor([pair, triple, triple ^ oldest])
        expected = (values[:, None] % primes).reshape(2, 24) + offsets
        torch.testing.assert_close(result[row], expected, rtol=0, atol=0)
    assert result.is_contiguous()


def test_empty_engram_verify_hash():
    from sgl_kernel_npu.operators.embedding import engram_verify_hash

    args, kwargs = generate_data(0, 6, torch.int32, False)
    result = engram_verify_hash(*args, **kwargs)
    assert result.shape == (0, 2, 24) and result.dtype == torch.int64


@pytest.mark.parametrize("width", [3, 9])
def test_invalid_engram_verify_width(width):
    from sgl_kernel_npu.operators.embedding import engram_verify_hash

    args, kwargs = generate_data(2, width, torch.int32, False)
    with pytest.raises(ValueError, match="equal-width"):
        engram_verify_hash(*args, **kwargs)


def test_invalid_engram_verify_inputs():
    from sgl_kernel_npu.operators.embedding import engram_verify_hash

    args, kwargs = generate_data(2, 5, torch.int64, True)
    with pytest.raises(ValueError, match="equal-width"):
        engram_verify_hash(args[0][:-1], args[1][:-1], *args[2:], **kwargs)
    with pytest.raises(TypeError, match="history"):
        engram_verify_hash(*args[:3], args[3].long(), *args[4:], **kwargs)
    with pytest.raises(ValueError, match="contiguous"):
        engram_verify_hash(*args[:2], torch.arange(4)[::2], *args[3:], **kwargs)
    with pytest.raises(ValueError, match="multipliers"):
        engram_verify_hash(*args[:5], args[5][:1], *args[6:], **kwargs)
    with pytest.raises(ValueError, match="mm_pad_shift"):
        engram_verify_hash(*args, image_token_id=100, mm_pad_shift=50)


@pytest.mark.extra_checks
def test_engram_verify_hash_replay():
    from sgl_kernel_npu.operators.embedding import engram_verify_hash

    args, kwargs = generate_data(8, 6, torch.int64, True)
    for _ in range(3):
        engram_verify_hash(*args, **kwargs)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = engram_verify_hash(*args, **kwargs)
    for step in (1, 3, 2):
        args[0].copy_(args[0].roll(step))
        args[1].add_(step)
        args[2].copy_(args[2].roll(step))
        args[3].copy_(args[3].roll(step, 0))
        history = args[3].clone()
        graph.replay()
        torch.npu.synchronize()
        expected = engram_verify_hash(*args, **kwargs, impl="torch_native")
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        torch.testing.assert_close(args[3], history, rtol=0, atol=0)
