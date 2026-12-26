"""Check the accepted prefix, bonus, zero suffix and length bookkeeping."""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance

perf_shape = [(8, 6), (128, 6)]


def generate_data(batch, width, dtype, padding=0, step=0):
    predicted = torch.arange(batch * (width + padding), dtype=torch.int64).reshape(
        batch, width + padding
    )[:, :width]
    predicted.add_(2**40 + step)
    candidates = torch.zeros_like(predicted)
    candidates[:, 1:].copy_(predicted[:, :-1])
    matches = (torch.arange(batch) + step) % width
    columns = torch.arange(width - 1)
    candidates[:, 1:] += (columns == matches[:, None]).long() * 2**32
    drafts = candidates[:, 1:] + 13
    prefixes = torch.arange(batch * 2, dtype=dtype)[::2]
    prefixes.add_(2**33 if dtype == torch.int64 else 100)
    return candidates, predicted, drafts, prefixes


@pytest.mark.parametrize("shape", [*perf_shape, (0, 5), (1, 2), (17, 16), (37, 9)])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_greedy_verify_tail(shape, dtype):
    from sgl_kernel_npu.operators.sample import greedy_verify_tail

    args = generate_data(*shape, dtype)
    executor = check_accuracy(greedy_verify_tail, args=args)
    check_performance(
        executor, enable_perf=shape in perf_shape and dtype == torch.int64
    )


def check_rows(outputs, args, step):
    _, predictions, drafts, prefixes = (tensor.cpu() for tensor in args)
    correct, bonus, trim, accepted, updated, tokens = (
        tensor.cpu() for tensor in outputs
    )
    assert correct.dtype == trim.dtype == accepted.dtype == torch.int32
    assert bonus.dtype == tokens.dtype == torch.int64
    assert updated.dtype == prefixes.dtype
    batch, width = predictions.shape
    assert tokens.shape == predictions.shape
    for row in range(batch):
        length = (row + step) % width
        assert correct[row].item() == length
        assert bonus[row].item() == predictions[row, length].item()
        assert trim[row].item() == 0
        assert accepted[row].item() == length + 1
        assert updated[row].item() == prefixes[row].item() + length + 1
        assert tokens[row].tolist() == (
            drafts[row, :length].tolist()
            + [predictions[row, length].item()]
            + [0] * (width - length - 1)
        )


@pytest.mark.parametrize("width", [2, 3, 4, 5, 6, 7, 8, 9, 16])
def test_all_match_lengths_and_large_ids(width):
    from sgl_kernel_npu.operators.sample import greedy_verify_tail

    args = generate_data(width, width, torch.int64, padding=5)
    for impl in ("torch_native", "triton"):
        check_rows(greedy_verify_tail(*args, impl=impl), args, 0)


def test_invalid_layouts():
    from sgl_kernel_npu.operators.sample import greedy_verify_tail

    candidates, target, drafts, prefixes = generate_data(3, 6, torch.int32)
    with pytest.raises(ValueError, match="width"):
        greedy_verify_tail(candidates[:, :1], target, drafts, prefixes)
    with pytest.raises(ValueError, match="shapes"):
        greedy_verify_tail(candidates, target, drafts[:, :3], prefixes)
    with pytest.raises(TypeError, match="token IDs"):
        greedy_verify_tail(candidates, target.int(), drafts, prefixes)
    with pytest.raises(ValueError, match="stride"):
        greedy_verify_tail(candidates, target, drafts.T.contiguous().T, prefixes)
    with pytest.raises(TypeError, match="prefix"):
        greedy_verify_tail(candidates, target, drafts, prefixes.float())


@pytest.mark.extra_checks
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_changing_predictions_on_replay(dtype):
    from sgl_kernel_npu.operators.sample import greedy_verify_tail

    args = generate_data(67, 7, dtype, padding=3)
    for warmup in range(3):
        greedy_verify_tail(*args)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        outputs = greedy_verify_tail(*args)
    for step in range(5):
        for destination, value in zip(args, generate_data(67, 7, dtype, step=step)):
            destination.copy_(value)
        args[3].add_(step + 1)
        graph.replay()
        torch.npu.synchronize()
        check_rows(outputs, args, step)


@pytest.mark.extra_checks
def test_short_rows_change_from_no_match_to_full_match():
    from sgl_kernel_npu.operators.sample import greedy_verify_tail

    candidates, target, drafts, prefixes = generate_data(128, 3, torch.int64)
    args = candidates, target, drafts, prefixes
    for warmup in range(3):
        greedy_verify_tail(*args)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        outputs = greedy_verify_tail(*args)
    for step in range(32):
        target.add_(7)
        length = step % 3
        candidates[:, 1:].copy_(target[:, :-1])
        if length < 2:
            candidates[:, length + 1].add_(1)
        graph.replay()
        torch.npu.synchronize()
        expected = target[:, length].cpu()
        for result in (outputs, greedy_verify_tail(*args)):
            correct, bonus, _, _, _, tokens = result
            assert correct.cpu().tolist() == [length] * 128
            assert torch.equal(bonus.cpu(), expected)
            assert torch.equal(tokens[:, length].cpu(), expected)
