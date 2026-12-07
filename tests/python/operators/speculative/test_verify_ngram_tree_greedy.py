"""NGRAM irregular trees: independent parent-list oracles and branch regressions."""

import pytest
import torch
import torch_npu  # noqa: F401
from sgl_kernel_npu.operators.speculative import verify_ngram_tree_greedy

from tests.python.operators.speculative.speculative_utils import make_tree
from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance

perf_shape = [(6, 12)]


@pytest.mark.parametrize("accept_width", [3, 4], ids=["short-accept", "full-accept"])
@pytest.mark.parametrize(
    "permuted", [False, True], ids=["ordered-slots", "permuted-slots"]
)
def test_greedy_follows_branch_and_stops_at_leaf(accept_width, permuted):
    # Root 5 -> {10, 20}; 20 -> 30. NGRAM must follow a matching sibling
    # branch and stop when the accepted branch reaches a leaf.
    candidates = torch.tensor([[5, 10, 20, 30]] * 3, device="npu")
    targets = torch.tensor(
        [[20, 77, 30, 99], [10, 20, 30, 99], [88, 77, 66, 55]], device="cpu"
    )
    mapping = torch.tensor([0, 2, 1, 3] if permuted else [0, 1, 2, 3], device="cpu")
    retrieve = torch.stack([mapping + b * 4 for b in range(3)])
    stored_targets = torch.empty_like(targets)
    stored_targets[:, mapping] = targets
    first = torch.tensor([[1, -1, 3, -1]] * 3, device="npu")
    sibling = torch.tensor([[-1, 2, -1, -1]] * 3, device="npu")
    predicts = torch.full((12,), -1, dtype=torch.int32, device="npu")
    accept = torch.full((3, accept_width), -1, dtype=torch.int32, device="npu")
    lengths = torch.zeros(3, dtype=torch.int32, device="npu")
    executor = _check_verify(
        predicts,
        accept,
        lengths,
        candidates,
        retrieve.npu(),
        first,
        sibling,
        stored_targets.npu(),
    )
    if not executor.accuracy_checked:
        check_performance(executor, enable_perf=False)
        return
    expected_accept = torch.full((3, accept_width), -1, dtype=torch.int32, device="cpu")
    expected_predicts = torch.full((12,), -1, dtype=torch.int32, device="cpu")
    for b, path in enumerate([[0, 2, 3], [0, 1], [0]]):
        for offset, node in enumerate(path):
            index = int(retrieve[b, node])
            expected_accept[b, offset] = index
            expected_predicts[index] = targets[b, node]
    assert lengths.cpu().tolist() == [2, 1, 0]
    torch.testing.assert_close(accept.cpu(), expected_accept)
    torch.testing.assert_close(predicts.cpu(), expected_predicts)
    check_performance(executor, enable_perf=False)


def test_greedy_single_root():
    predicts = torch.full((2,), -1, dtype=torch.int32, device="npu")
    accept = torch.full((2, 1), -1, dtype=torch.int32, device="npu")
    lengths = torch.zeros(2, dtype=torch.int32, device="npu")
    executor = _check_verify(
        predicts,
        accept,
        lengths,
        torch.tensor([[5], [6]], device="npu"),
        torch.tensor([[0], [1]], device="npu"),
        torch.full((2, 1), -1, device="npu"),
        torch.full((2, 1), -1, device="npu"),
        torch.tensor([[42], [43]], device="npu"),
    )
    if executor.accuracy_checked:
        assert predicts.cpu().tolist() == [42, 43]
        assert accept.cpu().tolist() == [[0], [1]]
        assert lengths.cpu().tolist() == [0, 0]
    check_performance(executor, enable_perf=False)


def _check_verify(
    predicts, accept, lengths, candidates, retrieve, first, sibling, targets
):
    return check_accuracy(
        verify_ngram_tree_greedy,
        kwargs=dict(
            predicts=predicts,
            accept_index=accept,
            accept_token_num=lengths,
            candidates=candidates,
            retrive_index=retrieve,
            retrive_next_token=first,
            retrive_next_sibling=sibling,
            target_predict=targets,
        ),
        mutable_kwargs=("predicts", "accept_index", "accept_token_num"),
    )


def test_verify_ngram_serving_b6_d12():
    # Match the benchmark's batch/draft width, with a deterministic branch.
    bs, width = 6, 12
    _, _, first, sibling = make_tree([-1] + [(n - 1) // 2 for n in range(1, width)])
    retrieve = torch.arange(bs * width, device="npu").reshape(bs, width)
    candidates = retrieve + 20
    first = torch.tensor(first, device="npu").repeat(bs, 1)
    sibling = torch.tensor(sibling, device="npu").repeat(bs, 1)
    targets = torch.full_like(candidates, 7)
    targets[:, 0] = candidates[:, 2]
    targets[:, 2] = candidates[:, 6]
    predicts = torch.full((bs * width,), -1, device="npu", dtype=torch.int32)
    accept = torch.full((bs, width), -1, device="npu", dtype=torch.int32)
    counts = torch.zeros(bs, device="npu", dtype=torch.int32)
    executor = _check_verify(
        predicts, accept, counts, candidates, retrieve, first, sibling, targets
    )
    if executor.accuracy_checked:
        assert counts.cpu().tolist() == [2] * bs
        assert torch.equal(accept[:, :3].cpu().long(), retrieve[:, [0, 2, 6]].cpu())
    check_performance(executor, enable_perf=(bs, width) in perf_shape)
