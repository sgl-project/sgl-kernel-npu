"""NGRAM irregular trees: independent parent-list oracles and branch regressions."""

import random

import pytest
import torch
import torch_npu  # noqa: F401
from sgl_kernel_npu.operators.speculative import reconstruct_indices_from_tree_mask

from tests.python.operators.speculative.speculative_utils import make_tree
from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance

perf_shape = [(6, 12, "random")]


def _generate_reconstruct_data(bs, d, kind):
    rng = random.Random(20261013)
    trees = []
    for _ in range(bs):
        parents = [-1] + [
            n - 1 if kind == "chain" else 0 if kind == "star" else rng.randrange(n)
            for n in range(1, d)
        ]
        trees.append(make_tree(parents))
    mask = (
        torch.stack([t[0] for t in trees])
        if bs
        else torch.empty((0, d, d), dtype=torch.bool, device="cpu")
    )
    prefixes = torch.arange(bs, dtype=torch.int64, device="cpu") * 17 + 3
    return trees, mask, prefixes


@pytest.mark.parametrize(
    "bs,d,kind",
    [
        pytest.param(6, 12, "random", id="ngram-serving-b6-d12-branches"),
        pytest.param(0, 4, "chain", id="empty-batch"),
        pytest.param(1, 1, "chain", id="root-only"),
        pytest.param(3, 4, "chain", id="linear-chain", marks=pytest.mark.extra_checks),
        pytest.param(3, 12, "star", id="wide-fanout", marks=pytest.mark.extra_checks),
        pytest.param(
            65, 12, "random", id="multi-wave-batch", marks=pytest.mark.extra_checks
        ),
        pytest.param(2, 32, "random", id="wide-tree", marks=pytest.mark.extra_checks),
    ],
)
def test_reconstruct_legal_ancestry(bs, d, kind):
    trees, mask, prefixes = _generate_reconstruct_data(bs, d, kind)
    positions = torch.full((bs * d,), -1, dtype=torch.int64, device="npu")
    outputs = [
        torch.full((bs, d), -1, dtype=torch.int64, device="npu") for _ in range(3)
    ]
    executor = check_accuracy(
        reconstruct_indices_from_tree_mask,
        kwargs=dict(
            tree_mask=mask.npu(),
            verified_seq_len=prefixes.npu(),
            positions=positions,
            retrive_index=outputs[0],
            retrive_next_token=outputs[1],
            retrive_next_sibling=outputs[2],
            batch_size=bs,
            draft_token_num=d,
        ),
        mutable_kwargs=(
            "positions",
            "retrive_index",
            "retrive_next_token",
            "retrive_next_sibling",
        ),
    )
    if executor.accuracy_checked:
        assert positions.cpu().tolist() == [
            int(prefixes[b]) + depth
            for b, tree in enumerate(trees)
            for depth in tree[1]
        ]
        assert outputs[0].cpu().tolist() == [
            [b * d + i for i in range(d)] for b in range(bs)
        ]
        assert outputs[1].cpu().tolist() == [t[2] for t in trees]
        assert outputs[2].cpu().tolist() == [t[3] for t in trees]
    check_performance(executor, enable_perf=(bs, d, kind) in perf_shape)
