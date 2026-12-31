"""Shared data for speculative decoding operator tests."""

import torch


def make_tree(parents):
    d = len(parents)
    mask = torch.eye(d, dtype=torch.bool, device="cpu")
    children = [[] for _ in parents]
    depth = [0] * d
    for node in range(1, d):
        parent = parents[node]
        mask[node] |= mask[parent]
        depth[node] = depth[parent] + 1
        children[parent].append(node)
    first = [nodes[0] if nodes else -1 for nodes in children]
    sibling = [-1] * d
    for nodes in children:
        for left, right in zip(nodes, nodes[1:]):
            sibling[left] = right
    return mask, depth, first, sibling


def make_sparse_tail_case():
    """Reject the first draft, then draw just below one with empty trailing blocks."""
    with torch.device("cpu"):
        batch, vocab = 32, 8 * 2048 + 17
        generator = torch.Generator().manual_seed(42)
        weights = torch.rand(batch, 7, generator=generator) + 0.1
        tokens = torch.arange(7) * 2048 + 5
        probs = torch.zeros(batch, 2, vocab)
        probs[:, 0, tokens] = weights / weights.sum(-1, keepdim=True)
        probs[:, 1, 0] = 1.0
        inputs = {
            "predicts": torch.full((batch * 2,), -1, dtype=torch.int32),
            "accept_index": torch.full((batch, 2), -1, dtype=torch.int32),
            "accept_token_num": torch.zeros(batch, dtype=torch.int32),
            "candidates": torch.tensor([[0, 1]]).repeat(batch, 1),
            "retrive_index": torch.arange(batch * 2).reshape(batch, 2),
            "retrive_next_token": torch.tensor([[1, -1]]).repeat(batch, 1),
            "retrive_next_sibling": torch.full((batch, 2), -1, dtype=torch.int64),
            "uniform_samples": torch.full((batch, 2), 0.5),
            "uniform_samples_for_final_sampling": torch.full((batch,), 1.0 - 2**-24),
            "target_probs": probs,
        }
    return {key: value.npu() for key, value in inputs.items()}, int(tokens[-1])
