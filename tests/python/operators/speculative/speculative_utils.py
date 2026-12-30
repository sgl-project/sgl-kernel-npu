"""Shared parent-list oracle for NGRAM operator tests."""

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
