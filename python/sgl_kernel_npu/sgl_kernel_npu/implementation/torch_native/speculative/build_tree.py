"""Independent verification-tree reference, with the low-level in-place API.

This implementation derives parent edges, depths and ancestor masks directly;
it does not call a custom kernel or the old speculative.py reference.
Supports both FULL_MASK (0) and QLEN_ONLY (1) layouts.
"""

import torch


def _raw_span(tensor):
    # Preserve the old pointer-based storage interpretation, including offsets.
    # No contiguous temporary or copyback is introduced for mutable buffers.
    return tensor.as_strided((tensor.numel(),), (1,))


def build_tree(
    parent_list,
    selected_index,
    verified_seq_len,
    tree_mask,
    positions,
    retrive_index,
    retrive_next_token,
    retrive_next_sibling,
    topk,
    depth,
    draft_token_num,
    tree_mask_mode,
):
    """Write the ancestor-closed tree into the five supplied buffers.

    For node i>0, q=selected_index[i-1]//topk identifies its parent.
    q=0 denotes the root; otherwise parent_list[q] is searched in selected_index.
    Valid inputs require unique selected IDs and all ancestors to be present.
    Malformed trees have no defined legacy result and are not a reference case.
    """
    if tree_mask_mode == 2:
        raise NotImplementedError("QLEN_ONLY_BITPACKING is not implemented")
    if tree_mask_mode not in (0, 1):
        raise ValueError(f"Unsupported tree_mask_mode: {tree_mask_mode}")
    if topk <= 0 or depth <= 0 or draft_token_num <= 0:
        raise ValueError("topk, depth, and draft_token_num must be positive integers")
    tensors = (
        parent_list,
        selected_index,
        verified_seq_len,
        tree_mask,
        positions,
        retrive_index,
        retrive_next_token,
        retrive_next_sibling,
    )
    device = parent_list.device
    for index, tensor in enumerate(tensors):
        if tensor.device != device:
            raise ValueError("all build_tree tensors must be on the same device")
        if tensor.dtype != (torch.bool if index == 3 else torch.int64):
            raise ValueError("build_tree requires int64 tensors and a bool tree_mask")
    if parent_list.dim() == 0 or tree_mask.dim() == 0:
        raise ValueError("parent_list and tree_mask must be non-scalar tensors")

    parents, selected, lengths, mask, pos, indices, children, siblings = map(
        _raw_span, tensors
    )
    batch = parent_list.shape[0]
    width = draft_token_num
    parent_stride = topk * (depth - 1) + 1
    if batch <= 0:
        raise ValueError("batch size must be positive")
    if depth > 1 and parents.numel() < batch * parent_stride:
        raise ValueError("parent_list buffer is smaller than required")
    if (
        selected.numel() < batch * (width - 1)
        or lengths.numel() < batch
        or pos.numel() < batch * width
        or indices.numel() < batch * width
        or children.numel() < batch * width
        or siblings.numel() < batch * width
    ):
        raise ValueError("Input or output tensor buffer is smaller than required")
    prefix_lengths = [int(lengths[b]) for b in range(batch)]
    if tree_mask_mode == 0:
        if any(length < 0 for length in prefix_lengths):
            raise ValueError("verified_seq_len must be non-negative in FULL_MASK mode")
        required_mask = sum(prefix_lengths) * width + batch * width * width
    else:
        required_mask = batch * width * width
    if mask.numel() < required_mask:
        raise ValueError("tree_mask buffer is smaller than required")
    full_mask_base = 0
    for b in range(batch):
        ids = selected[b * (width - 1) : (b + 1) * (width - 1)].tolist()
        selected_to_node = {value: index + 1 for index, value in enumerate(ids)}
        parent_nodes = [-1]
        for value in ids:
            parent_group = value // topk
            parent_nodes.append(
                0
                if parent_group == 0
                else selected_to_node[int(parents[b * parent_stride + parent_group])]
            )
        base = b * width
        children[base : base + width].fill_(-1)
        siblings[base : base + width].fill_(-1)
        # Reverse head insertion yields increasing child/sibling node indices.
        for node in range(width - 1, 0, -1):
            parent = parent_nodes[node]
            siblings[base + node] = children[base + parent]
            children[base + parent] = node

        prefix_length = prefix_lengths[b]
        for node in range(width):
            ancestors = []
            current = node
            while current != -1:
                if current in ancestors:
                    raise ValueError("selected nodes must form an acyclic tree")
                ancestors.append(current)
                current = parent_nodes[current]
            indices[base + node] = base + node
            pos[base + node] = prefix_length + len(ancestors) - 1
            if tree_mask_mode == 0:
                start = full_mask_base + node * (prefix_length + width) + prefix_length
            else:
                start = b * width * width + node * width
            row = mask[start : start + width]
            row.fill_(False)
            row[ancestors] = True
        full_mask_base += width * (prefix_length + width)
