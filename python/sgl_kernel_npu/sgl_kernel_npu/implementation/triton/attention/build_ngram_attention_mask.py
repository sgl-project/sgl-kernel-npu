"""Expand compact NGRAM ancestry into a paged FIA blocked-attention mask."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["kv_len"])
def _build_ngram_attention_mask_kernel(
    tree_mask,
    prefix_lens,
    out,
    kv_len,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(0)
    query = tl.program_id(1)
    keys = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    prefix = tl.load(prefix_lens + batch)
    draft_key = keys - prefix
    # Load only from the current tree row, including lanes outside the draft.
    safe_draft_key = tl.minimum(tl.maximum(draft_key, 0), D - 1)
    tree_bytes = tree_mask.to(tl.pointer_type(tl.uint8))
    ancestor = tl.load(
        tree_bytes + batch * D * D + query * D + safe_draft_key,
    )
    # NGRAM uses True=allowed; FIA uses True=blocked. Prefix and ancestors
    # remain visible; sibling branches and unused page slots are blocked.
    # Apply the draft boundary separately from the byte load so an unaligned
    # prefix does not require a dynamically masked boolean gather.
    blocked = (draft_key >= 0) & ((draft_key >= D) | (ancestor == 0))
    tl.store(out + (batch * D + query) * kv_len + keys, blocked, keys < kv_len)


def build_ngram_attention_mask(
    tree_mask: torch.Tensor,
    prefix_lens: torch.Tensor,
    draft_token_num: int,
    padded_kv_len: int,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return a [B, 1, D, padded_kv_len] bool mask for paged FIA attention."""
    bs = prefix_lens.numel()
    if out is None:
        out = torch.empty(
            (bs, 1, draft_token_num, padded_kv_len),
            dtype=torch.bool,
            device=tree_mask.device,
        )
    if bs:
        # Tile the KV axis so long contexts do not grow the per-program buffers.
        block = 256
        _build_ngram_attention_mask_kernel[
            (bs, draft_token_num, triton.cdiv(padded_kv_len, block))
        ](tree_mask, prefix_lens, out, padded_kv_len, draft_token_num, block)
    return out
