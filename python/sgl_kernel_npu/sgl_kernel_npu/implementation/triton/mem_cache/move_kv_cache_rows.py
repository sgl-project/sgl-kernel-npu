from .mem_cache_utils import move_cache_rows, page_rows


def move_kv_cache_rows(keys, values, tgt_loc, src_loc):
    """Move page-major MHA rows while preserving their 16-bit payloads."""
    count = src_loc.numel()
    if tgt_loc.numel() != count:
        raise ValueError("Source and target location counts must match.")
    if count:
        move_cache_rows(page_rows(keys), page_rows(values), tgt_loc, src_loc, count)
